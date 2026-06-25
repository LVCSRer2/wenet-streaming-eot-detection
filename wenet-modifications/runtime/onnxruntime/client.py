#!/usr/bin/env python3
"""
WeNet WebSocket ASR 클라이언트

마이크 실시간 스트리밍 또는 WAV 파일을 서버로 전송하고
부분 인식 결과 및 최종 결과(단어 타임스탬프 포함)를 출력합니다.

사용법:
    # 마이크 (Ctrl+C로 전송 종료)
    python client.py

    # WAV 파일
    python client.py --wav audio.wav

    # 서버/포트 변경
    python client.py --host 192.168.1.10 --port 10086

    # n-best 출력
    python client.py --wav audio.wav --nbest 3

    # 연속 디코딩 (문장 경계마다 자동 재인식)
    python client.py --continuous
"""

import argparse
import asyncio
import json
import queue
import struct
import sys
import threading
import time

import websockets

# ─── 상수 ─────────────────────────────────────────────────────────────────────
RATE = 8000
CHUNK_SAMPLES = RATE // 10  # 100ms 단위 전송
CHUNK_BYTES = CHUNK_SAMPLES * 2  # int16 = 2 bytes/sample
REALTIME_RATIO = 1.0      # 1.0 = 실시간 속도, 0 = 최대 속도


# ─── 오디오 소스 ───────────────────────────────────────────────────────────────

def read_wav(path: str) -> bytes:
    """WAV 파일을 읽어 int16 mono {RATE}Hz PCM bytes 반환. 샘플레이트 불일치 시 리샘플링."""
    import wave
    try:
        with wave.open(path, 'rb') as f:
            file_sr = f.getframerate()
            ch = f.getnchannels()
            sampwidth = f.getsampwidth()
            raw = f.readframes(f.getnframes())
    except FileNotFoundError:
        print(f"[오류] 파일을 찾을 수 없습니다: {path}")
        sys.exit(1)

    # int16 으로 변환
    if sampwidth == 2:
        samples = struct.unpack(f'<{len(raw)//2}h', raw)
    elif sampwidth == 4:
        samples_f = struct.unpack(f'<{len(raw)//4}i', raw)
        samples = tuple(s >> 16 for s in samples_f)
    else:
        print(f"[오류] 지원하지 않는 샘플 크기: {sampwidth*8}bit")
        sys.exit(1)

    # 스테레오 → 모노
    if ch == 2:
        samples = tuple(
            int((samples[i] + samples[i + 1]) / 2)
            for i in range(0, len(samples) - 1, 2)
        )

    # 샘플레이트 변환
    if file_sr != RATE:
        import numpy as np
        from scipy.signal import resample_poly
        from math import gcd
        print(f"[리샘플링] {file_sr}Hz → {RATE}Hz")
        arr = np.array(samples, dtype=np.float32)
        g = gcd(RATE, file_sr)
        arr = resample_poly(arr, RATE // g, file_sr // g)
        arr = np.clip(arr, -32768, 32767).astype(np.int16)
        samples = tuple(arr.tolist())

    return struct.pack(f'<{len(samples)}h', *samples)


def mic_thread(audio_q: queue.Queue, stop_ev: threading.Event):
    """마이크 오디오를 int16 PCM 청크로 큐에 푸시."""
    try:
        import pyaudio
    except ImportError:
        print("[오류] pyaudio가 없습니다: pip install pyaudio")
        stop_ev.set()
        return

    pa = pyaudio.PyAudio()
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK_SAMPLES,
        )
        while not stop_ev.is_set():
            try:
                data = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
                audio_q.put(data)
            except Exception:
                break
        stream.stop_stream()
        stream.close()
    finally:
        pa.terminate()


# ─── 결과 출력 ──────────────────────────────────────────────────────────────────

def _parse_nbest(nbest_str: str) -> list:
    """nbest JSON 문자열 파싱 (문자열 또는 배열 모두 처리)."""
    if isinstance(nbest_str, list):
        return nbest_str
    try:
        val = json.loads(nbest_str)
        return val if isinstance(val, list) else [{"sentence": str(val)}]
    except (json.JSONDecodeError, TypeError):
        return [{"sentence": str(nbest_str)}]


def print_partial(nbest_str: str):
    candidates = _parse_nbest(nbest_str)
    if candidates:
        text = candidates[0].get("sentence", "")
        print(f"\r[부분] {text:<80}", end="", flush=True)


def print_final(nbest_str: str, show_timestamps: bool = True):
    print()  # 부분 결과 줄 끝내기
    candidates = _parse_nbest(nbest_str)
    for i, cand in enumerate(candidates):
        sentence = cand.get("sentence", "")
        prefix = f"[최종#{i+1}]" if len(candidates) > 1 else "[최종]"
        print(f"{prefix} {sentence}")

        if show_timestamps and i == 0:
            pieces = cand.get("word_pieces", [])
            if pieces:
                print("  타임스탬프:")
                for wp in pieces:
                    word = wp.get("word", "")
                    start = wp.get("start", 0) / 1000.0  # ms → s
                    end = wp.get("end", 0) / 1000.0
                    print(f"    {word:20s} {start:.3f}s ~ {end:.3f}s")


# ─── WebSocket 클라이언트 ───────────────────────────────────────────────────────

async def handshake(ws, nbest: int, continuous: bool) -> bool:
    """start 시그널 전송 후 server_ready 대기. 성공 시 True."""
    await ws.send(json.dumps({
        "signal": "start",
        "nbest": nbest,
        "continuous_decoding": continuous,
    }))
    msg = json.loads(await ws.recv())
    if msg.get("type") != "server_ready":
        print(f"[오류] 예상치 못한 응답: {msg}")
        return False
    return True


async def stream_wav(ws, wav_path: str, verbose: bool):
    """WAV PCM을 청크로 나눠 전송한 뒤 end 시그널 전송."""
    pcm = read_wav(wav_path)
    total_samples = len(pcm) // 2
    duration = total_samples / RATE
    print(f"WAV: {wav_path}  ({duration:.2f}s, {total_samples} 샘플)")
    print("오디오 전송 시작...")

    t_start = time.perf_counter()
    offset = 0
    chunk_idx = 0
    while offset < len(pcm):
        chunk = pcm[offset: offset + CHUNK_BYTES]
        await ws.send(chunk)
        offset += CHUNK_BYTES
        chunk_idx += 1

        if REALTIME_RATIO > 0:
            elapsed = time.perf_counter() - t_start
            target = chunk_idx * CHUNK_SAMPLES / RATE / REALTIME_RATIO
            if target > elapsed:
                await asyncio.sleep(target - elapsed)

    if verbose:
        print(f"[전송 완료] {duration:.2f}s")
    await ws.send(json.dumps({"signal": "end"}))


async def stream_mic(ws, audio_q: queue.Queue, stop_ev: threading.Event):
    """마이크 큐에서 오디오를 읽어 전송한 뒤 end 시그널 전송."""
    loop = asyncio.get_running_loop()
    while not stop_ev.is_set():
        try:
            data = await loop.run_in_executor(
                None, lambda: audio_q.get(timeout=0.1)
            )
            await ws.send(data)
        except queue.Empty:
            continue
    await ws.send(json.dumps({"signal": "end"}))


async def receive_results(ws, verbose: bool) -> bool:
    """서버 메시지를 수신하고 결과를 출력. speech_end 수신 시 True 반환."""
    has_final = False
    async for raw in ws:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue

        status = msg.get("status", "")
        msg_type = msg.get("type", "")

        if status == "failed":
            print(f"\n[서버 오류] {msg.get('message', '')}")
            return has_final

        if msg_type == "partial_result":
            print_partial(msg.get("nbest", ""))

        elif msg_type == "final_result":
            print_final(msg.get("nbest", ""), show_timestamps=verbose)
            has_final = True

        elif msg_type == "speech_end":
            if not has_final:
                print("\n[알림] 인식 결과 없음")
            return True

        else:
            if verbose:
                print(f"\n[서버] {msg}")

    return has_final


async def run(args: argparse.Namespace):
    url = f"ws://{args.host}:{args.port}"
    print(f"연결 중: {url}")

    try:
        async with websockets.connect(url, ping_interval=None) as ws:
            if args.wav:
                # ── WAV 파일 모드 ──────────────────────────────────────────
                # 핸드셰이크 먼저, 그 다음 send/receive 병렬 실행
                if not await handshake(ws, args.nbest, args.continuous):
                    return
                print("서버 준비 완료.")
                await asyncio.gather(
                    stream_wav(ws, args.wav, args.verbose),
                    receive_results(ws, args.verbose),
                )

            else:
                # ── 마이크 모드 ────────────────────────────────────────────
                stop_ev = threading.Event()
                audio_q: queue.Queue = queue.Queue()

                mic = threading.Thread(
                    target=mic_thread, args=(audio_q, stop_ev), daemon=True
                )
                mic.start()

                if not await handshake(ws, args.nbest, args.continuous):
                    stop_ev.set()
                    return
                print("서버 준비 완료. 마이크에 대고 말하세요. (Ctrl+C 로 종료)\n")

                try:
                    await asyncio.gather(
                        stream_mic(ws, audio_q, stop_ev),
                        receive_results(ws, args.verbose),
                    )
                except (KeyboardInterrupt, asyncio.CancelledError):
                    stop_ev.set()

    except ConnectionRefusedError:
        print(f"\n[오류] 서버에 연결할 수 없습니다: {url}")
        print("서버가 실행 중인지 확인하세요:")
        print(f"  export LD_LIBRARY_PATH=<onnxruntime-lib>:$LD_LIBRARY_PATH")
        print(f"  ./build/bin/websocket_server_main --port {args.port} \\")
        print(f"    --onnx_dir <모델 경로> --unit_path <units.txt>")
        sys.exit(1)
    except websockets.exceptions.WebSocketException as e:
        print(f"\n[WebSocket 오류] {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="WeNet WebSocket ASR 클라이언트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--host", default="127.0.0.1", help="서버 호스트 (기본: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=10086, help="서버 포트 (기본: 10086)")
    parser.add_argument("--wav", default="", help="인식할 WAV 파일 경로 (없으면 마이크 사용)")
    parser.add_argument("--nbest", type=int, default=1, help="N-best 출력 수 (기본: 1)")
    parser.add_argument("--continuous", action="store_true",
                        help="연속 디코딩 모드 (문장 경계마다 자동 재인식)")
    parser.add_argument("--verbose", action="store_true",
                        help="단어 타임스탬프 및 디버그 출력")
    args = parser.parse_args()

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\n종료.")


if __name__ == "__main__":
    main()
