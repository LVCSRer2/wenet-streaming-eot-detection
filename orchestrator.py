#!/usr/bin/env python3
"""
Smart-Turn + WeNet 오케스트레이터

마이크 오디오를 smart-turn(EOT 감지)과 WeNet(ASR)에 동시 스트리밍.
smart-turn이 Complete 판정 → WeNet에 {"signal":"rescore"} 전송 → final_result 수신.

아키텍처:
  Mic (16kHz) ──┬──→ smart-turn WS /ws  (binary int16, 512-sample chunks)
                │         └── prediction:Complete → rescore_event
                └──→ WeNet WS :10086    (binary int16 8kHz, decimated)
                          └── {"signal":"rescore"} → final_result

사용법:
    # 양쪽 서버가 실행 중이어야 함
    python orchestrator.py

    # 서버 주소 변경
    python orchestrator.py --wenet-port 10086 --st-port 8000
"""

import argparse
import asyncio
import json
import queue
import struct
import sys
import threading

import websockets


# ─── 상수 ─────────────────────────────────────────────────────────────────────
ST_RATE = 16000
ST_CHUNK = 512           # smart-turn VAD window (512 samples @ 16kHz = 32ms)

WENET_RATE = 8000
WENET_CHUNK = ST_CHUNK // 2   # 256 samples @ 8kHz (simple 2× decimation)


# ─── 마이크 스레드 ──────────────────────────────────────────────────────────────

def mic_thread(raw_q: queue.Queue, stop_ev: threading.Event):
    """16kHz 512-sample int16 청크를 raw_q에 푸시."""
    try:
        import pyaudio
    except ImportError:
        print("[오류] pyaudio 없음: pip install pyaudio")
        stop_ev.set()
        return

    pa = pyaudio.PyAudio()
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=ST_RATE,
            input=True,
            frames_per_buffer=ST_CHUNK,
        )
        print(f"[마이크] 캡처 시작 ({ST_RATE}Hz / {ST_CHUNK}샘플 청크)")
        while not stop_ev.is_set():
            try:
                data = stream.read(ST_CHUNK, exception_on_overflow=False)
                raw_q.put(data)
            except Exception:
                break
        stream.stop_stream()
        stream.close()
    finally:
        pa.terminate()


# ─── 디스패처: 마이크 → st_q + wenet_q ────────────────────────────────────────

async def dispatcher(raw_q: queue.Queue,
                     st_q: asyncio.Queue,
                     wenet_q: asyncio.Queue,
                     stop_ev: threading.Event):
    """raw_q에서 읽어 smart-turn(16kHz)과 WeNet(8kHz) 큐에 분배."""
    loop = asyncio.get_running_loop()
    while not stop_ev.is_set():
        try:
            chunk = await loop.run_in_executor(
                None, lambda: raw_q.get(timeout=0.1)
            )
        except queue.Empty:
            continue

        # smart-turn: 16kHz 원본 그대로
        await st_q.put(chunk)

        # WeNet: 2× decimation (16kHz → 8kHz)
        samples = struct.unpack(f'<{ST_CHUNK}h', chunk)
        wenet_samples = samples[::2]
        await wenet_q.put(struct.pack(f'<{len(wenet_samples)}h', *wenet_samples))


# ─── smart-turn WebSocket ──────────────────────────────────────────────────────

async def smart_turn_sender(ws, st_q: asyncio.Queue, stop_ev: threading.Event):
    while not stop_ev.is_set():
        try:
            chunk = await asyncio.wait_for(st_q.get(), timeout=0.1)
            await ws.send(chunk)
        except asyncio.TimeoutError:
            continue


async def smart_turn_receiver(ws, rescore_ev: asyncio.Event, stop_ev: threading.Event):
    async for raw in ws:
        if stop_ev.is_set():
            break
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        event = msg.get("event", "")
        if event == "speech_start":
            print("\n[smart-turn] 발화 감지")
        elif event == "prediction":
            label = msg.get("label", "?")   # server sends "label", not "result"
            prob = msg.get("probability", 0.0)
            dur_s = msg.get("duration_s", 0.0)
            inf = msg.get("inference_ms", 0)
            marker = "✓ Complete" if label == "Complete" else "… Incomplete"
            print(f"\n[smart-turn] {marker}  prob={prob:.3f}  dur={dur_s:.2f}s  inf={inf}ms")
            if label == "Complete":
                rescore_ev.set()


# ─── WeNet WebSocket ───────────────────────────────────────────────────────────

async def wenet_handshake(ws) -> bool:
    await ws.send(json.dumps({
        "signal": "start",
        "nbest": 1,
        "continuous_decoding": True,
    }))
    raw = await ws.recv()
    msg = json.loads(raw)
    if msg.get("type") != "server_ready":
        print(f"[WeNet] 핸드셰이크 실패: {msg}")
        return False
    return True


async def wenet_sender(ws, wenet_q: asyncio.Queue, stop_ev: threading.Event):
    while not stop_ev.is_set():
        try:
            chunk = await asyncio.wait_for(wenet_q.get(), timeout=0.1)
            await ws.send(chunk)
        except asyncio.TimeoutError:
            continue


async def wenet_rescore_watcher(ws, rescore_ev: asyncio.Event, stop_ev: threading.Event):
    """rescore_ev 세트 시 WeNet에 rescore 신호 전송."""
    while not stop_ev.is_set():
        try:
            await asyncio.wait_for(rescore_ev.wait(), timeout=0.1)
        except asyncio.TimeoutError:
            continue
        rescore_ev.clear()
        print("[WeNet] → rescore 신호 전송")
        await ws.send(json.dumps({"signal": "rescore"}))


def _parse_nbest(nbest_val) -> list:
    if isinstance(nbest_val, list):
        return nbest_val
    try:
        val = json.loads(nbest_val)
        return val if isinstance(val, list) else [{"sentence": str(val)}]
    except (json.JSONDecodeError, TypeError):
        return [{"sentence": str(nbest_val)}]


async def wenet_receiver(ws, stop_ev: threading.Event):
    async for raw in ws:
        if stop_ev.is_set():
            break
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        status = msg.get("status", "")
        msg_type = msg.get("type", "")

        if status == "failed":
            print(f"\n[WeNet] 오류: {msg.get('message', '')}")
            continue

        if msg_type == "partial_result":
            nbest = _parse_nbest(msg.get("nbest", "[]"))
            if nbest:
                text = nbest[0].get("sentence", "")
                print(f"\r[부분] {text:<80}", end="", flush=True)

        elif msg_type == "final_result":
            print()
            nbest = _parse_nbest(msg.get("nbest", "[]"))
            if nbest:
                sentence = nbest[0].get("sentence", "")
                print(f"[최종] {sentence}")
                pieces = nbest[0].get("word_pieces", [])
                if pieces:
                    print("  타임스탬프:")
                    for wp in pieces:
                        word = wp.get("word", "")
                        start = wp.get("start", 0) / 1000.0
                        end = wp.get("end", 0) / 1000.0
                        print(f"    {word:20s} {start:.3f}s ~ {end:.3f}s")

        elif msg_type == "speech_end":
            print("\n[WeNet] speech_end (세션 종료)")
            break


# ─── 메인 ─────────────────────────────────────────────────────────────────────

async def run(args):
    raw_q: queue.Queue = queue.Queue()
    st_q: asyncio.Queue = asyncio.Queue()
    wenet_q: asyncio.Queue = asyncio.Queue()
    stop_ev = threading.Event()
    rescore_ev = asyncio.Event()

    mic = threading.Thread(target=mic_thread, args=(raw_q, stop_ev), daemon=True)
    mic.start()

    st_url = f"ws://{args.st_host}:{args.st_port}/ws"
    wenet_url = f"ws://{args.wenet_host}:{args.wenet_port}"

    try:
        async with (
            websockets.connect(st_url, ping_interval=None) as st_ws,
            websockets.connect(wenet_url, ping_interval=None) as wenet_ws,
        ):
            print(f"[연결] smart-turn: {st_url}")
            print(f"[연결] WeNet:      {wenet_url}")

            if not await wenet_handshake(wenet_ws):
                stop_ev.set()
                return

            print("[준비] 말하기 시작하세요. (Ctrl+C 로 종료)\n")

            await asyncio.gather(
                dispatcher(raw_q, st_q, wenet_q, stop_ev),
                smart_turn_sender(st_ws, st_q, stop_ev),
                smart_turn_receiver(st_ws, rescore_ev, stop_ev),
                wenet_sender(wenet_ws, wenet_q, stop_ev),
                wenet_rescore_watcher(wenet_ws, rescore_ev, stop_ev),
                wenet_receiver(wenet_ws, stop_ev),
            )

    except KeyboardInterrupt:
        print("\n[종료]")
    except ConnectionRefusedError as e:
        print(f"\n[오류] 연결 실패: {e}")
        print("두 서버가 실행 중인지 확인하세요:")
        print(f"  smart-turn: cd smart-turn && .venv/bin/uvicorn server:app --port {args.st_port}")
        print(f"  WeNet:      export LD_LIBRARY_PATH=... && ./build/bin/websocket_server_main \\")
        print(f"                --onnx_dir <model> --unit_path <units.txt> \\")
        print(f"                --epd_rule1_min_silence 999999 \\")
        print(f"                --epd_rule2_min_silence 999999 \\")
        print(f"                --epd_rule3_max_duration 999999")
        sys.exit(1)
    finally:
        stop_ev.set()


def main():
    parser = argparse.ArgumentParser(
        description="Smart-Turn + WeNet 오케스트레이터",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--st-host", default="127.0.0.1", help="smart-turn 서버 호스트")
    parser.add_argument("--st-port", type=int, default=8000, help="smart-turn 서버 포트")
    parser.add_argument("--wenet-host", default="127.0.0.1", help="WeNet 서버 호스트")
    parser.add_argument("--wenet-port", type=int, default=10086, help="WeNet 서버 포트")
    args = parser.parse_args()

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\n종료.")


if __name__ == "__main__":
    main()
