"""
Smart Turn 실시간 마이크 클라이언트
WebSocket으로 오디오를 서버에 스트리밍하고 발화 완료 예측을 출력합니다.

사용법:
    python client.py [--url ws://localhost:8000/ws]
"""

import argparse
import asyncio
import json
import queue
import sys
import threading
import time

import numpy as np
import pyaudio
import websockets

RATE = 16000
CHUNK = 512          # 서버 Silero VAD와 동일해야 함
FORMAT = pyaudio.paInt16
CHANNELS = 1
DEFAULT_URL = "ws://localhost:8000/ws"


def _mic_worker(audio_q: queue.Queue, stop_ev: threading.Event):
    """마이크 오디오를 CHUNK 단위로 큐에 푸시."""
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )
    while not stop_ev.is_set():
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_q.put(data)
        except Exception:
            break
    stream.stop_stream()
    stream.close()
    pa.terminate()


def _format_result(event: dict) -> str:
    pred = event["prediction"]
    prob = event["probability"]
    dur = event["duration_s"]
    inf = event["inference_ms"]
    marker = "✓ Complete  " if pred == 1 else "✗ Incomplete"
    bar_len = int(prob * 20)
    bar = "█" * bar_len + "░" * (20 - bar_len)
    return f"{marker}  [{bar}] {prob:.3f}  dur={dur:.2f}s  inf={inf:.1f}ms"


async def run(url: str):
    stop_ev = threading.Event()
    audio_q: queue.Queue = queue.Queue()

    mic = threading.Thread(target=_mic_worker, args=(audio_q, stop_ev), daemon=True)
    mic.start()

    print(f"서버 연결 중: {url}")
    try:
        async with websockets.connect(url, ping_interval=20) as ws:
            print("연결 성공. 마이크에 대고 말해보세요. (Ctrl+C 로 종료)\n")

            async def sender():
                loop = asyncio.get_running_loop()
                while True:
                    data = await loop.run_in_executor(None, audio_q.get)
                    await ws.send(data)

            async def receiver():
                async for raw in ws:
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("event")
                    if kind == "speech_start":
                        ts = time.strftime("%H:%M:%S")
                        print(f"[{ts}] 🎤 발화 감지됨...", end="", flush=True)
                    elif kind == "prediction":
                        ts = time.strftime("%H:%M:%S")
                        print(f"\r[{ts}] {_format_result(event)}")

            await asyncio.gather(sender(), receiver())

    except KeyboardInterrupt:
        pass
    except ConnectionRefusedError:
        print(
            f"\n연결 실패: {url}\n"
            "서버가 실행 중인지 확인하세요:\n"
            "  uvicorn server:app --host 0.0.0.0 --port 8000",
            file=sys.stderr,
        )
    finally:
        stop_ev.set()
        print("\n종료.")


def main():
    parser = argparse.ArgumentParser(description="Smart Turn 실시간 클라이언트")
    parser.add_argument(
        "--url", default=DEFAULT_URL, help=f"서버 WebSocket URL (기본: {DEFAULT_URL})"
    )
    args = parser.parse_args()
    asyncio.run(run(args.url))


if __name__ == "__main__":
    main()
