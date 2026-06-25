"""
POST /predict REST 엔드포인트 테스트
마이크로 녹음한 뒤 서버로 전송하거나, WAV 파일을 전송합니다.

사용법:
    python test_rest.py                     # 마이크 5초 녹음 후 전송
    python test_rest.py --wav audio.wav     # WAV 파일 전송
    python test_rest.py --url http://...    # 서버 URL 변경
"""

import argparse
import base64
import sys
import time

import httpx
import numpy as np

RATE = 16000
DEFAULT_URL = "http://localhost:8000"


def record_mic(duration_s: float = 5.0) -> np.ndarray:
    import pyaudio
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=RATE,
        input=True,
        frames_per_buffer=1024,
    )
    print(f"녹음 중... ({duration_s:.0f}초) 말씀하세요.")
    frames = []
    n_chunks = int(RATE / 1024 * duration_s)
    for _ in range(n_chunks):
        frames.append(stream.read(1024, exception_on_overflow=False))
    stream.stop_stream()
    stream.close()
    pa.terminate()
    raw = b"".join(frames)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_wav(path: str) -> np.ndarray:
    from scipy.io import wavfile
    sr, data = wavfile.read(path)
    if sr != RATE:
        raise ValueError(f"WAV 샘플레이트가 {sr}Hz — {RATE}Hz 필요")
    if data.ndim > 1:
        data = data[:, 0]
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype == np.int32:
        return data.astype(np.float32) / 2**31
    return data.astype(np.float32)


def send_predict(audio_f32: np.ndarray, url: str) -> dict:
    encoded = base64.b64encode(audio_f32.astype(np.float32).tobytes()).decode()
    resp = httpx.post(
        f"{url}/predict",
        json={"audio_b64": encoded},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Smart Turn REST 테스트")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--wav", help="테스트할 WAV 파일 경로")
    parser.add_argument("--duration", type=float, default=5.0, help="녹음 시간 (초, 기본 5)")
    args = parser.parse_args()

    # 헬스 체크
    try:
        r = httpx.get(f"{args.url}/health", timeout=5.0)
        print(f"서버 상태: {r.json()}")
    except Exception as e:
        print(f"서버 연결 실패: {e}", file=sys.stderr)
        sys.exit(1)

    # 오디오 준비
    if args.wav:
        print(f"WAV 로딩: {args.wav}")
        audio = load_wav(args.wav)
    else:
        audio = record_mic(args.duration)

    print(f"오디오 길이: {len(audio)/RATE:.2f}s ({len(audio)} 샘플)")

    # 예측 요청
    t0 = time.perf_counter()
    result = send_predict(audio, args.url)
    elapsed = (time.perf_counter() - t0) * 1000

    pred = result["prediction"]
    prob = result["probability"]
    label = result["label"]
    inf_ms = result["inference_ms"]
    marker = "✓" if pred == 1 else "✗"
    print(f"\n결과: {marker} {label}")
    print(f"  확률(완료): {prob:.4f}")
    print(f"  서버 추론: {inf_ms:.1f}ms  /  왕복: {elapsed:.1f}ms")


if __name__ == "__main__":
    main()
