"""
Smart Turn v3 API Server
- POST /predict   : base64-encoded float32 PCM 오디오 → 발화 완료 여부 예측
- WebSocket /ws   : 실시간 int16 PCM 스트리밍 → 서버-사이드 Silero VAD + 예측
"""

import asyncio
import base64
import math
import os
import time
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from transformers import WhisperFeatureExtractor

# ─── 상수 ─────────────────────────────────────────────────────────────────────
RATE = 16000
CHUNK = 512                  # Silero VAD가 요구하는 16 kHz 기준 청크 크기
MAX_DURATION_S = 8
VAD_THRESHOLD = 0.5
PRE_SPEECH_MS = 200          # 발화 시작 전 보존할 선행 버퍼 (ms)
STOP_MS = 200                # 이 만큼의 무음이 이어지면 발화 종료로 판정 (ms)
VAD_RESET_S = 5.0            # Silero VAD 내부 상태 리셋 주기

SILERO_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/"
    "src/silero_vad/data/silero_vad.onnx"
)
SILERO_PATH = os.path.join(os.path.dirname(__file__), "silero_vad.onnx")

# ─── 전역 모델 ─────────────────────────────────────────────────────────────────
_smart_turn_session: Optional[ort.InferenceSession] = None
_feature_extractor: Optional[WhisperFeatureExtractor] = None


# ─── 유틸리티 ──────────────────────────────────────────────────────────────────
def _pad_or_trim(audio: np.ndarray, n_sec: int = 8, sr: int = RATE) -> np.ndarray:
    max_n = n_sec * sr
    if len(audio) > max_n:
        return audio[-max_n:]
    if len(audio) < max_n:
        return np.pad(audio, (max_n - len(audio), 0), mode="constant")
    return audio


def _build_onnx_session(path: str, n_threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = n_threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def _predict(audio: np.ndarray) -> dict:
    audio = _pad_or_trim(audio.astype(np.float32))
    feats = _feature_extractor(
        audio,
        sampling_rate=RATE,
        return_tensors="np",
        padding="max_length",
        max_length=MAX_DURATION_S * RATE,
        truncation=True,
        do_normalize=True,
    ).input_features.squeeze(0).astype(np.float32)

    feats = np.expand_dims(feats, 0)
    prob = _smart_turn_session.run(None, {"input_features": feats})[0][0].item()
    pred = 1 if prob > 0.5 else 0
    return {
        "prediction": pred,
        "probability": round(prob, 4),
        "label": "Complete" if pred else "Incomplete",
    }


# ─── Silero VAD 래퍼 ───────────────────────────────────────────────────────────
class SileroVAD:
    _CONTEXT = 64

    def __init__(self, model_path: str):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"], sess_options=opts
        )
        self._reset()

    def _reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, self._CONTEXT), dtype=np.float32)
        self._last_reset = time.time()

    def prob(self, chunk_f32: np.ndarray) -> float:
        if time.time() - self._last_reset >= VAD_RESET_S:
            self._reset()
        x = np.reshape(chunk_f32, (1, -1))
        x = np.concatenate((self._ctx, x), axis=1)
        out, self._state = self._sess.run(
            None,
            {
                "input": x.astype(np.float32),
                "state": self._state,
                "sr": np.array(RATE, dtype=np.int64),
            },
        )
        self._ctx = x[:, -self._CONTEXT:]
        return float(out[0][0])


# ─── 앱 수명 주기 ──────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _smart_turn_session, _feature_extractor

    print("▶ smart-turn-v3.2-cpu 모델 로딩 중...")
    model_path = hf_hub_download(
        repo_id="pipecat-ai/smart-turn-v3",
        filename="smart-turn-v3.2-cpu.onnx",
    )
    _smart_turn_session = _build_onnx_session(model_path)
    _feature_extractor = WhisperFeatureExtractor(chunk_length=8)
    print("▶ Smart Turn 모델 준비 완료")

    if not os.path.exists(SILERO_PATH):
        print("▶ Silero VAD 모델 다운로드 중...")
        urllib.request.urlretrieve(SILERO_URL, SILERO_PATH)
        print("▶ Silero VAD 준비 완료")
    else:
        print("▶ Silero VAD 캐시 사용")

    yield  # 서버 실행


# ─── FastAPI 앱 ────────────────────────────────────────────────────────────────
app = FastAPI(title="Smart Turn v3 API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# ── REST: 상태 확인 ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "smart-turn-v3.2-cpu", "sample_rate": RATE}


# ── REST: 단일 오디오 세그먼트 예측 ─────────────────────────────────────────
class PredictRequest(BaseModel):
    audio_b64: str   # float32 PCM @ 16 kHz, base64 인코딩


class PredictResponse(BaseModel):
    prediction: int       # 1=Complete, 0=Incomplete
    probability: float
    label: str
    inference_ms: float


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    raw = base64.b64decode(req.audio_b64)
    audio = np.frombuffer(raw, dtype=np.float32).copy()
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    result = await loop.run_in_executor(None, _predict, audio)
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result


# ── WebSocket: 실시간 스트리밍 ───────────────────────────────────────────────
@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    """
    클라이언트는 int16 mono PCM을 CHUNK(512) 샘플 단위로 전송.
    서버가 Silero VAD로 발화 구간을 감지하고, 발화 종료 시 smart-turn 예측을 반환.

    서버 → 클라이언트 JSON 이벤트:
        {"event": "speech_start"}
        {"event": "prediction", "prediction": 0|1, "probability": float,
         "label": str, "duration_s": float, "inference_ms": float}
    """
    await websocket.accept()

    vad = SileroVAD(SILERO_PATH)
    loop = asyncio.get_running_loop()

    chunk_ms = (CHUNK / RATE) * 1000.0
    pre_chunks = math.ceil(PRE_SPEECH_MS / chunk_ms)
    stop_chunks = math.ceil(STOP_MS / chunk_ms)
    max_chunks = math.ceil(MAX_DURATION_S * RATE / CHUNK)

    pre_buf: deque = deque(maxlen=pre_chunks)
    segment: list = []
    speech_active = False
    trailing_silence = 0
    since_trigger = 0

    try:
        while True:
            data = await websocket.receive_bytes()

            # int16 → float32
            int16 = np.frombuffer(data, dtype=np.int16)
            if len(int16) != CHUNK:
                continue
            f32 = int16.astype(np.float32) / 32768.0

            is_speech = vad.prob(f32) > VAD_THRESHOLD

            if not speech_active:
                pre_buf.append(f32)
                if is_speech:
                    segment = list(pre_buf)
                    segment.append(f32)
                    speech_active = True
                    trailing_silence = 0
                    since_trigger = 1
                    await websocket.send_json({"event": "speech_start"})
            else:
                segment.append(f32)
                since_trigger += 1
                trailing_silence = 0 if is_speech else trailing_silence + 1

                end_of_turn = (
                    trailing_silence >= stop_chunks or since_trigger >= max_chunks
                )
                if end_of_turn:
                    audio = np.concatenate(segment).astype(np.float32)
                    t0 = time.perf_counter()
                    result = await loop.run_in_executor(None, _predict, audio)
                    result["event"] = "prediction"
                    result["duration_s"] = round(len(audio) / RATE, 2)
                    result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    await websocket.send_json(result)

                    segment.clear()
                    pre_buf.clear()
                    speech_active = False
                    trailing_silence = 0
                    since_trigger = 0

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws] 오류: {e}")
