from contextlib import asynccontextmanager
from typing import Dict, Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from core.interface import BaseAudioTool, PredictionResult
from core.preprocessing import load_audio_bytes
from tools.street_sounds import StreetSoundsTool
from tools.deepfake import DeepfakeDetectionTool
from tools.baby_audio import BabyAudioTool
from tools.emotion import SpeechEmotionTool
from tools.localization import SoundLocalizationTool
from tools.music_transcription import MusicTranscriptionTool
from tools.pronunciation import PronunciationCoachTool


TOOL_REGISTRY: Dict[str, BaseAudioTool] = {
    "street_sounds": StreetSoundsTool(),
    "deepfake": DeepfakeDetectionTool(),
    "baby_audio": BabyAudioTool(),
    "emotion": SpeechEmotionTool(),
    "localization": SoundLocalizationTool(),
    "music_transcription": MusicTranscriptionTool(),
    "pronunciation": PronunciationCoachTool(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all tool models once when the server boots
    for tool in TOOL_REGISTRY.values():
        tool.load_model()
    yield


app = FastAPI(
    title="SIXENSE Audio Intelligence API",
    description="Unified FastAPI backend serving all seven SIXENSE audio intelligence tools.",
    version="0.1.0",
    lifespan=lifespan,
)

# Enable CORS so the React Vite dev server can communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "project": "SIXENSE",
        "available_tools": list(TOOL_REGISTRY.keys()),
    }


@app.post("/api/predict/{tool_name}", response_model=PredictionResult)
async def predict_audio(
    tool_name: str,
    file: UploadFile = File(...),
    reference_text: Optional[str] = Form(default=None),
    instrument_mode: str = Form(default="mix"),
):
    if tool_name not in TOOL_REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown tool '{tool_name}'. Available tools: {list(TOOL_REGISTRY.keys())}",
        )

    tool = TOOL_REGISTRY[tool_name]
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        keep_channels = tool.requires_multichannel or (
            tool_name == "music_transcription" and instrument_mode != "mix"
        )
        audio, sr = load_audio_bytes(
            raw_bytes,
            mono=not keep_channels,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")

    try:
        return tool.predict(
            audio,
            sr,
            reference_text=reference_text,
            instrument_mode=instrument_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
