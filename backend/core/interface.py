from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field


class PredictionResult(BaseModel):
    """Standardized output schema returned by every SIXENSE audio tool."""
    tool: str
    status: str = "success"
    primary_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: Dict[str, float] = Field(default_factory=dict)
    details: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class BaseAudioTool(ABC):
    """
    Abstract base class that every teammate's tool must inherit from.
    Implementing `predict(audio, sample_rate)` guarantees seamless integration
    with the FastAPI router and the React dashboard.
    """

    tool_name: str = "base_tool"
    requires_multichannel: bool = False

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None

    def load_model(self) -> None:
        """Override this method to load pretrained weights/checkpoints once at startup."""
        pass

    @abstractmethod
    def predict(self, audio: np.ndarray, sample_rate: int, **kwargs) -> PredictionResult:
        """
        Run inference on preprocessed audio.

        Args:
            audio: 1D numpy float32 array (mono) or 2D array (channels, samples) for localization.
            sample_rate: Sampling rate in Hz (default 16000 Hz from core.preprocessing).
            **kwargs: Optional tool-specific parameters (e.g., reference_text for pronunciation).

        Returns:
            PredictionResult object.
        """
        raise NotImplementedError
