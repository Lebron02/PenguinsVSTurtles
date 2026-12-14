from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    runtime: str
    providers: list[str]
    gradcam_available: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    img_size: int
    classes: list[str]
    class_labels_pl: dict[str, str]
    positive_class: str
    threshold: float
    runtime: str
    onnx_file: str
    metrics: dict
    onnx_verification: dict


class ImageInfo(BaseModel):
    filename: str
    original_width: int
    original_height: int
    original_mode: str
    file_size_bytes: int
    model_input_size: str


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description='Nazwa przewidzianej klasy (penguin lub turtle)')
    predicted_label: str = Field(..., description='Polska etykieta przewidzianej klasy')
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    logit: float
    threshold: float
    inference_time_ms: float
    runtime: str
    model_name: str
    low_confidence_warning: bool
    image_info: ImageInfo
    gradcam_overlay: Optional[str] = None
    gradcam_time_ms: Optional[float] = None
    gradcam_target_label: Optional[str] = None
