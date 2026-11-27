from pydantic import BaseModel


class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: list[float]


class PredictResponse(BaseModel):
    model: str
    mode: str
    num_forwards: int
    num_detections: int
    counts: dict[str, int]
    latency_ms: float
    detections: list[Detection]
