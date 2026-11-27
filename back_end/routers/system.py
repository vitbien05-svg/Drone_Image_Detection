from fastapi import APIRouter

from back_end.models.registry import ml

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/models")
def list_models():
    return {"models": list(ml)}
