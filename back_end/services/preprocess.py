import io

from fastapi import HTTPException, UploadFile
from PIL import Image


def read_image(file: UploadFile) -> Image.Image:
    data = file.file.read()
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="File is not a valid image")
