from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI

from back_end.models.registry import load_all, unload_all, resolve_device
from back_end.routers import detection
from back_end.routers import system


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] device={resolve_device()} | CUDA={torch.cuda.is_available()}")
    load_all()
    yield
    unload_all()


app = FastAPI(title="Drone Detection API", lifespan=lifespan)

app.include_router(system.router)
app.include_router(detection.router)
