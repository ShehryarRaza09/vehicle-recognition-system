from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import cv2
import numpy as np
from pathlib import Path
import tempfile
import shutil

router = APIRouter()

@router.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    # Implementation
    pass

@router.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    # Implementation
    pass

@router.get("/classes")
async def get_classes():
    """Get all vehicle classes"""
    from data.dataset import get_vehicle_classes
    return get_vehicle_classes()