from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse, Response
from starlette.background import BackgroundTask
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import sys
import os
from pathlib import Path
import tempfile
import shutil
sys.path.append(str(Path(__file__).parent.parent))

from real_detector import RealVehicleDetector

detector = RealVehicleDetector()

app = FastAPI(title="Vehicle Recognition API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return {"message": "🚗 Vehicle Recognition API", "version": "1.0.0"}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/classes")
async def classes():
    return detector.vehicle_classes

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return JSONResponse({"error": "Could not decode image"}, status_code=400)
        # YOLO (ultralytics) expects BGR numpy arrays - exactly what cv2.imdecode returns
        result = detector.predict(image)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/predict/image/annotated",
          responses={200: {"content": {"image/jpeg": {}}}},
          response_class=Response)
async def predict_image_annotated(file: UploadFile = File(...)):
    """Same as /predict/image, but returns the image with the vehicle boxes drawn."""
    contents = await file.read()
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "Could not decode image"}, status_code=400)
    detections = detector.detect(image)
    detector.draw(image, detections)
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        return JSONResponse({"error": "Could not encode result"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Vehicle-Count": str(sum(
                        d['class_name'] in detector.vehicle_classes for d in detections))})

@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            shutil.copyfileobj(file.file, tmp)
            input_path = tmp.name
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            os.remove(input_path)
            return JSONResponse({"error": "Could not open video"}, status_code=400)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30  # some files report 0 FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        output_path = input_path.replace('.mp4', '_processed.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            detections = detector.detect(frame)  # BGR, as YOLO expects
            detector.draw(frame, detections)
            
            cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Detections: {len(detections)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")
        
        cap.release()
        out.release()
        os.remove(input_path)
        
        # Delete the processed file once it has been sent
        return FileResponse(output_path, media_type='video/mp4', filename='processed_video.mp4',
                            background=BackgroundTask(os.remove, output_path))
        
    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)
