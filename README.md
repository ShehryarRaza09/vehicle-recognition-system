# 🚗 Vehicle Recognition System

Detect and label vehicles in images, videos and webcam streams with **YOLOv8** (Ultralytics),
served through a **FastAPI** REST API or a command-line tool.

### Features
- ✅ Detects **bicycles, cars, motorcycles, buses, trucks, trains, boats and airplanes** (COCO classes)
- ✅ Also reports people, birds, cats and dogs, while hiding people who are *riding* a bicycle/motorcycle
- ✅ Image, video and webcam modes
- ✅ REST API with image and video endpoints (interactive docs at `/docs`)
- ✅ GPU acceleration when CUDA is available
- 🧪 Experimental: a ResNet-50 + attention classifier (`models/cnn_model.py`) and training code (`train/`)
  for fine-grained vehicle classes. **No trained weights are included**; the detector above is what the API uses.

## Installation

```bash
git clone https://github.com/ShehryarRaza09/vehicle-recognition-system.git
cd vehicle-recognition-system

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

The YOLOv8 weights (`yolov8m.pt`, ~50 MB) are downloaded automatically on first use.

## Usage

### Command line

```bash
# Image -> prints detections and saves <name>_detected.jpg
python main.py --mode image --input car.jpg

# Video -> shows a live window; add --output to save the annotated video
python main.py --mode video --input traffic.mp4 --output traffic_detected.mp4

# Webcam
python main.py --mode webcam --camera 0
```

### REST API

```bash
python main.py --mode api --port 8000
```

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info |
| GET | `/health` | Health check |
| GET | `/classes` | Supported vehicle classes |
| POST | `/predict/image` | Upload an image (`file`), returns detections as JSON |
| POST | `/predict/image/annotated` | Upload an image, returns it as JPEG with the vehicle boxes drawn (viewable in `/docs`) |
| POST | `/predict/video` | Upload an `.mp4` (`file`), returns the annotated video |

Example:

```bash
curl -F "file=@car.jpg" http://localhost:8000/predict/image
```

```json
{
  "predictions": [
    {"class_id": 2, "class_name": "Car", "confidence": 0.91, "bbox": [34, 50, 310, 220], "rank": 1}
  ],
  "vehicle_type": "land",
  "top_class": {"class_id": 2, "class_name": "Car", "confidence": 0.91, "bbox": [34, 50, 310, 220], "rank": 1},
  "vehicle_count": 1
}
```

`class_id` is the COCO class id. `top_class` is the most confident *vehicle* (or `null` if none was found).

### Docker

```bash
docker compose up --build
```

## Tests

```bash
pytest
```

Unit tests live in `tests/`. The `test_*.py` / `debug_*.py` scripts in the project root are manual checks
(they load real weights, open videos or call a running API).

## Project Structure

```
main.py              CLI entry point (api / image / video / webcam)
real_detector.py     YOLOv8 detector used by the CLI and API
api/app.py           FastAPI application
models/              YOLO wrapper + experimental classifier models
inference/           Inference helpers for the experimental classifier
train/               Training / evaluation code for the classifier
utils/               Image, video, visualisation, metrics and logging helpers
config/              YAML configuration + loader
tests/               Unit tests
```
