"""
Backend API for AI Image Detection & Object Detection
Uses FastAPI for the web framework, PyTorch for AI/Real classification,
and YOLOv8 from ultralytics for object detection.
"""

import os
import time
import uuid
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
from ultralytics import YOLO
import cv2

# ---------------------------------------------------------------------------
# Setup directories
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Image Detector API",
    description="Detects AI-generated vs Real images and performs object detection",
    version="1.0.0",
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Device configuration
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
CLASSIFIER_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# AI vs Real Image Classifier Model
# ---------------------------------------------------------------------------
class AIvsRealClassifier(nn.Module):
    """
    Simple CNN-based classifier to distinguish AI-generated from real images.
    For production, fine-tune a pretrained ResNet or EfficientNet.
    """
    def __init__(self, num_classes: int = 2):
        super(AIvsRealClassifier, self).__init__()
        # Using a small EfficientNet-style architecture
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def load_classifier_model(model_path: Path):
    """Load the AI vs Real classifier. If no trained model exists, return a new one."""
    model = AIvsRealClassifier(num_classes=2)
    if model_path.exists():
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(f"Loaded classifier from {model_path}")
    else:
        print("WARNING: No pretrained classifier found. Using randomly initialized model.")
        print("         Results may be inaccurate until model is trained.")
    model.to(DEVICE)
    model.eval()
    return model


def load_yolo_model():
    """Load YOLOv8 model for object detection."""
    try:
        # Download YOLOv8n if not present (smallest, fastest)
        model = YOLO("yolov8n.pt")
        print("Loaded YOLOv8n model")
        return model
    except Exception as e:
        print(f"Error loading YOLO: {e}")
        return None


CLASSIFIER_PATH = MODELS_DIR / "ai_vs_real_classifier.pth"
classifier_model = load_classifier_model(CLASSIFIER_PATH)
yolo_model = load_yolo_model()

# Class labels for AI vs Real
CLASS_LABELS = ["AI-Generated", "Real Image"]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def predict_ai_vs_real(image_path: Path) -> dict:
    """
    Classify image as AI-generated or Real.
    Returns dict with label and confidence.
    """
    image = Image.open(image_path).convert("RGB")
    input_tensor = CLASSIFIER_TRANSFORM(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = classifier_model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
    
    label = CLASS_LABELS[predicted_class.item()]
    conf_percent = round(confidence.item() * 100, 2)
    
    return {
        "label": label,
        "confidence": conf_percent,
        "all_probabilities": {
            CLASS_LABELS[i]: round(probabilities[0][i].item() * 100, 2)
            for i in range(len(CLASS_LABELS))
        }
    }


def detect_objects(image_path: Path, result_path: Path) -> List[dict]:
    """
    Run YOLO object detection on the image.
    Saves annotated image to result_path.
    Returns list of detected objects with labels and confidence.
    """
    if yolo_model is None:
        return []
    
    results = yolo_model(str(image_path), verbose=False)
    detections = []
    
    # Read original image for annotation
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = round(box.conf[0].item() * 100, 2)
                cls_id = int(box.cls[0].item())
                cls_name = result.names[cls_id]
                
                detections.append({
                    "label": cls_name,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })
                
                # Draw bounding box
                color = (0, 255, 0)  # Green
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label_text = f"{cls_name}: {conf}%"
                cv2.putText(img, label_text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Save annotated image
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(result_path), img_bgr)
    
    return detections


# ---------------------------------------------------------------------------
# API Models (Pydantic)
# ---------------------------------------------------------------------------
class DetectionResult(BaseModel):
    label: str
    confidence: float
    bbox: Optional[List[int]] = None


class AnalysisResponse(BaseModel):
    id: str
    filename: str
    ai_vs_real: dict
    objects: List[DetectionResult]
    processing_time_ms: float
    result_image_url: Optional[str] = None


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "AI Image Detection API", "status": "running"}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)):
    """
    Upload an image and get AI vs Real classification + object detection.
    """
    start_time = time.time()
    
    # Validate file type
    allowed_extensions = {".jpg", ".jpeg", ".png"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {allowed_extensions}"
        )
    
    # Save uploaded file
    unique_id = str(uuid.uuid4())
    upload_path = UPLOAD_DIR / f"{unique_id}{file_ext}"
    result_path = RESULTS_DIR / f"{unique_id}_annotated{file_ext}"
    
    with open(upload_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        # Run AI vs Real classification
        ai_result = predict_ai_vs_real(upload_path)
        
        # Run object detection
        objects = detect_objects(upload_path, result_path)
        
        processing_time = round((time.time() - start_time) * 1000, 2)
        
        return AnalysisResponse(
            id=unique_id,
            filename=file.filename,
            ai_vs_real=ai_result,
            objects=[DetectionResult(**obj) for obj in objects],
            processing_time_ms=processing_time,
            result_image_url=f"/results/{unique_id}_annotated{file_ext}"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-multiple")
async def analyze_multiple_images(files: List[UploadFile] = File(...)):
    """
    Upload multiple images for batch analysis.
    """
    results = []
    for file in files:
        # Reuse single analyze logic
        result = await analyze_image(file)
        results.append(result)
    return {"results": results}


@app.get("/results/{filename}")
def get_result_image(filename: str):
    """Serve the annotated result image."""
    file_path = RESULTS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Result image not found")
    return FileResponse(file_path)


@app.get("/download/{result_id}")
def download_result(result_id: str):
    """Download the annotated result image."""
    # Find any file starting with result_id in results dir
    for file_path in RESULTS_DIR.glob(f"{result_id}*"):
        return FileResponse(
            file_path,
            media_type="image/png",
            filename=f"annotated_{file_path.name}"
        )
    raise HTTPException(status_code=404, detail="Result not found")


@app.get("/history")
def get_history():
    """Return list of all processed images (basic history)."""
    history = []
    for upload_file in UPLOAD_DIR.iterdir():
        if upload_file.is_file():
            file_id = upload_file.stem
            result_file = RESULTS_DIR / f"{file_id}_annotated{upload_file.suffix}"
            history.append({
                "id": file_id,
                "filename": upload_file.name,
                "has_result": result_file.exists(),
                "result_url": f"/results/{result_file.name}" if result_file.exists() else None
            })
    return {"history": history}


# ---------------------------------------------------------------------------
# Run server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

