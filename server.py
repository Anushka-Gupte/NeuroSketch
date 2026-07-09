from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import base64
import io
import time
import os

# Re-Define the same ANN Architecture
class NeuroSketchANN(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_size, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),        nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def get_activations(self, x):
        acts, n = {}, 1
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                acts[f"layer_{n}"] = x.detach().cpu().numpy().flatten().tolist()
                n += 1
        return acts

# Load the trained model at startup
app = FastAPI(
    title="NeuroSketch API",
    description="Real-time sketch recognition using a pure ANN",
    version="1.0.0"
)

# Allow the frontend (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable - loaded once at startup
model = None
categories = []
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
async def load_model():
    global model, categories

    model_path = "neurosketch_model.pt"
    if not os.path.exists(model_path):
        print(f"WARNING: {model_path} not found. Run train.py first!")
        return

    # Load the checkpoint saved by train.py
    checkpoint = torch.load(model_path,map_location=device)
    categories = checkpoint["categories"]
    input_size = checkpoint["input_size"]
    num_classes = checkpoint["num_classes"]

    model = NeuroSketchANN(input_size, num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()        # disables droupout for inference

    print(f"Model loaded! {num_classes} categories, Val Acc: {checkpoint['val_acc']:.1f}%")
    print(f"Device: {device}")


# Define request / response shapes
class PredictRequest(BaseModel):
    image: str      # base64-encoded PNG from the canvas

class Prediction(BaseModel):
    category: str
    confidence: float   # 0.0 to 1.0

class PredictResponse(BaseModel):
    top5: list[Prediction]
    all_scores: dict[str, float]
    activations: dict       # neuron activations per layer
    inference_ms: float     # how long inference took


# Image Preprocessing
def preprocess_image(base64_str: str) -> torch.Tensor:
    # Remove data URL prefix if present
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    
    # Decode base64 -> bytes  -> PIL image
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")    # grayscale

    # Resize to 28x28 (what the ANN was trained on)
    img = img.resize((28,28), Image.LANCZOS)

    # Convert to numpy array
    img_array = np.array(img).astype(np.float32)

    # Normalize to [0,1]
    img_array = img_array / 255.0

    # Canvas draws black on white → pixel 0 = stroke, 255 = background
    # But training data: 255 = stroke, 0 = background
    # So we flip it:
    img_array = 1.0 - img_array

    # Flatten: (28,28) -> (784,)
    img_array = img_array.flatten()

    # Add batch dimension: (784,) -> (1,784)
    return torch.tensor(img_array).unsqueeze(0).to(device)


# API Endpoints
@app.get("/")
async def root():
    return {"message": "NeuroSketch API is running!", "categories":len(categories)}

@app.get("/app", response_class=HTMLResponse)
async def serve_frontend():
    # Get the directory where server.py lives
    base_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(base_dir, "index.html")
    
    if not os.path.exists(html_path):
        return HTMLResponse(content=f"index.html not found at {html_path}", status_code=404)
    
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/categories")
async def get_categories():
    """Returns all 50 drawable categories"""
    return {"categories": categories, "count": len(categories)}


@app.get("/health")
async def health():
    """Health check - useful for deployment monitoring"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device),
        "num_categories": len(categories)
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Main prediction endpoint
    Accepts a base64 canvas image, returns top-5 predictions + neuron activations
    """
    if model is None:
        raise HTTPException(status_code=503,detail="Model not loaded. Run train.py first.")
    
    start_time = time.time()

    try:
        # Preprocess the canvas drawing
        tensor = preprocess_image(request.image)

        with torch.no_grad():
            # Forward Pass - get raw score (logits) for all 50 categories
            logits = model(tensor)

            # Convert logits -> probabilities using Softmax
            # softmax(x_i) = e^x_i / sum(e^x_j) - all probs sum to 1.0
            probs = torch.softmax(logits, dim=1).squeeze()

            # Get neuron activations for visualization
            activations = model.get_activations(tensor)

        # Convert to python lists
        probs_list = probs.cpu().numpy().tolist()

        # Build full scores dict
        all_scores = {cat: round(float(prob),4) for cat, prob in zip(categories,probs_list)}

        # Top-5  predictions
        top5_indices = np.argsort(probs_list)[::-1][:5]
        top5 = [
            Prediction(category=categories[i], confidence=round(probs_list[i],4))
            for i in top5_indices
        ]

        inference_ms = round((time.time() - start_time) * 1000, 2)

        # Compress activations (sample every 4th neuron for smaller payload)
        compressed_activations = {
            layer: vals[::4] for layer, vals in activations.items()
        }

        return PredictResponse(
            top5 = top5,
            all_scores=all_scores,
            activations=compressed_activations,
            inference_ms=inference_ms
        )

    except Exception as e:
        raise HTTPException(status_code=400,detail=f"Prediction failed:{str(e)}")
    

@app.get("/debug")
async def debug():
    """Shows what the model predicts for a blank white canvas."""
    blank = np.ones((28, 28), dtype=np.float32)  # all white
    t = torch.tensor(blank.flatten()).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(t)
        probs  = torch.softmax(logits, dim=1).squeeze().tolist()
    return {cat: round(p, 4) for cat, p in zip(categories, probs)}


@app.get("/demo")
async def demo_predict():
    """
    Test endpoint with a blank image - useful for checking the API works
    without needing the frontend
    """
    blank = np.zeros((28,28),dtype=np.uint8)
    img = Image.fromarray(blank)
    buffer = io.BytesIO
    img.save(buffer,format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode()

    return await predict(PredictRequest(image=b64))