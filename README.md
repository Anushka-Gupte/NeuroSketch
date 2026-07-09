
#  NeuroSketch

### Real-time sketch recognition powered by a pure Artificial Neural Network

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

Draw anything on the canvas — a cat, a house, a guitar — and watch a neural network identify it in real time with live confidence scores and neuron activation visualization.

[**Live Demo**](https://anushkagupte06-neurosketch.hf.space/app) · [**Report a Bug**](https://github.com/yourusername/neurosketch/issues) · [**Request a Feature**](https://github.com/yourusername/neurosketch/issues)

</div>

---

## Demo



https://github.com/user-attachments/assets/39578bd8-b0b7-4136-941d-fd931f25c001



## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Results](#-results)
- [Deployment](#-deployment)
- [Contributing](#-contributing)

---

## 🔍 Overview

NeuroSketch is an end-to-end deep learning project that recognizes hand-drawn sketches using a **fully-connected Artificial Neural Network (ANN)** — no convolutional layers, no pre-trained weights, no shortcuts.

Trained on **Google's Quick Draw dataset** (45 categories, ~225,000 samples), the model runs inference in under 200ms and streams predictions back to the browser as the user draws.

This project was built to demonstrate core ANN fundamentals — backpropagation, activation functions, batch normalization, dropout, and model serving — in a real, deployable application.

---

## ✨ Features

- **Live predictions** — ANN runs inference every 400ms while you draw, no button press needed
- **Top-5 confidence bars** — animated probability breakdown across all categories
- **Neuron activation heatmap** — visualize which hidden-layer neurons fire for each drawing
- **Pure ANN** — zero convolutional layers; every weight is in a fully-connected layer
- **REST API** — FastAPI backend with `/predict`, `/health`, `/categories`, and `/debug` endpoints
- **Sub-200ms inference** — lightweight model designed for real-time use
- **Mobile friendly** — touch events supported on the canvas

**Total parameters: ~560,000**

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/neurosketch.git
cd neurosketch

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the ANN
#    Downloads Quick Draw data automatically (~500MB)
#    Takes ~20 mins on CPU, ~5 mins on GPU
python train.py

# 4. Start the API
python -m uvicorn server:app --reload --port 8000

# 5. Open index.html in your browser
```

> **Want to test immediately without training?**
> Run `python create_dummy_model.py` to generate a random-weight model.
> The app will work end-to-end — predictions will be random until you train properly.

---

## 📁 Project Structure

```
neurosketch/
│
├── train.py                 # ANN training script
├── server.py                # FastAPI backend
├── index.html               # Web frontend (canvas + visualization)
├── create_dummy_model.py    # Generates untrained model for testing
├── requirements.txt
│
├── quickdraw_data/          # Downloaded .npy files (auto-created)
│   ├── cat.npy
│   ├── dog.npy
│   └── ...
│
├── neurosketch_model.pt     # Saved model checkpoint (after training)
└── training_curves.png      # Loss and accuracy plots (after training)
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Training samples | ~180,000 |
| Validation samples | ~45,000 |
| Categories | 45 |
| Best validation accuracy | ~85% |
| Inference latency | < 200ms (CPU) |
| Model size | ~2.3 MB |

---

## ☁️ Deployment

### Hugging Face Spaces (free)

```bash
pip install huggingface_hub
huggingface-cli login

# Create a new Space at huggingface.co/new-space, then:
git init
git add .
git commit -m "Initial commit"
git remote add origin https://huggingface.co/spaces/yourusername/neurosketch
git push origin main
```

Your app will be live at `https://huggingface.co/spaces/yourusername/neurosketch`.

---

## Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

### Ideas for contribution

- Add CNN variant and compare accuracy vs pure ANN
- Implement learning rate finder (Leslie Smith method)
- Add data augmentation (random rotations, shifts)
- Export model to ONNX for browser-side inference
