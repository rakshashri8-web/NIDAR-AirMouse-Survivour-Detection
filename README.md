# NIDAR AirMouse - Survivor Detection

## Overview
This project detects people (potential survivors) in images using
a Faster R-CNN object detection model.

## Model Architecture
- Faster R-CNN
- ResNet50-FPN backbone
- PyTorch and Torchvision
- Classes: Background (0), Person (1)

## Project Files
- model.py: Model architecture
- dataset.py: Dataset loading and YOLO annotation conversion
- inference.py: Image-based survivor detection
- requirements.txt: Python dependencies

## Installation
```bash
pip install -r requirements.txt
