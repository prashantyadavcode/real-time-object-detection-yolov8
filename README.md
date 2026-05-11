# YOLO Real-Time Object Detection

This project implements a real-time object detection system using YOLOv8 and OpenCV. The application performs live object detection from a webcam feed and displays bounding boxes, class labels, and confidence scores in real time.

---

## Overview

This project demonstrates:

- Real-time object detection using YOLOv8
- Webcam integration using OpenCV
- Bounding box visualization
- Confidence score filtering
- Real-time inference pipeline
- Pretrained deep learning models

---

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV

---

## Project Structure

object-detection-yolo/

├── detect.py  
├── webcam.py  
├── README.md  

---

## Features

- Real-time webcam detection
- Bounding boxes around detected objects
- Object class labels
- Confidence score display
- Detection filtering using confidence thresholds
- Lightweight and fast inference

---

## YOLO Model

The project uses:

- YOLOv8m (Medium version)

Model Variants:

| Model | Speed | Accuracy |
|------|------|------|
| YOLOv8n | Fastest | Lowest |
| YOLOv8s | Fast | Better |
| YOLOv8m | Balanced | High |
| YOLOv8l | Slower | Very High |
| YOLOv8x | Slowest | Best |

---

## Installation

### 1. Create Virtual Environment

python3 -m venv .venv

source .venv/bin/activate

---

### 2. Install Dependencies

pip install ultralytics opencv-python

---

## Running Real-Time Detection

Run:

python3 webcam.py

Press:

q

to exit the webcam window.

---

## Detection Pipeline

Webcam Frame  
↓  
YOLOv8 Inference  
↓  
Bounding Boxes + Confidence Scores  
↓  
Object Labels  
↓  
Real-Time Display  

---

## Core Concepts Used

- Object Detection
- Bounding Boxes
- Confidence Thresholding
- Real-Time Inference
- Pretrained Deep Learning Models
- OpenCV Visualization

---

## Confidence Thresholding

Weak detections are filtered using:

if confidence < 0.5:
    continue

This helps reduce false positives.

---

## Example Detected Objects

The pretrained YOLO model can detect:

- Person
- Cell Phone
- Laptop
- Bottle
- Chair
- Car
- Dog
- Bicycle
- TV
- Keyboard

and many more objects from the COCO dataset.

---

## Learnings

This project helped in understanding:

- Real-time computer vision systems
- YOLO inference workflow
- Object localization
- Confidence scoring
- OpenCV integration with deep learning

---

## Future Improvements

- Custom object detection training
- Face-specific detection
- Tracking objects across frames
- Deploying as a web application
- FPS optimization
- GPU acceleration

---

## Author

Prashant Yadav

---

## Acknowledgment

Developed as part of a structured PyTorch and Computer Vision learning roadmap.
