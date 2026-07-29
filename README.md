Real-Time ASL Interpreter

A real-time American Sign Language (ASL) interpreter built using PyTorch, OpenCV, and EfficientNet-B0. It captures video from a webcam, detects hand gestures in a designated Region of Interest (ROI), and translates them into text.

Features

High Accuracy: Uses Transfer Learning on EfficientNet-B0.

Real-Time Inference: Optimized for fast webcam translation (~30 FPS).

Sentence Builder: Built-in Tkinter GUI to construct words using gestures.

Setup Instructions:

1. Clone the repository:

Git clone [https://github.com/dawangowda/asl-interpreter.git](https://github.com/dawangowda/asl-interpreter.git)


2. Create a virtual environment and install dependencies:

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt


3. Run the application:

python realtime_app.py
