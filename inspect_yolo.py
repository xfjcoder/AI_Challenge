from ultralytics import YOLO
import sys

model_path = "/home/cstu/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/best.pt"
try:
    model = YOLO(model_path)
    print(f"Model Names: {model.names}")
except Exception as e:
    print(f"Error loading model: {e}")
