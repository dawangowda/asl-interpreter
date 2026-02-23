import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import json
import os
import tkinter as tk
from tkinter import ttk, messagebox

# --- CONFIGURATION ---
MODEL_PATH = 'asl_model_efficientnet.pth' 
LABELS_PATH = 'class_indices.json'
IMAGE_SIZE = (128, 128)

class ASLApp:
    def __init__(self, window, window_title="Pro ASL Interpreter"):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1100x750") # Slightly taller for status bar
        self.window.configure(bg="#f0f0f0")

        # Application State
        self.is_running = True
        self.current_char = "--"
        self.confidence = 0.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using Device: {self.device}")
        
        # Load Resources
        self.model, self.labels = self.load_resources()
        
        # Preprocessing Transforms
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # Create GUI Layout
        self.create_widgets()
        
        # Camera Setup
        self.cap = cv2.VideoCapture(0)
        self.roi_coords = (100, 100, 300, 300) # x, y, w, h
        
        # Start Loop
        self.update()

    def load_resources(self):
        # Debugging: Print Absolute Paths
        abs_model_path = os.path.abspath(MODEL_PATH)
        abs_labels_path = os.path.abspath(LABELS_PATH)
        print(f"Looking for model at: {abs_model_path}")
        
        if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
            error_msg = f"Files missing!\n\nCannot find:\n{abs_model_path}\nor\n{abs_labels_path}\n\nPlease run 'train_asl_model.py' first."
            print(error_msg)
            messagebox.showerror("Missing Resources", error_msg)
            return None, None
            
        # 1. Load Labels
        print("Loading Labels...")
        try:
            with open(LABELS_PATH, 'r') as f:
                labels_raw = json.load(f)
            labels = {int(k): v for k, v in labels_raw.items()}
            num_classes = len(labels)
            print(f"Loaded {num_classes} classes.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load labels: {e}")
            return None, None
        
        # 2. Rebuild Model Architecture
        print(f"Loading EfficientNet-B0 on {self.device}...")
        try:
            model = models.efficientnet_b0(weights=None)
            
            # Reconstruct the exact classifier head from training
            model.classifier[1] = nn.Sequential(
                nn.Linear(1280, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
            
            # Load the trained state dictionary
            state_dict = torch.load(MODEL_PATH, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            print("✅ Model Loaded Successfully")
            return model, labels
            
        except RuntimeError as e:
            # Common error: Shape mismatch if num_classes changed
            err = f"Model Shape Mismatch.\nDid you retrain with different classes?\n\nDetails: {e}"
            print(err)
            messagebox.showerror("Model Load Error", err)
            return None, None
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            messagebox.showerror("Model Load Error", str(e))
            return None, None

    def create_widgets(self):
        # --- Main Layout Frames ---
        left_frame = tk.Frame(self.window, width=700, height=700, bg="#2c3e50")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        right_frame = tk.Frame(self.window, width=400, bg="#ecf0f1")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)

        # --- Video Feed (Left) ---
        self.video_label = tk.Label(left_frame, bg="#2c3e50")
        self.video_label.pack(expand=True)
        
        # Status Bar
        status_text = "Status: Model Loaded" if self.model else "Status: MODEL MISSING - RUN TRAINING"
        status_color = "#27ae60" if self.model else "#c0392b"
        self.status_label = tk.Label(left_frame, text=status_text, bg=status_color, fg="white", font=("Arial", 10))
        self.status_label.pack(fill=tk.X, side=tk.BOTTOM)

        # --- Dashboard (Right) ---
        # 1. Header
        tk.Label(right_frame, text="Translation Dashboard", font=("Helvetica", 24, "bold"), bg="#ecf0f1", fg="#2c3e50").pack(pady=20)

        # 2. Prediction Display
        self.pred_frame = tk.Frame(right_frame, bg="white", bd=2, relief=tk.GROOVE)
        self.pred_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(self.pred_frame, text="Detected Letter:", font=("Helvetica", 12), bg="white", fg="#7f8c8d").pack(pady=5)
        self.char_label = tk.Label(self.pred_frame, text="--", font=("Helvetica", 64, "bold"), bg="white", fg="#e74c3c")
        self.char_label.pack(pady=10)

        # 3. Confidence Meter
        tk.Label(right_frame, text="Confidence:", font=("Helvetica", 10), bg="#ecf0f1").pack(pady=(10, 0))
        self.progress = ttk.Progressbar(right_frame, orient=tk.HORIZONTAL, length=300, mode='determinate')
        self.progress.pack(pady=5)
        self.conf_label = tk.Label(right_frame, text="0%", font=("Helvetica", 10), bg="#ecf0f1")
        self.conf_label.pack()

        # 4. Sentence Builder
        tk.Label(right_frame, text="Constructed Text:", font=("Helvetica", 14, "bold"), bg="#ecf0f1", fg="#2c3e50").pack(pady=(30, 5))
        self.text_display = tk.Text(right_frame, height=5, width=30, font=("Consolas", 12))
        self.text_display.pack(padx=20)

        # 5. Buttons
        btn_frame = tk.Frame(right_frame, bg="#ecf0f1")
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="Add Space", command=lambda: self.add_to_text(" "), bg="#3498db", fg="white", width=10).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Delete", command=self.delete_last, bg="#e67e22", fg="white", width=10).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Clear All", command=self.clear_all, bg="#c0392b", fg="white", width=22).grid(row=1, column=0, columnspan=2, pady=10)
        
        # Add Current Button
        tk.Button(right_frame, text="Append Current Letter", command=self.append_current, bg="#27ae60", fg="white", font=("Helvetica", 12, "bold"), height=2).pack(fill=tk.X, padx=20)

    def add_to_text(self, char):
        self.text_display.insert(tk.END, char)
        
    def delete_last(self):
        text = self.text_display.get("1.0", tk.END)
        self.text_display.delete("1.0", tk.END)
        self.text_display.insert("1.0", text[:-2]) 

    def clear_all(self):
        self.text_display.delete("1.0", tk.END)

    def append_current(self):
        if self.current_char != "--" and self.current_char != "Unknown":
            if self.current_char == "space":
                self.add_to_text(" ")
            elif self.current_char == "del":
                self.delete_last()
            elif self.current_char == "nothing":
                pass
            else:
                self.add_to_text(self.current_char)

    def update(self):
        ret, frame = self.cap.read()
        if ret:
            # 1. Flip and Prepare Frame
            frame = cv2.flip(frame, 1)
            x, y, w, h = self.roi_coords
            
            # 2. Extract ROI
            roi = frame[y:y+h, x:x+w]
            
            # 3. PyTorch Inference
            if self.model and roi.size != 0:
                try:
                    # Convert BGR (OpenCV) to RGB (PyTorch/PIL)
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(roi_rgb)
                    
                    # Apply transforms and add batch dimension
                    input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        output = self.model(input_tensor)
                        probabilities = torch.nn.functional.softmax(output, dim=1)
                        
                        conf, predicted = torch.max(probabilities, 1)
                        
                        idx = predicted.item()
                        confidence = conf.item()
                    
                    # Update State
                    self.confidence = confidence
                    self.current_char = self.labels.get(idx, "Unknown")
                    
                    # Update GUI Labels
                    color = "#e74c3c" # Red (Low)
                    if confidence > 0.7: color = "#27ae60" # Green (High)
                    elif confidence > 0.4: color = "#f1c40f" # Yellow (Med)
                    
                    self.char_label.config(text=self.current_char, fg=color)
                    self.progress['value'] = confidence * 100
                    self.conf_label.config(text=f"{int(confidence*100)}%")
                except Exception as e:
                    print(f"Inference Error: {e}")

            # 4. Draw UI on Frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Scan Hand Here", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 5. Convert to Tkinter Image
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)
            
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        self.window.after(10, self.update)

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = ASLApp(root)
    root.mainloop()