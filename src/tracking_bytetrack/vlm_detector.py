"""True Vision-Language Model detector using Grounding DINO."""

import torch
import cv2
import numpy as np
from typing import List, Dict, Tuple
import time
from pathlib import Path
from PIL import Image

# Grounding DINO imports
from groundingdino.util.inference import load_model, predict
import groundingdino.datasets.transforms as T

class VLMDetector:
    """
    Open-vocabulary object detector using Grounding DINO.
    
    Can detect anything you describe in natural language:
    - "person in red shirt"
    - "dog wearing hat"
    - "car with open door"
    - "person holding phone"
    """
    
    def __init__(self,
                 box_threshold=0.35,
                 text_threshold=0.25,
                 device='cpu'):
        """
        Initialize VLM detector.
        
        Args:
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Threshold for text-image matching
            device: 'cuda' or 'cpu'
        """
        print("🔧 Initializing Grounding DINO VLM...")
        
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        
        # Paths
        self.config_path = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        self.checkpoint_path = "weights/groundingdino_swint_ogc.pth"
        
        # Verify files exist
        if not Path(self.config_path).exists():
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        if not Path(self.checkpoint_path).exists():
            raise FileNotFoundError(f"Weights not found: {self.checkpoint_path}")
        
        # Load model
        print(f"📦 Loading model on {device}...")
        self.model = load_model(self.config_path, self.checkpoint_path, device=device)
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        self.inference_times = []
        
        print("✅ Grounding DINO ready!")
        print(f"📍 Device: {device}")
        print(f"📊 Box threshold: {box_threshold}")
        print(f"📊 Text threshold: {text_threshold}")
    
    def detect(self, frame: np.ndarray, text_prompt: str) -> List[Dict]:
        """
        Detect objects based on natural language description.
        
        Args:
            frame: Input frame (BGR from OpenCV)
            text_prompt: Natural language description
        
        Returns:
            List of detections with bbox, confidence, and label
        """
        start = time.time()
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        image_pil = Image.fromarray(image_rgb)
        
        # Transform
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        image_transformed, _ = transform(image_pil, None)
        
        # Run inference
        with torch.no_grad():
            boxes, logits, phrases = predict(
                model=self.model,
                image=image_transformed,
                caption=text_prompt,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                device=self.device
            )
        
        inference_time = (time.time() - start) * 1000
        self.inference_times.append(inference_time)
        if len(self.inference_times) > 30:
            self.inference_times.pop(0)
        
        # Convert to detection format
        h, w = frame.shape[:2]
        detections = []
        
        if boxes is not None and len(boxes) > 0:
            for box, logit, phrase in zip(boxes, logits, phrases):
                # Grounding DINO returns normalized coordinates
                x_center, y_center, width, height = box.cpu().numpy()
                
                # Convert to pixel coordinates
                x1 = int((x_center - width / 2) * w)
                y1 = int((y_center - height / 2) * h)
                x2 = int((x_center + width / 2) * w)
                y2 = int((y_center + height / 2) * h)
                
                # Clamp to bounds
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(logit),
                    'label': phrase,
                    'class_name': phrase
                })
        
        return detections
    
    def calculate_fps(self):
        """Calculate current FPS."""
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        
        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()
        
        return self.fps
    
    def get_avg_inference_time(self):
        """Get average inference time in ms."""
        if not self.inference_times:
            return 0
        return sum(self.inference_times) / len(self.inference_times)
    
    def annotate_frame(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            label = det['label']
            
            # Color based on confidence
            if conf > 0.7:
                color = (0, 255, 0)  # Green
            elif conf > 0.5:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 165, 255)  # Orange
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Label
            label_text = f"{label}: {conf:.2f}"
            
            # Get label size
            (label_w, label_h), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - 10),
                (x1 + label_w, y1),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                annotated,
                label_text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
        
        return annotated
    
    def annotate_frame_with_tracking(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes with track IDs.
        
        Args:
            frame: Input frame
            detections: List of detections with track_id
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Generate consistent colors for track IDs
        np.random.seed(42)
        colors = {}
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            label = det['label']
            track_id = det.get('track_id', -1)
            
            # Get consistent color for this track
            if track_id not in colors:
                colors[track_id] = tuple(np.random.randint(0, 255, 3).tolist())
            color = colors[track_id]
            
            # Draw thick box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Draw track ID and label
            if track_id >= 0:
                text = f"ID:{track_id} {label} {conf:.2f}"
            else:
                text = f"{label} {conf:.2f}"
            
            # Background for text
            (text_w, text_h), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            cv2.rectangle(
                annotated,
                (x1, y1 - text_h - 10),
                (x1 + text_w, y1),
                color,
                -1
            )
            
            cv2.putText(
                annotated,
                text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return annotated
    
    def process_prompt(self, prompt: str) -> str:
        """
        Process and validate text prompt.
        
        Args:
            prompt: Raw user input
            
        Returns:
            Processed prompt
        """
        # Clean up
        prompt = ' '.join(prompt.split())
        prompt = prompt.lower()
        
        # Handle multiple objects
        if ' and ' in prompt:
            prompt = prompt.replace(' and ', ' . ')
        if ',' in prompt:
            prompt = prompt.replace(',', ' .')
        
        return prompt