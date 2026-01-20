"""CPU-optimized people detection module."""

from ultralytics import YOLO
import cv2
import time
import numpy as np

class PeopleDetector:
    """Real-time people detection optimized for CPU."""
    
    PERSON_CLASS_ID = 0  # COCO dataset
    
    def __init__(self, 
                 model_name='yolov8n.pt',
                 confidence=0.5,
                 process_every_n=2,
                 resize_width=640):
        """
        Initialize detector.
        
        Args:
            model_name: YOLO model (yolov8n.pt is fastest)
            confidence: Detection confidence threshold
            process_every_n: Process every N frames (2 = every other frame)
            resize_width: Resize frame width for faster processing
        """
        print(f"🔧 Initializing CPU-optimized detector...")
        
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.process_every_n = process_every_n
        self.resize_width = resize_width
        
        # Frame caching
        self.frame_counter = 0
        self.last_detections = []
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        self.inference_times = []
        
        print(f"✅ Detector ready (CPU mode)")
    
    def calculate_fps(self):
        """Calculate current FPS."""
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        
        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()
        
        return self.fps
    
    def preprocess_frame(self, frame):
        """Resize frame for faster processing."""
        h, w = frame.shape[:2]
        
        # Calculate scale to maintain aspect ratio
        scale = self.resize_width / w
        new_h = int(h * scale)
        
        resized = cv2.resize(frame, (self.resize_width, new_h))
        
        return resized, scale
    
    def detect_people(self, frame):
        """
        Detect people in frame with frame skipping.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            List of detections [{'bbox': [x1,y1,x2,y2], 'confidence': float}]
        """
        self.frame_counter += 1
        
        # Process every Nth frame
        if self.frame_counter % self.process_every_n == 0:
            # Preprocess
            resized, scale = self.preprocess_frame(frame)
            
            # Run inference
            start = time.time()
            results = self.model(resized, conf=self.confidence, verbose=False)
            inference_time = (time.time() - start) * 1000
            
            self.inference_times.append(inference_time)
            if len(self.inference_times) > 30:
                self.inference_times.pop(0)
            
            # Extract people detections
            people = []
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                
                if class_id == self.PERSON_CLASS_ID:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Scale back to original frame size
                    x1, y1, x2, y2 = x1/scale, y1/scale, x2/scale, y2/scale
                    
                    confidence = float(box.conf[0])
                    
                    people.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence
                    })
            
            self.last_detections = people
        
        return self.last_detections
    
    def get_avg_inference_time(self):
        """Get average inference time in ms."""
        if not self.inference_times:
            return 0
        return sum(self.inference_times) / len(self.inference_times)
    
    def annotate_frame(self, frame, detections):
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
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label with background
            label = f"Person: {conf:.2f}"
            label_size, _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Background rectangle
            cv2.rectangle(
                annotated,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1
            )
            
            # Text
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
        
        return annotated