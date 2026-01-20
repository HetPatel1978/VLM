# from ultralytics import YOLO
# import cv2
# import time
# import torch

# class GPUPeopleDetector:
#     """GPU-optimized real-time people detection."""
    
#     PERSON_CLASS_ID = 0
    
#     def __init__(self, model_name='yolov8n.pt', confidence=0.5):
#         """Initialize with GPU optimization."""
        
#         # Check GPU
#         if not torch.cuda.is_available():
#             print("⚠️ WARNING: GPU not available, using CPU")
#             self.device = 'cpu'
#         else:
#             self.device = 'cuda'
#             print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        
#         # Load model on GPU
#         print("Loading model on GPU...")
#         self.model = YOLO(model_name)
#         self.model.to(self.device)
        
#         self.confidence = confidence
        
#         # Warmup GPU (important for first-frame performance)
#         print("Warming up GPU...")
#         self._warmup()
        
#         # FPS tracking
#         self.fps = 0
#         self.frame_count = 0
#         self.start_time = time.time()
        
#         # Performance metrics
#         self.inference_times = []
    
#     def _warmup(self):
#         """Warmup GPU with dummy inference."""
#         import numpy as np
#         dummy = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
#         # Run a few dummy inferences
#         for _ in range(5):
#             _ = self.model(dummy, verbose=False)
        
#         print("✅ GPU warmed up")
    
#     def calculate_fps(self):
#         self.frame_count += 1
#         elapsed = time.time() - self.start_time
        
#         if elapsed > 1.0:
#             self.fps = self.frame_count / elapsed
#             self.frame_count = 0
#             self.start_time = time.time()
        
#         return self.fps
    
#     def detect_people(self, frame):
#         """Detect people with timing."""
#         # Time inference
#         start = time.time()
        
#         results = self.model(frame, conf=self.confidence, verbose=False)
        
#         inference_time = (time.time() - start) * 1000  # ms
#         self.inference_times.append(inference_time)
#         if len(self.inference_times) > 30:
#             self.inference_times.pop(0)
        
#         # Extract people
#         people = []
#         for box in results[0].boxes:
#             class_id = int(box.cls[0])
            
#             if class_id == self.PERSON_CLASS_ID:
#                 x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
#                 confidence = float(box.conf[0])
                
#                 people.append({
#                     'bbox': [int(x1), int(y1), int(x2), int(y2)],
#                     'confidence': confidence
#                 })
        
#         return people, inference_time
    
#     def get_avg_inference_time(self):
#         """Get average inference time."""
#         if not self.inference_times:
#             return 0
#         return sum(self.inference_times) / len(self.inference_times)
    
#     def draw_detections(self, frame, detections):
#         """Draw bounding boxes."""
#         annotated = frame.copy()
        
#         for det in detections:
#             x1, y1, x2, y2 = det['bbox']
#             conf = det['confidence']
            
#             # Draw box
#             cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
#             # Draw label
#             label = f"Person: {conf:.2f}"
#             cv2.putText(
#                 annotated, 
#                 label, 
#                 (x1, y1 - 10),
#                 cv2.FONT_HERSHEY_SIMPLEX, 
#                 0.5, 
#                 (0, 255, 0), 
#                 2
#             )
        
#         return annotated
    
#     def run(self):
#         """Run GPU-optimized detection."""
#         cap = cv2.VideoCapture(0)
#         cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
#         # Set higher resolution for RTX 5060
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
#         if not cap.isOpened():
#             print("❌ Could not open webcam")
#             return
        
#         print("✅ Webcam opened at 1280x720")
#         print("🚀 GPU-accelerated detection running")
#         print("Press 'Q' to quit")
        
#         try:
#             while True:
#                 ret, frame = cap.read()
#                 if not ret:
#                     break
                
#                 # Detect people
#                 people, inference_time = self.detect_people(frame)
                
#                 # Draw
#                 annotated_frame = self.draw_detections(frame, people)
                
#                 # FPS
#                 fps = self.calculate_fps()
#                 avg_inference = self.get_avg_inference_time()
                
#                 # Performance overlay
#                 info = [
#                     f"FPS: {fps:.1f}",
#                     f"People: {len(people)}",
#                     f"Inference: {avg_inference:.1f}ms",
#                     f"Device: {self.device.upper()}"
#                 ]
                
#                 for i, text in enumerate(info):
#                     cv2.putText(
#                         annotated_frame,
#                         text,
#                         (10, 30 + i * 35),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         0.8,
#                         (0, 255, 0),
#                         2
#                     )
                
#                 cv2.imshow('GPU People Detection', annotated_frame)
                
#                 if cv2.waitKey(1) & 0xFF == ord('q'):
#                     break
        
#         finally:
#             cap.release()
#             cv2.destroyAllWindows()
            
#             # Print final stats
#             print(f"\n📊 Final Statistics:")
#             print(f"   Average FPS: {fps:.1f}")
#             print(f"   Average Inference: {avg_inference:.1f}ms")
#             print(f"   Device Used: {self.device}")

# def main():
#     detector = GPUPeopleDetector(confidence=0.5)
#     detector.run()

# if __name__ == "__main__":
#     main()










import torch
from ultralytics import YOLO
import cv2

def verify_complete_setup():
    """Complete GPU verification."""
    
    print("=" * 60)
    print("COMPLETE GPU SETUP VERIFICATION")
    print("=" * 60)
    
    # 1. Check PyTorch CUDA
    print("\n1️⃣ PyTorch CUDA Check:")
    print(f"   PyTorch Version: {torch.__version__}")
    print(f"   CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   ✅ CUDA Version: {torch.version.cuda}")
        print(f"   ✅ GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"   ✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   ✅ Current Device: cuda:{torch.cuda.current_device()}")
    else:
        print("   ❌ CUDA NOT AVAILABLE")
        print("   Troubleshooting needed...")
        return False
    
    # 2. Test GPU Tensor Operations
    print("\n2️⃣ GPU Tensor Test:")
    try:
        x = torch.rand(1000, 1000).cuda()
        y = torch.rand(1000, 1000).cuda()
        z = x @ y
        print(f"   ✅ GPU tensor operations working")
        print(f"   ✅ Result shape: {z.shape}")
        del x, y, z
    except Exception as e:
        print(f"   ❌ GPU tensor test failed: {e}")
        return False
    
    # 3. Test YOLO on GPU
    print("\n3️⃣ YOLO GPU Test:")
    try:
        model = YOLO('yolov8n.pt')
        
        # Force model to GPU
        model.to('cuda')
        
        print(f"   Model device: {model.device}")
        
        # Create dummy image
        import numpy as np
        dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Time inference
        import time
        
        # Warmup
        for _ in range(3):
            _ = model(dummy_img, verbose=False)
        
        # Actual timing
        times = []
        for _ in range(10):
            start = time.time()
            results = model(dummy_img, verbose=False)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
        
        avg_time = sum(times) / len(times)
        
        print(f"   ✅ YOLO running on GPU")
        print(f"   ✅ Average inference: {avg_time:.2f} ms")
        
        if avg_time < 15:
            print(f"   ✅ EXCELLENT performance (GPU working perfectly)")
        elif avg_time < 30:
            print(f"   ⚠️  GOOD but could be faster")
        else:
            print(f"   ❌ SLOW - GPU may not be fully utilized")
            return False
            
    except Exception as e:
        print(f"   ❌ YOLO GPU test failed: {e}")
        return False
    
    # 4. Webcam Test
    print("\n4️⃣ Webcam Test:")
    try:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            print(f"   ✅ Webcam working")
            print(f"   ✅ Frame shape: {frame.shape}")
        else:
            print(f"   ⚠️  Webcam test failed (but GPU is OK)")
    except Exception as e:
        print(f"   ⚠️  Webcam error: {e}")
    
    print("\n" + "=" * 60)
    print("✅ ALL CHECKS PASSED - READY FOR REAL-TIME DETECTION!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = verify_complete_setup()
    
    if not success:
        print("\n⚠️  Setup incomplete. Please review errors above.")
    else:
        print("\n🚀 You can now run: python realtime_people_gpu.py")