"""Configuration for GPU/CPU detection."""

import torch
from dataclasses import dataclass
from typing import Literal

@dataclass
class DetectionConfig:
    """Detection configuration."""
    
    # Device
    device: Literal['cpu', 'cuda'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Model settings
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    
    # Tracking settings
    enable_tracking: bool = True
    track_thresh: float = 0.5
    match_thresh: float = 0.8
    max_time_lost: int = 30
    
    # Performance settings
    process_every_n_frames: int = 1  # 1 for GPU, 2-3 for CPU
    use_half_precision: bool = True  # FP16 for GPU
    max_batch_size: int = 1
    
    # Visualization
    show_trails: bool = True
    trail_length: int = 30
    
    @property
    def is_gpu(self):
        """Check if using GPU."""
        return self.device == 'cuda'
    
    @classmethod
    def auto_detect(cls):
        """Auto-detect best settings for hardware."""
        if torch.cuda.is_available():
            print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
            return cls(
                device='cuda',
                process_every_n_frames=1,
                use_half_precision=True
            )
        else:
            print("⚠️ No GPU detected, using CPU")
            return cls(
                device='cpu',
                process_every_n_frames=2,
                use_half_precision=False
            )