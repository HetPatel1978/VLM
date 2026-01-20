"""Download Grounding DINO model weights."""

import os
import wget
from pathlib import Path

def download_weights():
    """Download Grounding DINO weights."""
    
    # Create weights directory
    weights_dir = Path("weights")
    weights_dir.mkdir(exist_ok=True)
    
    weight_path = weights_dir / "groundingdino_swint_ogc.pth"
    
    if weight_path.exists():
        print(f"✅ Weights already exist at {weight_path}")
        return
    
    print("📥 Downloading Grounding DINO weights (～1.5GB)...")
    print("This may take a few minutes...")
    
    url = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
    
    try:
        wget.download(url, str(weight_path))
        print(f"\n✅ Downloaded to {weight_path}")
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nManual download:")
        print(f"1. Go to: {url}")
        print(f"2. Download file")
        print(f"3. Place in: {weight_path}")

if __name__ == "__main__":
    download_weights()