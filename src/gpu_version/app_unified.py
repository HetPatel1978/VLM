"""Unified Streamlit app with auto GPU/CPU detection."""

import streamlit as st
import cv2
import time
import torch
import numpy as np
from collections import deque, defaultdict

# Import based on availability
from config import DetectionConfig
from byte_tracker import ByteTracker

# Auto-detect and import appropriate detector
config = DetectionConfig.auto_detect()

if config.is_gpu:
    from vlm_detector_gpu import VLMDetectorGPU as VLMDetector
    print("✅ Using GPU-optimized detector")
else:
    from vlm_detector import VLMDetector
    print("⚠️ Using CPU detector")

st.set_page_config(
    page_title="VLM + ByteTrack (GPU/CPU)",
    page_icon="🚀",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .gpu-badge {
        background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
    .cpu-badge {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


class UnifiedVLMApp:
    """Unified app with GPU/CPU auto-detection."""
    
    def __init__(self):
        """Initialize app."""
        self.config = config
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize session state."""
        defaults = {
            'running': False,
            'detector': None,
            'tracker': None,
            'prompt': "person",
            'tracking_enabled': True,
            'track_history': defaultdict(lambda: deque(maxlen=30)),
            'fps_history': deque(maxlen=100),
            'inference_history': deque(maxlen=100)
        }
        
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
    
    def render_header(self):
        """Render header with device info."""
        st.markdown('<p class="main-header">🚀 VLM Detection + ByteTrack</p>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown("**Open-Vocabulary Detection with Object Tracking**")
        
        with col2:
            if self.config.is_gpu:
                gpu_name = torch.cuda.get_device_name(0)
                st.markdown(f'<span class="gpu-badge">🎮 GPU: {gpu_name}</span>', 
                           unsafe_allow_html=True)
            else:
                st.markdown('<span class="cpu-badge">💻 CPU Mode</span>', 
                           unsafe_allow_html=True)
        
        with col3:
            if self.config.is_gpu and self.config.use_half_precision:
                st.markdown('<span class="gpu-badge">⚡ FP16</span>', 
                           unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render sidebar controls."""
        with st.sidebar:
            st.markdown("### 🎯 Control Panel")
            
            # Device info
            with st.expander("💻 Hardware Info", expanded=False):
                if self.config.is_gpu:
                    st.success(f"**GPU:** {torch.cuda.get_device_name(0)}")
                    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
                    st.info(f"**Memory:** {mem:.1f} GB")
                    st.info(f"**CUDA:** {torch.version.cuda}")
                    st.info(f"**FP16:** {'Enabled' if self.config.use_half_precision else 'Disabled'}")
                else:
                    st.warning("**Device:** CPU")
                    st.info("**Tip:** GPU will be 10-20x faster!")
            
            st.markdown("---")
            
            # Prompt
            st.markdown("**🔍 Detection Prompt**")
            prompt = st.text_area(
                "Describe what to detect",
                value=st.session_state.prompt,
                height=100,
                label_visibility="collapsed",
                placeholder="e.g., person in red shirt"
            )
            st.session_state.prompt = prompt
            
            # Quick examples
            st.markdown("**💡 Quick Examples:**")
            examples = [
                ("👤 Person", "person"),
                ("👕 Red Shirt", "person in red shirt"),
                ("🎩 With Hat", "person wearing hat"),
                ("🐕 Dog + Cat", "dog . cat"),
                ("🚗 Car", "car"),
                ("📱 Holding Phone", "person holding phone")
            ]
            
            cols = st.columns(2)
            for i, (emoji_label, ex) in enumerate(examples):
                with cols[i % 2]:
                    if st.button(emoji_label, key=ex, use_container_width=True):
                        st.session_state.prompt = ex
                        st.rerun()
            
            st.markdown("---")
            
            # Tracking
            tracking_enabled = st.checkbox(
                "🎯 Enable ByteTrack",
                value=st.session_state.tracking_enabled
            )
            st.session_state.tracking_enabled = tracking_enabled
            
            if tracking_enabled:
                with st.expander("⚙️ Tracking Settings"):
                    track_thresh = st.slider("Track Threshold", 0.0, 1.0, 0.5, 0.05)
                    match_thresh = st.slider("Match Threshold", 0.0, 1.0, 0.8, 0.05)
                    show_trails = st.checkbox("Show Trails", value=True)
            else:
                track_thresh = 0.5
                match_thresh = 0.8
                show_trails = False
            
            st.markdown("---")
            
            # Detection settings
            st.markdown("### 🔧 Detection Settings")
            
            box_threshold = st.slider("Box Confidence", 0.0, 1.0, 0.35, 0.05)
            text_threshold = st.slider("Text Matching", 0.0, 1.0, 0.25, 0.05)
            
            # Performance settings
            with st.expander("⚡ Performance"):
                if self.config.is_gpu:
                    process_every = st.slider(
                        "Process Every N Frames",
                        1, 3, 1,
                        help="1 = every frame (recommended for GPU)"
                    )
                else:
                    process_every = st.slider(
                        "Process Every N Frames",
                        1, 5, 2,
                        help="Higher = faster on CPU"
                    )
            
            st.markdown("---")
            
            # Controls
            col1, col2 = st.columns(2)
            with col1:
                if st.button("▶️ Start", disabled=st.session_state.running, 
                           use_container_width=True):
                    st.session_state.running = True
                    st.rerun()
            with col2:
                if st.button("⏹️ Stop", disabled=not st.session_state.running,
                           use_container_width=True):
                    st.session_state.running = False
                    st.rerun()
            
            # Status
            st.markdown("---")
            if st.session_state.running:
                st.success("🟢 Active")
                if tracking_enabled:
                    st.info("🎯 Tracking ON")
            else:
                st.info("🔴 Stopped")
            
            return (box_threshold, text_threshold, track_thresh, 
                   match_thresh, show_trails, process_every)
    
    def initialize_detector(self, box_threshold, text_threshold):
        """Initialize detector."""
        if st.session_state.detector is None:
            with st.spinner("🔄 Loading VLM model..."):
                if self.config.is_gpu:
                    st.session_state.detector = VLMDetector(
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        device='cuda',
                        use_fp16=self.config.use_half_precision
                    )
                else:
                    st.session_state.detector = VLMDetector(
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        device='cpu'
                    )
                st.success("✅ Model loaded!")
                time.sleep(0.5)
        else:
            st.session_state.detector.box_threshold = box_threshold
            st.session_state.detector.text_threshold = text_threshold
        
        return st.session_state.detector
    
    def initialize_tracker(self, track_thresh, match_thresh):
        """Initialize tracker."""
        if st.session_state.tracking_enabled:
            if st.session_state.tracker is None:
                st.session_state.tracker = ByteTracker(
                    track_thresh=track_thresh,
                    match_thresh=match_thresh
                )
        else:
            st.session_state.tracker = None
        
        return st.session_state.tracker
    
    def run_detection(self, detector, tracker, show_trails, process_every):
        """Run detection loop."""
        # Layout
        video_col, info_col = st.columns([3, 1])
        
        with video_col:
            st.markdown("### 📹 Live Feed")
            video_placeholder = st.empty()
        
        with info_col:
            st.markdown("### 📊 Metrics")
            metrics_placeholder = st.empty()
            
            st.markdown("---")
            st.markdown("### 📈 Performance")
            chart_placeholder = st.empty()
            
            if tracker:
                st.markdown("---")
                st.markdown("### 🎯 Active Tracks")
                tracks_placeholder = st.empty()
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            st.error("❌ Cannot access webcam")
            return
        
        processed_prompt = detector.process_prompt(st.session_state.prompt)
        frame_counter = 0
        
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_counter += 1
                
                # Frame skipping
                if frame_counter % process_every == 0:
                    # Detect
                    detections = detector.detect(frame, processed_prompt)
                    
                    # Track
                    if tracker:
                        detections = tracker.update(detections)
                        
                        # Update trails
                        if show_trails:
                            for det in detections:
                                if 'track_id' in det:
                                    tid = det['track_id']
                                    x1, y1, x2, y2 = det['bbox']
                                    center = (int((x1+x2)/2), int((y1+y2)/2))
                                    st.session_state.track_history[tid].append(center)
                
                # Annotate
                if tracker and detections:
                    annotated = self.annotate_with_tracking(
                        frame, detections, show_trails
                    )
                else:
                    annotated = detector.annotate_frame(frame, detections)
                
                # Metrics
                fps = detector.calculate_fps()
                avg_inference = detector.get_avg_inference_time()
                
                st.session_state.fps_history.append(fps)
                st.session_state.inference_history.append(avg_inference)
                
                # Display
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", width="stretch")
                
                # Metrics
                with metrics_placeholder.container():
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("FPS", f"{fps:.1f}")
                        st.metric("Detections", len(detections))
                    
                    with col2:
                        st.metric("Inference", f"{avg_inference:.0f}ms")
                        if tracker:
                            st.metric("Tracked", tracker.get_track_count())
                    
                    # GPU memory if available
                    if self.config.is_gpu:
                        try:
                            mem_info = detector.get_gpu_memory_usage()
                            if mem_info:
                                st.progress(
                                    mem_info['utilization'] / 100,
                                    text=f"GPU Memory: {mem_info['allocated_gb']:.1f}GB"
                                )
                        except:
                            pass
                
                # Performance chart
                if len(st.session_state.fps_history) > 10:
                    with chart_placeholder:
                        st.line_chart(
                            list(st.session_state.fps_history)[-50:],
                            height=100
                        )
                
                # Active tracks
                if tracker and detections:
                    with tracks_placeholder.container():
                        for det in sorted(detections, 
                                        key=lambda x: x.get('track_id', -1))[:5]:
                            if 'track_id' in det:
                                st.write(
                                    f"**ID {det['track_id']}:** "
                                    f"{det['label']} ({det['confidence']:.2f})"
                                )
                
                time.sleep(0.001)
        
        finally:
            cap.release()
            if self.config.is_gpu:
                detector.cleanup()
    
    def annotate_with_tracking(self, frame, detections, show_trails):
        """Annotate with tracking."""
        annotated = frame.copy()
        
        np.random.seed(42)
        colors = {}
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            label = det['label']
            track_id = det.get('track_id', -1)
            
            if track_id not in colors:
                colors[track_id] = tuple(np.random.randint(50, 255, 3).tolist())
            color = colors[track_id]
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            text = f"ID:{track_id} {label} {conf:.2f}"
            
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            
            cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw, y1), color, -1)
            cv2.putText(annotated, text, (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            # Trail
            if show_trails and track_id in st.session_state.track_history:
                points = list(st.session_state.track_history[track_id])
                for i in range(1, len(points)):
                    thickness = int(2 * (i / len(points)) + 1)
                    cv2.line(annotated, points[i-1], points[i], color, thickness)
        
        return annotated
    
    def run(self):
        """Main app."""
        self.render_header()
        
        st.markdown("---")
        
        # Sidebar
        (box_threshold, text_threshold, track_thresh, 
         match_thresh, show_trails, process_every) = self.render_sidebar()
        
        # Initialize
        detector = self.initialize_detector(box_threshold, text_threshold)
        tracker = self.initialize_tracker(track_thresh, match_thresh)
        
        # Show prompt
        st.info(f"🎯 **Current Prompt:** {st.session_state.prompt}")
        
        st.markdown("---")
        
        # Run
        if st.session_state.running:
            self.run_detection(detector, tracker, show_trails, process_every)
        else:
            # Welcome screen
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🚀 Features")
                st.markdown("""
                - 🧠 **Open-vocabulary detection** (describe anything!)
                - 🎯 **ByteTrack tracking** (consistent IDs)
                - 🏃 **Motion trails** (visualize paths)
                - ⚡ **GPU acceleration** (10-20x faster)
                - 📊 **Real-time analytics**
                """)
            
            with col2:
                st.markdown("### 💡 Performance Tips")
                
                if self.config.is_gpu:
                    st.success("""
                    **GPU Mode Active!**
                    - Expected: 10-20 FPS
                    - FP16 enabled for speed
                    - Process every frame
                    """)
                else:
                    st.warning("""
                    **CPU Mode**
                    - Expected: 1-3 FPS
                    - Increase frame skip for speed
                    - Consider enabling GPU
                    """)


def main():
    app = UnifiedVLMApp()
    app.run()


if __name__ == "__main__":
    main()