"""Streamlit app with ByteTrack tracking."""

import streamlit as st
import cv2
import numpy as np  # ← ADD THIS LINE
import time
from vlm_detector import VLMDetector
from byte_tracker import ByteTracker
from collections import deque, defaultdict

st.set_page_config(
    page_title="VLM with ByteTrack",
    page_icon="🧠",
    layout="wide"
)

class VLMAppWithTracking:
    """VLM app with ByteTrack integration."""
    
    def __init__(self):
        """Initialize app."""
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize session state."""
        if 'running' not in st.session_state:
            st.session_state.running = False
        if 'detector' not in st.session_state:
            st.session_state.detector = None
        if 'tracker' not in st.session_state:
            st.session_state.tracker = None
        if 'prompt' not in st.session_state:
            st.session_state.prompt = "person"
        if 'tracking_enabled' not in st.session_state:
            st.session_state.tracking_enabled = False
        if 'track_history' not in st.session_state:
            st.session_state.track_history = defaultdict(lambda: deque(maxlen=30))
    
    def render_sidebar(self):
        """Render sidebar."""
        with st.sidebar:
            st.markdown("### 🧠 VLM Control Panel")
            
            # Prompt
            st.markdown("**Detection Prompt**")
            prompt = st.text_area(
                "Describe what to detect",
                value=st.session_state.prompt,
                height=80,
                label_visibility="collapsed"
            )
            st.session_state.prompt = prompt
            
            st.markdown("---")
            
            # Tracking toggle
            tracking_enabled = st.checkbox(
                "🎯 Enable ByteTrack Tracking",
                value=st.session_state.tracking_enabled,
                help="Track objects across frames with consistent IDs"
            )
            st.session_state.tracking_enabled = tracking_enabled
            
            # Tracking settings
            if tracking_enabled:
                with st.expander("⚙️ Tracking Settings"):
                    track_thresh = st.slider(
                        "Track Threshold",
                        0.0, 1.0, 0.5, 0.05,
                        help="Min confidence to start tracking"
                    )
                    
                    match_thresh = st.slider(
                        "Match Threshold",
                        0.0, 1.0, 0.8, 0.05,
                        help="IoU threshold for matching"
                    )
                    
                    show_trails = st.checkbox(
                        "Show Motion Trails",
                        value=True
                    )
            else:
                track_thresh = 0.5
                match_thresh = 0.8
                show_trails = False
            
            st.markdown("---")
            
            # Controls
            col1, col2 = st.columns(2)
            with col1:
                if st.button("▶️ Start", disabled=st.session_state.running):
                    st.session_state.running = True
                    st.rerun()
            with col2:
                if st.button("⏸️ Stop", disabled=not st.session_state.running):
                    st.session_state.running = False
                    st.rerun()
            
            st.markdown("---")
            
            # Detection settings
            st.markdown("### 🔧 Detection Settings")
            
            box_threshold = st.slider(
                "Box Confidence",
                0.0, 1.0, 0.35, 0.05
            )
            
            text_threshold = st.slider(
                "Text Matching",
                0.0, 1.0, 0.25, 0.05
            )
            
            st.markdown("---")
            
            # Example prompts
            st.markdown("**💡 Examples:**")
            examples = [
                "person",
                "person in red shirt",
                "person wearing hat",
                "dog . cat",
                "car",
                "person holding phone"
            ]
            
            for ex in examples:
                if st.button(f"📝 {ex}", key=ex, use_container_width=True):
                    st.session_state.prompt = ex
                    st.rerun()
            
            # Status
            st.markdown("---")
            if st.session_state.running:
                st.success("🟢 Detection Active")
                if tracking_enabled:
                    st.info("🎯 Tracking Enabled")
            else:
                st.info("🔴 Stopped")
            
            return (box_threshold, text_threshold, track_thresh, 
                   match_thresh, show_trails)
    
    def initialize_detector(self, box_threshold, text_threshold):
        """Initialize detector."""
        if st.session_state.detector is None:
            with st.spinner("🔄 Loading Grounding DINO..."):
                st.session_state.detector = VLMDetector(
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    device='cpu'
                )
                st.success("✅ VLM loaded!")
                time.sleep(0.5)
        else:
            st.session_state.detector.box_threshold = box_threshold
            st.session_state.detector.text_threshold = text_threshold
        
        return st.session_state.detector
    
    def initialize_tracker(self, track_thresh, match_thresh):
        """Initialize ByteTracker."""
        if st.session_state.tracking_enabled:
            if st.session_state.tracker is None:
                st.session_state.tracker = ByteTracker(
                    track_thresh=track_thresh,
                    match_thresh=match_thresh
                )
        else:
            st.session_state.tracker = None
        
        return st.session_state.tracker
    
    def run_detection(self, detector, tracker, show_trails):
        """Run detection with tracking."""
        # Layout
        video_col, stats_col = st.columns([3, 1])
        
        with video_col:
            st.markdown("### 📹 Live VLM Detection")
            video_placeholder = st.empty()
        
        with stats_col:
            st.markdown("### 📊 Stats")
            stats_placeholder = st.empty()
            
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
        
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Cannot read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Detect
                detections = detector.detect(frame, processed_prompt)
                
                # Track
                if tracker:
                    detections = tracker.update(detections)
                    
                    # Update track history for trails
                    if show_trails:
                        for det in detections:
                            if 'track_id' in det:
                                track_id = det['track_id']
                                x1, y1, x2, y2 = det['bbox']
                                center = (int((x1+x2)/2), int((y1+y2)/2))
                                st.session_state.track_history[track_id].append(center)
                    
                    # Annotate with tracking
                    annotated = self.annotate_with_tracking(
                        frame, detections, show_trails
                    )
                else:
                    annotated = detector.annotate_frame(frame, detections)
                
                # Metrics
                fps = detector.calculate_fps()
                avg_inference = detector.get_avg_inference_time()
                
                # Display
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", width="stretch")
                
                # Stats
                with stats_placeholder.container():
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("FPS", f"{fps:.1f}")
                        st.metric("Detected", len(detections))
                    with col2:
                        st.metric("Inference", f"{avg_inference:.0f}ms")
                        if tracker:
                            st.metric("Tracked", tracker.get_track_count())
                
                # Show tracks
                if tracker and detections:
                    with tracks_placeholder.container():
                        for det in detections[:5]:
                            if 'track_id' in det:
                                st.write(f"**ID {det['track_id']}:** {det['label']} ({det['confidence']:.2f})")
                
                time.sleep(0.01)
        
        finally:
            cap.release()
    
    def annotate_with_tracking(self, frame, detections, show_trails):
        """Annotate frame with tracking info."""
        annotated = frame.copy()
        
        # Generate colors
        np.random.seed(42)
        colors = {}
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            label = det['label']
            track_id = det.get('track_id', -1)
            
            # Color
            if track_id not in colors:
                colors[track_id] = tuple(np.random.randint(50, 255, 3).tolist())
            color = colors[track_id]
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Label
            if track_id >= 0:
                text = f"ID:{track_id} {label} {conf:.2f}"
            else:
                text = f"{label} {conf:.2f}"
            
            (text_w, text_h), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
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
                0.7,
                (255, 255, 255),
                2
            )
            
            # Draw trail
            if show_trails and track_id in st.session_state.track_history:
                points = list(st.session_state.track_history[track_id])
                for i in range(1, len(points)):
                    thickness = int(2 * (i / len(points)) + 1)
                    cv2.line(annotated, points[i-1], points[i], color, thickness)
        
        return annotated
    
    def run(self):
        """Main app."""
        st.markdown("# 🧠 VLM Detection + ByteTrack")
        st.markdown("**Open-Vocabulary Detection with Object Tracking**")
        
        # Sidebar
        (box_threshold, text_threshold, track_thresh, 
         match_thresh, show_trails) = self.render_sidebar()
        
        # Initialize
        detector = self.initialize_detector(box_threshold, text_threshold)
        tracker = self.initialize_tracker(track_thresh, match_thresh)
        
        st.info(f"🎯 **Current Prompt:** {st.session_state.prompt}")
        st.markdown("---")
        
        # Run
        if st.session_state.running:
            self.run_detection(detector, tracker, show_trails)
        else:
            st.markdown("### 👋 Welcome to VLM + ByteTrack!")
            st.markdown("""
            **Features:**
            - 🧠 **Open-vocabulary detection** - describe anything!
            - 🎯 **ByteTrack tracking** - consistent IDs across frames
            - 🏃 **Motion trails** - visualize object paths
            - ⚡ **Real-time performance** - optimized for speed
            
            **Click Start to begin!**
            """)


def main():
    app = VLMAppWithTracking()
    app.run()


if __name__ == "__main__":
    main()