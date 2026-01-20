"""Optimized Streamlit app with better performance."""

import streamlit as st
import cv2
import numpy as np
import time
from detector import PeopleDetector
from collections import deque

st.set_page_config(
    page_title="VLM People Detection",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

class OptimizedApp:
    """Optimized Streamlit application."""
    
    def __init__(self):
        """Initialize app."""
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize session state variables."""
        if 'running' not in st.session_state:
            st.session_state.running = False
        if 'detector' not in st.session_state:
            st.session_state.detector = None
        if 'command' not in st.session_state:
            st.session_state.command = "detect people"
        if 'fps_history' not in st.session_state:
            st.session_state.fps_history = deque(maxlen=100)
        if 'detection_count_history' not in st.session_state:
            st.session_state.detection_count_history = deque(maxlen=100)
    
    def render_sidebar(self):
        """Render sidebar with controls."""
        with st.sidebar:
            st.markdown("### ⚙️ Control Panel")
            
            # Command input
            st.markdown("**Detection Command**")
            command = st.text_input(
                "Command",
                value=st.session_state.command,
                label_visibility="collapsed",
                placeholder="e.g., detect people"
            )
            st.session_state.command = command
            
            st.markdown("---")
            
            # Start/Stop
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
            
            # Settings
            st.markdown("### 🔧 Detection Settings")
            
            confidence = st.slider(
                "Confidence",
                0.0, 1.0, 0.5, 0.05,
                help="Minimum detection confidence"
            )
            
            process_every_n = st.select_slider(
                "Frame Skip",
                options=[1, 2, 3, 4, 5],
                value=2,
                help="Process every Nth frame"
            )
            
            resize_width = st.select_slider(
                "Resolution",
                options=[320, 480, 640, 800],
                value=640,
                help="Processing resolution"
            )
            
            st.markdown("---")
            
            # Performance tips
            with st.expander("💡 Performance Tips"):
                st.markdown("""
                - **Higher confidence** = fewer false positives
                - **Frame skip = 2-3** = good balance
                - **Resolution = 640** = recommended
                - **CPU mode** = 10-20 FPS expected
                """)
            
            # Status indicator
            st.markdown("---")
            st.markdown("### 📡 Status")
            if st.session_state.running:
                st.success("🟢 Detection Active")
            else:
                st.info("🔴 Detection Stopped")
            
            return confidence, process_every_n, resize_width
    
    def render_metrics(self, fps, people_count, avg_inference):
        """Render metrics in a nice layout."""
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="FPS",
                value=f"{fps:.1f}",
                delta=None
            )
        
        with col2:
            st.metric(
                label="People",
                value=people_count,
                delta=None
            )
        
        with col3:
            st.metric(
                label="Inference (ms)",
                value=f"{avg_inference:.1f}",
                delta=None
            )
        
        with col4:
            status = "🟢 Good" if fps >= 10 else "🟡 Slow"
            st.metric(
                label="Performance",
                value=status,
                delta=None
            )
    
    def initialize_detector(self, confidence, process_every_n, resize_width):
        """Initialize detector with caching."""
        if st.session_state.detector is None:
            with st.spinner("🔄 Loading detection model..."):
                st.session_state.detector = PeopleDetector(
                    confidence=confidence,
                    process_every_n=process_every_n,
                    resize_width=resize_width
                )
                st.success("✅ Model loaded successfully!")
                time.sleep(1)
        else:
            # Update settings
            st.session_state.detector.confidence = confidence
            st.session_state.detector.process_every_n = process_every_n
            st.session_state.detector.resize_width = resize_width
        
        return st.session_state.detector
    
    def run_detection(self, detector):
        """Run detection with optimized display."""
        # Layout
        video_col, info_col = st.columns([3, 1])
        
        with video_col:
            st.markdown("### 📹 Live Feed")
            video_placeholder = st.empty()
        
        with info_col:
            st.markdown("### 📊 Real-Time Stats")
            metrics_placeholder = st.empty()
            
            st.markdown("---")
            st.markdown("### 📈 Detection History")
            chart_placeholder = st.empty()
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            st.error("❌ Cannot access webcam")
            return
        
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Detect
                people = detector.detect_people(frame)
                annotated = detector.annotate_frame(frame, people)
                
                # Metrics
                fps = detector.calculate_fps()
                avg_inference = detector.get_avg_inference_time()
                
                # Update history
                st.session_state.fps_history.append(fps)
                st.session_state.detection_count_history.append(len(people))
                
                # Display frame
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", use_container_width=True)
                
                # Display metrics
                with metrics_placeholder.container():
                    self.render_metrics(fps, len(people), avg_inference)
                
                # Display chart
                if len(st.session_state.detection_count_history) > 10:
                    with chart_placeholder.container():
                        st.line_chart(
                            list(st.session_state.detection_count_history),
                            height=150
                        )
                
                time.sleep(0.01)
        
        finally:
            cap.release()
    
    def run(self):
        """Main application."""
        # Header
        st.markdown('<p class="main-header">🎥 Real-Time People Detection</p>', 
                   unsafe_allow_html=True)
        st.markdown("**Vision-Language Model System | CPU-Optimized**")
        
        # Sidebar
        confidence, process_every_n, resize_width = self.render_sidebar()
        
        # Initialize detector
        detector = self.initialize_detector(confidence, process_every_n, resize_width)
        
        # Show command
        st.info(f"🎯 **Active Command:** {st.session_state.command}")
        
        st.markdown("---")
        
        # Main content
        if st.session_state.running:
            self.run_detection(detector)
        else:
            # Welcome screen
            st.markdown("### 👋 Welcome!")
            st.markdown("""
            This system uses **YOLOv8** for real-time people detection.
            
            **Quick Start:**
            1. Click **Start** in the sidebar
            2. Allow webcam access
            3. See live detections!
            
            **Features:**
            - 🎯 People-only detection
            - ⚡ CPU-optimized performance
            - 📊 Real-time statistics
            - 🔧 Adjustable settings
            """)
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.image(
                    "https://via.placeholder.com/600x400/0f0f0f/00ff00?text=Click+Start+to+Begin",
                    use_container_width=True
                )

def main():
    app = OptimizedApp()
    app.run()

if __name__ == "__main__":
    main()