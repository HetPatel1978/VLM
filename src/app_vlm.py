"""Streamlit app with TRUE Vision-Language Model (Grounding DINO)."""

import streamlit as st
import cv2
import time
from vlm_detector import VLMDetector
from collections import deque

st.set_page_config(
    page_title="VLM Object Detection",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .example-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class VLMApp:
    """VLM-powered detection app."""
    
    def __init__(self):
        """Initialize app."""
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize session state."""
        if 'running' not in st.session_state:
            st.session_state.running = False
        if 'detector' not in st.session_state:
            st.session_state.detector = None
        if 'prompt' not in st.session_state:
            st.session_state.prompt = "person"
        if 'detection_history' not in st.session_state:
            st.session_state.detection_history = deque(maxlen=100)
    
    def render_sidebar(self):
        """Render sidebar."""
        with st.sidebar:
            st.markdown("### 🧠 VLM Control Panel")
            
            # Prompt input
            st.markdown("**Detection Prompt**")
            prompt = st.text_area(
                "Describe what to detect",
                value=st.session_state.prompt,
                height=100,
                label_visibility="collapsed",
                placeholder="e.g., person in red shirt"
            )
            st.session_state.prompt = prompt
            
            # Example prompts
            st.markdown("**💡 Example Prompts:**")
            examples = [
                "person",
                "person in red shirt",
                "person wearing hat",
                "dog . cat",
                "car with open door",
                "person holding phone",
                "bicycle . motorcycle"
            ]
            
            for example in examples:
                if st.button(f"📝 {example}", key=example, use_container_width=True):
                    st.session_state.prompt = example
                    st.rerun()
            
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
            
            # Settings
            st.markdown("### ⚙️ Detection Settings")
            
            box_threshold = st.slider(
                "Box Confidence",
                0.0, 1.0, 0.35, 0.05,
                help="Higher = fewer but more confident detections"
            )
            
            text_threshold = st.slider(
                "Text Matching",
                0.0, 1.0, 0.25, 0.05,
                help="How closely text must match visual features"
            )
            
            st.markdown("---")
            
            # Info
            with st.expander("ℹ️ How It Works"):
                st.markdown("""
                **Grounding DINO** is a Vision-Language Model that:
                
                - 🔍 Understands natural language
                - 👁️ Grounds text to visual regions
                - 🎯 Detects ANY object you describe
                - 🚀 Zero-shot (no training needed)
                
                **Tips:**
                - Be specific: "person in red shirt"
                - Multiple objects: "dog . cat"
                - Attributes work: "open door", "closed window"
                """)
            
            # Status
            st.markdown("---")
            if st.session_state.running:
                st.success("🟢 Detection Active")
            else:
                st.info("🔴 Stopped")
            
            return box_threshold, text_threshold
    
    def initialize_detector(self, box_threshold, text_threshold):
        """Initialize VLM detector."""
        if st.session_state.detector is None:
            with st.spinner("🔄 Loading Grounding DINO (this takes ~10 seconds)..."):
                try:
                    st.session_state.detector = VLMDetector(
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        device='cpu'  # Change to 'cuda' when GPU works
                    )
                    st.success("✅ VLM loaded!")
                    time.sleep(1)
                except Exception as e:
                    st.error(f"❌ Failed to load VLM: {e}")
                    st.stop()
        else:
            # Update thresholds
            st.session_state.detector.box_threshold = box_threshold
            st.session_state.detector.text_threshold = text_threshold
        
        return st.session_state.detector
    
    def run_detection(self, detector):
        """Run real-time detection."""
        # Layout
        video_col, stats_col = st.columns([3, 1])
        
        with video_col:
            st.markdown("### 📹 Live VLM Detection")
            video_placeholder = st.empty()
        
        with stats_col:
            st.markdown("### 📊 Stats")
            stats_placeholder = st.empty()
            
            st.markdown("---")
            st.markdown("### 🎯 Detections")
            detections_placeholder = st.empty()
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            st.error("❌ Cannot access webcam")
            return
        
        # Process prompt
        processed_prompt = detector.process_prompt(st.session_state.prompt)
        
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect
                detections = detector.detect(frame, processed_prompt)
                
                # Annotate
                annotated = detector.annotate_frame(frame, detections)
                
                # Metrics
                fps = detector.calculate_fps()
                avg_inference = detector.get_avg_inference_time()
                
                # Update history
                st.session_state.detection_history.append(len(detections))
                
                # Display
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", width="stretch")
                
                # Stats
                with stats_placeholder.container():
                    st.metric("FPS", f"{fps:.1f}")
                    st.metric("Detected", len(detections))
                    st.metric("Inference", f"{avg_inference:.0f}ms")
                
                # Show detected objects
                if detections:
                    with detections_placeholder.container():
                        for i, det in enumerate(detections[:5]):  # Show top 5
                            st.write(f"**{i+1}.** {det['label']} ({det['confidence']:.2f})")
                else:
                    detections_placeholder.info("No detections")
                
                time.sleep(0.01)
        
        finally:
            cap.release()
    
    def run(self):
        """Main app."""
        # Header
        st.markdown('<p class="main-header">🧠 Vision-Language Model Detection</p>', 
                   unsafe_allow_html=True)
        st.markdown("**Open-Vocabulary Object Detection with Grounding DINO**")
        
        # Sidebar
        box_threshold, text_threshold = self.render_sidebar()
        
        # Initialize
        detector = self.initialize_detector(box_threshold, text_threshold)
        
        # Show current prompt
        st.info(f"🎯 **Current Prompt:** {st.session_state.prompt}")
        
        st.markdown("---")
        
        # Main content
        if st.session_state.running:
            self.run_detection(detector)
        else:
            # Welcome screen
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### 🎯 What Can You Detect?")
                st.markdown("""
                With Grounding DINO, you can detect **anything you can describe**:
                
                **Simple Objects:**
                - `person`
                - `dog`, `cat`, `bird`
                - `car`, `bicycle`, `truck`
                
                **With Attributes:**
                - `person in red shirt`
                - `person wearing glasses`
                - `car with open door`
                
                **Actions & Relationships:**
                - `person holding phone`
                - `dog playing with ball`
                - `person sitting on bench`
                
                **Multiple Objects:**
                - `person . dog . cat`
                - `car . truck . bus`
                """)
            
            with col2:
                st.markdown("### 🚀 How to Use")
                st.markdown("""
                1. **Enter a description** in the sidebar
                2. Click **Start** to begin detection
                3. **Adjust thresholds** for better results
                4. Try **different prompts** in real-time!
                
                **Tips for Best Results:**
                - Be specific but concise
                - Use lowercase
                - Separate multiple objects with ` . `
                - Adjust "Text Matching" if too many/few results
                """)
                
                st.image(
                    "https://via.placeholder.com/400x300/667eea/ffffff?text=VLM+Ready",
                    use_container_width=True
                )

def main():
    app = VLMApp()
    app.run()

if __name__ == "__main__":
    main()