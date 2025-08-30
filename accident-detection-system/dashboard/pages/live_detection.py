"""
Live Detection Page for Accident Detection Dashboard
"""

import streamlit as st
import cv2
import numpy as np
import time
from datetime import datetime
from typing import Dict, List, Optional
import threading
from pathlib import Path
from loguru import logger

from models.yolo_detector import YOLODetector
from models.lstm_detector import AccidentDetector
from models.motion_tracker import MotionTracker
from utils.alert_system import AlertSystem
from utils.video_processor import VideoProcessor
from utils.database import DatabaseManager

class LiveDetectionPage:
    """Live detection page for real-time accident detection"""
    
    def __init__(self, settings, database: DatabaseManager):
        self.settings = settings
        self.database = database
        
        # Initialize components
        self.yolo_detector = None
        self.accident_detector = None
        self.motion_tracker = None
        self.alert_system = None
        self.video_processor = None
        
        # Detection state
        self.is_detecting = False
        self.detection_thread = None
        self.current_frame = None
        self.detection_results = {}
        self.video_source = "0"  # Default to webcam
        
        # Performance tracking
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0
        
        # Initialize session state
        if 'detection_state' not in st.session_state:
            st.session_state.detection_state = {
                'is_detecting': False,
                'current_frame': None,
                'detection_results': {},
                'fps': 0
            }
    
    def render(self):
        """Render the live detection page"""
        st.header("🚨 Live Accident Detection")
        
        # Initialize components if not already done
        self._initialize_components()
        
        # Sidebar controls
        self._render_sidebar()
        
        # Main content
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self._render_video_feed()
        
        with col2:
            self._render_detection_info()
        
        # Detection controls
        self._render_controls()
        
        # Performance metrics
        self._render_performance_metrics()
        
        # Debug info (show when requested)
        if st.session_state.get('show_debug', False):
            self._render_debug_info()
    
    def _initialize_components(self):
        """Initialize detection components"""
        if self.yolo_detector is None:
            try:
                # Initialize YOLO detector
                yolo_config = self.settings.get_detection_config()
                self.yolo_detector = YOLODetector(
                    model_path=self.settings.get_model_path("yolo"),
                    confidence=yolo_config['confidence'],
                    device="auto" if yolo_config['use_gpu'] else "cpu"
                )
                
                # Initialize LSTM accident detector
                self.accident_detector = AccidentDetector(
                    model_path=self.settings.get_model_path("lstm"),
                    confidence_threshold=self.settings.accident_threshold,
                    device="auto" if yolo_config['use_gpu'] else "cpu"
                )
                
                # Initialize motion tracker
                self.motion_tracker = MotionTracker()
                
                # Initialize alert system
                alert_config = self.settings.get_alert_config()
                self.alert_system = AlertSystem(alert_config)
                
                # Initialize video processor
                self.video_processor = VideoProcessor(
                    max_fps=yolo_config['frame_rate'],
                    buffer_size=yolo_config['buffer_size']
                )
                
                st.success("Detection components initialized successfully!")
                
            except Exception as e:
                st.error(f"Failed to initialize detection components: {str(e)}")
    
    def _render_sidebar(self):
        """Render sidebar controls"""
        st.sidebar.header("⚙️ Detection Settings")
        
        # Video source selection with better UI
        st.sidebar.subheader("📹 Video Source")
        
        # Source type selection
        video_source = st.sidebar.selectbox(
            "Select Video Source",
            ["Webcam", "Upload Video File", "RTSP Stream", "Sample Videos"],
            index=0
        )
        
        if video_source == "Webcam":
            st.sidebar.info("🎥 Using webcam for live detection")
            webcam_index = st.sidebar.number_input("Webcam Index", min_value=0, value=0, help="0 for default webcam")
            self.video_source = str(webcam_index)
            
        elif video_source == "Upload Video File":
            st.sidebar.info("📁 Upload a video file for testing")
            
            # File uploader with better styling
            uploaded_file = st.sidebar.file_uploader(
                "Choose a video file",
                type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
                help="Supported formats: MP4, AVI, MOV, MKV, WEBM"
            )
            
            if uploaded_file:
                # Show file info
                st.sidebar.success(f"✅ File uploaded: {uploaded_file.name}")
                st.sidebar.info(f"Size: {uploaded_file.size / (1024*1024):.1f} MB")
                
                # Save uploaded file temporarily
                temp_path = Path("temp") / uploaded_file.name
                temp_path.parent.mkdir(exist_ok=True)
                
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                self.video_source = str(temp_path)
                st.sidebar.success("📁 File saved and ready for detection")
            else:
                self.video_source = None
                st.sidebar.warning("⚠️ Please upload a video file")
                
        elif video_source == "Sample Videos":
            st.sidebar.info("🎬 Choose from sample videos")
            
            # Sample video selection
            sample_videos = [
                "Sample Traffic Video",
                "Sample Accident Video", 
                "Sample Normal Traffic"
            ]
            
            selected_sample = st.sidebar.selectbox(
                "Select Sample Video",
                sample_videos,
                help="Choose a sample video for testing"
            )
            
            if selected_sample:
                # For now, we'll use a placeholder path
                # In a real implementation, you'd have sample videos in data/samples/
                sample_path = f"data/samples/{selected_sample.lower().replace(' ', '_')}.mp4"
                self.video_source = sample_path
                st.sidebar.info(f"🎬 Selected: {selected_sample}")
                
        else:  # RTSP Stream
            st.sidebar.info("🌐 Connect to RTSP stream")
            rtsp_url = st.sidebar.text_input(
                "RTSP URL", 
                "rtsp://...",
                help="Enter RTSP stream URL"
            )
            self.video_source = rtsp_url if rtsp_url != "rtsp://..." else None
        
        # Detection settings
        st.sidebar.subheader("Detection Settings")
        self.confidence_threshold = st.sidebar.slider(
            "Detection Confidence",
            min_value=0.1,
            max_value=1.0,
            value=self.settings.detection_confidence,
            step=0.1
        )
        
        self.accident_threshold = st.sidebar.slider(
            "Accident Threshold",
            min_value=0.1,
            max_value=1.0,
            value=self.settings.accident_threshold,
            step=0.1
        )
        
        # Update thresholds
        if self.yolo_detector:
            self.yolo_detector.update_confidence_threshold(self.confidence_threshold)
        if self.accident_detector:
            self.accident_detector.update_confidence_threshold(self.accident_threshold)
        
        # Display settings
        st.sidebar.subheader("Display Settings")
        self.show_detections = st.sidebar.checkbox("Show Detections", value=True)
        self.show_tracks = st.sidebar.checkbox("Show Tracks", value=True)
        self.show_confidence = st.sidebar.checkbox("Show Confidence", value=True)
    
    def _render_video_feed(self):
        """Render the video feed"""
        st.subheader("🎥 Live Video Feed")
        
        # Create columns for better layout
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Video placeholder with better styling
            video_placeholder = st.empty()
            
            # Add a container for video display
            with st.container():
                if self.is_detecting:
                    # Use current frame directly
                    if self.current_frame is not None:
                        # Draw detections if enabled
                        if self.show_detections and 'detections' in self.detection_results:
                            frame_with_detections = self.yolo_detector.draw_detections(
                                self.current_frame,
                                self.detection_results['detections'],
                                show_labels=True,
                                show_confidence=self.show_confidence
                            )
                        else:
                            frame_with_detections = self.current_frame
                        
                        # Draw tracks if enabled
                        if self.show_tracks and 'tracks' in self.detection_results:
                            frame_with_detections = self.motion_tracker.draw_tracks(
                                frame_with_detections,
                                self.detection_results['tracks'],
                                show_trajectories=True,
                                show_ids=True
                            )
                        
                        # Convert to RGB for display
                        frame_rgb = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
                        
                        # Display with better styling
                        video_placeholder.image(
                            frame_rgb, 
                            channels="RGB", 
                            use_column_width=True,
                            caption="Live Detection Feed"
                        )
                    else:
                        video_placeholder.info("🔄 Initializing video feed...")
                else:
                    # Show placeholder when not detecting
                    video_placeholder.info("📹 Click 'Start Detection' to begin monitoring")
        
        with col2:
            # Detection status with better styling
            st.subheader("📊 Status")
            status_placeholder = st.empty()
            
            if self.is_detecting:
                # Use detection results directly
                if self.detection_results.get('accident_detected', False):
                    status_placeholder.error("🚨 ACCIDENT DETECTED!")
                    st.error("Emergency alerts sent!")
                else:
                    status_placeholder.success("✅ Monitoring")
                    st.success("No accidents detected")
                
                # Show current video source
                st.info(f"📹 Source: {self.video_source}")
                
                # Show FPS
                st.metric("Live FPS", f"{self.current_fps:.1f}")
                
                # Show detection info
                if 'detections' in self.detection_results:
                    detections = self.detection_results['detections']
                    st.metric("Objects Detected", len(detections))
                
                # Show system health
                st.subheader("🏥 System Health")
                if self.yolo_detector and self.accident_detector and self.motion_tracker:
                    st.success("✅ All systems operational")
                else:
                    st.error("❌ System components missing")
                    
            else:
                status_placeholder.info("⏸️ Ready")
                st.info("Waiting to start detection")
                
                # Show system readiness
                st.subheader("🏥 System Health")
                components_ready = all([
                    self.yolo_detector is not None,
                    self.accident_detector is not None,
                    self.motion_tracker is not None,
                    self.video_processor is not None,
                    self.alert_system is not None
                ])
                
                if components_ready:
                    st.success("✅ All components ready")
                else:
                    st.warning("⚠️ Some components not initialized")
    
    def _render_detection_info(self):
        """Render detection information"""
        st.subheader("Detection Info")
        
        if not self.is_detecting:
            st.info("Start detection to see real-time information")
            return
        
        # Current detections
        if 'detections' in self.detection_results:
            detections = self.detection_results['detections']
            st.metric("Objects Detected", len(detections))
            
            # Object counts by class
            class_counts = {}
            for detection in detections:
                class_name = detection['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            st.write("**Object Counts:**")
            for class_name, count in class_counts.items():
                st.write(f"- {class_name}: {count}")
        
        # Tracking info
        if 'tracks' in self.detection_results:
            tracks = self.detection_results['tracks']
            st.metric("Active Tracks", len(tracks))
        
        # Accident detection
        if 'accident_result' in self.detection_results:
            accident_result = self.detection_results['accident_result']
            confidence = accident_result.get('confidence', 0)
            
            st.metric("Accident Confidence", f"{confidence:.2%}")
            
            if accident_result.get('is_accident', False):
                st.error("🚨 ACCIDENT DETECTED!")
            else:
                st.success("✅ Normal traffic")
        
        # Performance metrics
        st.subheader("Performance")
        st.metric("FPS", f"{self.current_fps:.1f}")
        
        if self.yolo_detector:
            yolo_stats = self.yolo_detector.get_performance_stats()
            st.metric("YOLO FPS", f"{yolo_stats.get('fps', 0):.1f}")
    
    def _render_controls(self):
        """Render detection controls"""
        st.subheader("🎮 Detection Controls")
        
        # Main control buttons
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("▶️ Start Detection", type="primary", use_container_width=True):
                self._start_detection()
        
        with col2:
            if st.button("⏹️ Stop Detection", use_container_width=True):
                self._stop_detection()
        
        with col3:
            if st.button("🔄 Reset System", use_container_width=True):
                self._reset_system()
        
        with col4:
            if st.button("📊 Show Debug Info", use_container_width=True):
                st.session_state.show_debug = not st.session_state.get('show_debug', False)
        
        # Recording controls
        st.subheader("📹 Recording Controls")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🎬 Start Recording", disabled=not self.is_detecting, use_container_width=True):
                self._start_recording()
        
        with col2:
            if st.button("⏸️ Stop Recording", use_container_width=True):
                self._stop_recording()
        
        with col3:
            if st.button("📁 Open Recordings", use_container_width=True):
                st.info("Recordings saved in 'recordings/' directory")
        
        # Quick actions
        st.subheader("⚡ Quick Actions")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🎥 Test Webcam", use_container_width=True):
                self.video_source = "0"
                st.success("Webcam selected for testing")
        
        with col2:
            if st.button("📋 System Status", use_container_width=True):
                self._show_system_status()
    
    def _render_performance_metrics(self):
        """Render performance metrics"""
        st.subheader("System Performance")
        
        # Always show performance metrics, even when not detecting
        if not self.is_detecting:
            st.info("Start detection to see real-time performance metrics")
            return
        
        # Create metrics columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current FPS", f"{self.current_fps:.1f}")
        
        with col2:
            if self.yolo_detector:
                yolo_stats = self.yolo_detector.get_performance_stats()
                st.metric("YOLO FPS", f"{yolo_stats.get('fps', 0):.1f}")
        
        with col3:
            if self.accident_detector:
                lstm_stats = self.accident_detector.get_performance_stats()
                avg_time = lstm_stats.get('avg_inference_time', 0)
                fps = 1.0 / avg_time if avg_time > 0 else 0
                st.metric("LSTM FPS", f"{fps:.1f}")
        
        with col4:
            if self.motion_tracker:
                tracker_stats = self.motion_tracker.get_performance_stats()
                st.metric("Tracker FPS", f"{tracker_stats.get('fps', 0):.1f}")
        
        # Detailed performance info
        with st.expander("Detailed Performance Info"):
            if self.yolo_detector:
                yolo_info = self.yolo_detector.get_model_info()
                st.write("**YOLO Detector:**")
                st.json(yolo_info)
            
            if self.accident_detector:
                lstm_info = self.accident_detector.get_model_info()
                st.write("**LSTM Detector:**")
                st.json(lstm_info)
            
            if self.motion_tracker:
                tracker_info = self.motion_tracker.get_tracker_info()
                st.write("**Motion Tracker:**")
                st.json(tracker_info)
    
    def _start_detection(self):
        """Start detection process"""
        if not self.video_source:
            st.error("Please select a video source first")
            return
        
        try:
            # Open video source
            if not self.video_processor.open_video_source(self.video_source):
                st.error("Failed to open video source")
                return
            
            # Start detection thread
            self.is_detecting = True
            self.detection_thread = threading.Thread(target=self._detection_loop)
            self.detection_thread.daemon = True
            self.detection_thread.start()
            
            st.success("✅ Detection started successfully!")
            
        except Exception as e:
            st.error(f"Failed to start detection: {str(e)}")
            self.is_detecting = False
    
    def _stop_detection(self):
        """Stop detection process"""
        try:
            # Stop detection
            self.is_detecting = False
            
            # Wait for thread to finish
            if self.detection_thread and self.detection_thread.is_alive():
                self.detection_thread.join(timeout=5)
            
            # Release video processor
            if self.video_processor:
                self.video_processor.release()
            
            # Clear current frame and results
            self.current_frame = None
            self.detection_results = {}
            
            st.success("✅ Detection stopped successfully!")
            
        except Exception as e:
            st.error(f"Error stopping detection: {str(e)}")
            # Force stop even if there's an error
            self.is_detecting = False
    
    def _reset_system(self):
        """Reset the detection system"""
        self._stop_detection()
        
        # Reset components
        if self.yolo_detector:
            self.yolo_detector.reset_performance_stats()
        if self.accident_detector:
            self.accident_detector.reset_buffer()
        if self.motion_tracker:
            self.motion_tracker.reset_tracker()
        if self.video_processor:
            self.video_processor.reset_stats()
        
        # Reset state
        self.current_frame = None
        self.detection_results = {}
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0
        
        st.success("System reset successfully!")
    
    def _render_debug_info(self):
        """Render debug information"""
        st.subheader("🔍 Debug Information")
        
        # Component status with better styling
        st.write("**🔧 Component Status:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"- YOLO Detector: {'✅ Initialized' if self.yolo_detector else '❌ Not initialized'}")
            st.write(f"- LSTM Detector: {'✅ Initialized' if self.accident_detector else '❌ Not initialized'}")
            st.write(f"- Motion Tracker: {'✅ Initialized' if self.motion_tracker else '❌ Not initialized'}")
        
        with col2:
            st.write(f"- Video Processor: {'✅ Initialized' if self.video_processor else '❌ Not initialized'}")
            st.write(f"- Alert System: {'✅ Initialized' if self.alert_system else '❌ Not initialized'}")
            st.write(f"- Database: {'✅ Connected' if self.database else '❌ Not connected'}")
        
        # Detection state
        st.write("**📊 Detection State:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"- Is Detecting: {'🟢 Yes' if self.is_detecting else '🔴 No'}")
            st.write(f"- Video Source: {self.video_source}")
            st.write(f"- Current FPS: {self.current_fps:.1f}")
        
        with col2:
            st.write(f"- Detection Thread: {'🟢 Running' if self.detection_thread and self.detection_thread.is_alive() else '🔴 Stopped'}")
            st.write(f"- Frame Count: {self.fps_counter}")
            st.write(f"- Buffer Size: {len(self.accident_detector.feature_buffer) if self.accident_detector else 0}")
        
        # Current state
        st.write("**💾 Current State:**")
        current_state = {
            'is_detecting': self.is_detecting,
            'video_source': self.video_source,
            'current_fps': self.current_fps,
            'frame_count': self.fps_counter,
            'has_current_frame': self.current_frame is not None,
            'detection_results_keys': list(self.detection_results.keys()) if self.detection_results else []
        }
        st.json(current_state)
    
    def _show_system_status(self):
        """Show comprehensive system status"""
        st.subheader("📋 System Status Report")
        
        # System health
        st.write("**🏥 System Health:**")
        
        # Check components
        components_ok = all([
            self.yolo_detector is not None,
            self.accident_detector is not None,
            self.motion_tracker is not None,
            self.video_processor is not None,
            self.alert_system is not None
        ])
        
        if components_ok:
            st.success("✅ All components initialized successfully")
        else:
            st.error("❌ Some components failed to initialize")
        
        # Performance metrics
        st.write("**⚡ Performance Metrics:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Current FPS", f"{self.current_fps:.1f}")
            if self.yolo_detector:
                yolo_stats = self.yolo_detector.get_performance_stats()
                st.metric("YOLO FPS", f"{yolo_stats.get('fps', 0):.1f}")
        
        with col2:
            if self.accident_detector:
                lstm_stats = self.accident_detector.get_performance_stats()
                avg_time = lstm_stats.get('avg_inference_time', 0)
                fps = 1.0 / avg_time if avg_time > 0 else 0
                st.metric("LSTM FPS", f"{fps:.1f}")
            
            if self.motion_tracker:
                tracker_stats = self.motion_tracker.get_performance_stats()
                st.metric("Tracker FPS", f"{tracker_stats.get('fps', 0):.1f}")
        
        # Video source info
        st.write("**📹 Video Source Information:**")
        if self.video_source:
            st.info(f"Source: {self.video_source}")
            if Path(self.video_source).exists():
                file_size = Path(self.video_source).stat().st_size / (1024*1024)
                st.info(f"File Size: {file_size:.1f} MB")
        else:
            st.warning("No video source selected")
        
        # Memory usage (simplified)
        st.write("**💾 Memory Usage:**")
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        st.metric("Memory Usage", f"{memory_mb:.1f} MB")
    
    def _start_recording(self):
        """Start video recording"""
        if not self.is_detecting:
            st.error("Detection must be running to start recording")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"recordings/accident_detection_{timestamp}.mp4"
            
            if self.video_processor.start_recording(output_path):
                st.success(f"Recording started: {output_path}")
            else:
                st.error("Failed to start recording")
                
        except Exception as e:
            st.error(f"Error starting recording: {str(e)}")
    
    def _stop_recording(self):
        """Stop video recording"""
        if self.video_processor:
            self.video_processor.stop_recording()
            st.info("Recording stopped")
    
    def _detection_loop(self):
        """Main detection loop"""
        try:
            while self.is_detecting:
                # Get frame
                frame = self.video_processor.get_frame()
                if frame is None:
                    # If no frame available, try again after a short delay
                    time.sleep(0.1)
                    continue
                
                # Store current frame
                self.current_frame = frame.copy()
                
                # Run YOLO detection
                detections = self.yolo_detector.detect(frame)
                
                # Update motion tracking
                tracks = self.motion_tracker.update_tracks(detections, frame)
                
                # Update LSTM features
                self.accident_detector.update_features(detections, frame.shape[:2])
                
                # Detect accidents
                accident_result = self.accident_detector.detect_accident()
                
                # Detect collisions
                collisions = self.motion_tracker.detect_collisions(tracks)
                
                # Store results
                self.detection_results = {
                    'detections': detections,
                    'tracks': tracks,
                    'accident_result': accident_result,
                    'collisions': collisions,
                    'accident_detected': accident_result.get('is_accident', False)
                }
                
                # Handle accident detection
                if accident_result.get('is_accident', False):
                    self._handle_accident_detection(frame, accident_result)
                
                # Update FPS
                self._update_fps()
                
                # Control frame rate
                time.sleep(1.0 / self.settings.frame_rate)
                
        except Exception as e:
            logger.error(f"Error in detection loop: {str(e)}")
            self.is_detecting = False
    
    def _handle_accident_detection(self, frame: np.ndarray, accident_result: Dict):
        """Handle accident detection"""
        try:
            # Save incident frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            frame_path = f"incidents/accident_{timestamp}.jpg"
            
            # Create directory if needed
            Path(frame_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Save frame
            cv2.imwrite(frame_path, frame)
            
            # Add to database
            incident_id = self.database.add_incident(
                location="Unknown Location",  # Could be enhanced with GPS
                latitude=0.0,
                longitude=0.0,
                confidence=accident_result.get('confidence', 0.0),
                severity="high" if accident_result.get('confidence', 0.0) > 0.8 else "medium",
                video_path=None,  # Could save video clip
                thumbnail_path=frame_path,
                description=f"Accident detected with confidence {accident_result.get('confidence', 0.0):.2%}"
            )
            
            # Send emergency alerts
            if self.alert_system:
                alert_result = self.alert_system.send_emergency_alert(
                    incident_id=incident_id,
                    location="Unknown Location",
                    severity="high" if accident_result.get('confidence', 0.0) > 0.8 else "medium",
                    confidence=accident_result.get('confidence', 0.0)
                )
                
                # Log alert results
                if alert_result.get('sms_sent') or alert_result.get('email_sent'):
                    st.warning("🚨 Emergency alerts sent!")
            
        except Exception as e:
            st.error(f"Error handling accident detection: {str(e)}")
    
    def _update_fps(self):
        """Update FPS calculation"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
