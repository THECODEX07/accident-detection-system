"""
Video processing utilities for the Accident Detection System
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Generator
from pathlib import Path
import time
from datetime import datetime
import threading
from queue import Queue
from loguru import logger

class VideoProcessor:
    """Video processing utilities"""
    
    def __init__(self, max_fps: int = 30, buffer_size: int = 100):
        """
        Initialize video processor
        
        Args:
            max_fps: Maximum frames per second to process
            buffer_size: Size of frame buffer
        """
        self.max_fps = max_fps
        self.buffer_size = buffer_size
        self.frame_interval = 1.0 / max_fps if max_fps > 0 else 0
        
        # Video capture
        self.cap = None
        self.is_recording = False
        self.recording_thread = None
        self.frame_queue = Queue(maxsize=buffer_size)
        
        # Video writer
        self.video_writer = None
        self.output_path = None
        
        # Performance tracking
        self.frame_count = 0
        self.processing_times = []
        
        logger.info(f"Video processor initialized with max FPS: {max_fps}")
    
    def open_video_source(self, source: str) -> bool:
        """
        Open video source (file, webcam, or RTSP stream)
        
        Args:
            source: Video source (file path, webcam index, or RTSP URL)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Close existing capture
            if self.cap is not None:
                self.cap.release()
            
            # Try to open as integer (webcam)
            try:
                source_int = int(source)
                self.cap = cv2.VideoCapture(source_int)
            except ValueError:
                # Open as file or URL
                self.cap = cv2.VideoCapture(source)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {source}")
                return False
            
            # Get video properties
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"Video source opened: {source}")
            logger.info(f"Properties: {width}x{height}, {fps:.2f} FPS, {frame_count} frames")
            
            return True
            
        except Exception as e:
            logger.error(f"Error opening video source {source}: {str(e)}")
            return False
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get next frame from video source
        
        Returns:
            Frame as numpy array or None if failed
        """
        try:
            if self.cap is None or not self.cap.isOpened():
                return None
            
            ret, frame = self.cap.read()
            if not ret:
                return None
            
            self.frame_count += 1
            return frame
            
        except Exception as e:
            logger.error(f"Error reading frame: {str(e)}")
            return None
    
    def get_frames(self, max_frames: int = None) -> Generator[np.ndarray, None, None]:
        """
        Generator for getting frames from video source
        
        Args:
            max_frames: Maximum number of frames to yield
            
        Yields:
            Frames as numpy arrays
        """
        frame_count = 0
        
        while True:
            frame = self.get_frame()
            if frame is None:
                break
            
            yield frame
            frame_count += 1
            
            if max_frames and frame_count >= max_frames:
                break
    
    def start_recording(self, output_path: str, fps: int = 30, codec: str = 'mp4v'):
        """
        Start recording video
        
        Args:
            output_path: Output video file path
            fps: Frames per second for recording
            codec: Video codec to use
        """
        try:
            if self.cap is None:
                logger.error("No video source available for recording")
                return False
            
            # Get video properties
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Create output directory if needed
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not self.video_writer.isOpened():
                logger.error(f"Failed to create video writer: {output_path}")
                return False
            
            self.output_path = output_path
            self.is_recording = True
            
            # Start recording thread
            self.recording_thread = threading.Thread(target=self._recording_loop)
            self.recording_thread.daemon = True
            self.recording_thread.start()
            
            logger.info(f"Started recording to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error starting recording: {str(e)}")
            return False
    
    def stop_recording(self):
        """Stop recording video"""
        try:
            self.is_recording = False
            
            if self.recording_thread:
                self.recording_thread.join(timeout=5)
            
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            
            logger.info(f"Stopped recording: {self.output_path}")
            self.output_path = None
            
        except Exception as e:
            logger.error(f"Error stopping recording: {str(e)}")
    
    def _recording_loop(self):
        """Recording loop for background thread"""
        try:
            while self.is_recording:
                frame = self.get_frame()
                if frame is None:
                    break
                
                if self.video_writer and self.video_writer.isOpened():
                    self.video_writer.write(frame)
                
                # Control frame rate
                if self.frame_interval > 0:
                    time.sleep(self.frame_interval)
                    
        except Exception as e:
            logger.error(f"Error in recording loop: {str(e)}")
    
    def save_frame(self, frame: np.ndarray, output_path: str) -> bool:
        """
        Save a single frame as image
        
        Args:
            frame: Frame to save
            output_path: Output image path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create output directory if needed
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save frame
            success = cv2.imwrite(output_path, frame)
            
            if success:
                logger.info(f"Frame saved: {output_path}")
            else:
                logger.error(f"Failed to save frame: {output_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error saving frame: {str(e)}")
            return False
    
    def extract_frames(self, video_path: str, output_dir: str, 
                      frame_interval: int = 1, max_frames: int = None) -> List[str]:
        """
        Extract frames from video file
        
        Args:
            video_path: Input video file path
            output_dir: Output directory for frames
            frame_interval: Extract every Nth frame
            max_frames: Maximum number of frames to extract
            
        Returns:
            List of saved frame paths
        """
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                return []
            
            # Create output directory
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            frame_count = 0
            saved_frames = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract every Nth frame
                if frame_count % frame_interval == 0:
                    frame_filename = f"frame_{frame_count:06d}.jpg"
                    frame_path = output_path / frame_filename
                    
                    if cv2.imwrite(str(frame_path), frame):
                        saved_frames.append(str(frame_path))
                    
                    # Check max frames limit
                    if max_frames and len(saved_frames) >= max_frames:
                        break
                
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {len(saved_frames)} frames from {video_path}")
            return saved_frames
            
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            return []
    
    def create_video_from_frames(self, frame_paths: List[str], output_path: str, 
                               fps: int = 30, codec: str = 'mp4v') -> bool:
        """
        Create video from list of frame images
        
        Args:
            frame_paths: List of frame image paths
            output_path: Output video path
            fps: Frames per second
            codec: Video codec
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not frame_paths:
                logger.error("No frame paths provided")
                return False
            
            # Read first frame to get dimensions
            first_frame = cv2.imread(frame_paths[0])
            if first_frame is None:
                logger.error(f"Failed to read first frame: {frame_paths[0]}")
                return False
            
            height, width = first_frame.shape[:2]
            
            # Create output directory
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*codec)
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not video_writer.isOpened():
                logger.error(f"Failed to create video writer: {output_path}")
                return False
            
            # Write frames
            for frame_path in frame_paths:
                frame = cv2.imread(frame_path)
                if frame is not None:
                    video_writer.write(frame)
            
            video_writer.release()
            logger.info(f"Created video from {len(frame_paths)} frames: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating video from frames: {str(e)}")
            return False
    
    def get_video_info(self, video_path: str) -> Dict[str, any]:
        """
        Get video file information
        
        Args:
            video_path: Video file path
            
        Returns:
            Dictionary with video information
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {}
            
            info = {
                'fps': cap.get(cv2.CAP_PROP_FPS),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS),
                'codec': cap.get(cv2.CAP_PROP_FOURCC)
            }
            
            cap.release()
            return info
            
        except Exception as e:
            logger.error(f"Error getting video info: {str(e)}")
            return {}
    
    def resize_frame(self, frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Resize frame to target size
        
        Args:
            frame: Input frame
            target_size: Target (width, height)
            
        Returns:
            Resized frame
        """
        try:
            return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        except Exception as e:
            logger.error(f"Error resizing frame: {str(e)}")
            return frame
    
    def crop_frame(self, frame: np.ndarray, bbox: List[int]) -> np.ndarray:
        """
        Crop frame to bounding box
        
        Args:
            frame: Input frame
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Cropped frame
        """
        try:
            x1, y1, x2, y2 = bbox
            return frame[y1:y2, x1:x2]
        except Exception as e:
            logger.error(f"Error cropping frame: {str(e)}")
            return frame
    
    def draw_text_on_frame(self, frame: np.ndarray, text: str, position: Tuple[int, int], 
                          font_scale: float = 1.0, color: Tuple[int, int, int] = (255, 255, 255),
                          thickness: int = 2) -> np.ndarray:
        """
        Draw text on frame
        
        Args:
            frame: Input frame
            text: Text to draw
            position: (x, y) position
            font_scale: Font scale
            color: BGR color tuple
            thickness: Text thickness
            
        Returns:
            Frame with text drawn
        """
        try:
            frame_copy = frame.copy()
            cv2.putText(frame_copy, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                       font_scale, color, thickness)
            return frame_copy
        except Exception as e:
            logger.error(f"Error drawing text on frame: {str(e)}")
            return frame
    
    def get_performance_stats(self) -> Dict[str, any]:
        """Get performance statistics"""
        return {
            'frame_count': self.frame_count,
            'avg_processing_time': np.mean(self.processing_times) if self.processing_times else 0,
            'is_recording': self.is_recording,
            'output_path': self.output_path
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.frame_count = 0
        self.processing_times.clear()
    
    def release(self):
        """Release all resources"""
        try:
            self.stop_recording()
            
            if self.cap:
                self.cap.release()
                self.cap = None
            
            logger.info("Video processor released")
            
        except Exception as e:
            logger.error(f"Error releasing video processor: {str(e)}")
    
    def __del__(self):
        """Destructor"""
        self.release()
