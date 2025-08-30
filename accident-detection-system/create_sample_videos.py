#!/usr/bin/env python3
"""
Create Sample Videos for Accident Detection Testing
Generates sample videos for testing the system
"""

import cv2
import numpy as np
from pathlib import Path
import random

def create_sample_traffic_video():
    """Create a sample traffic video"""
    print("Creating sample traffic video...")
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Create video writer
    output_path = Path("data/samples/sample_traffic_video.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Create background (road)
    road_color = (50, 50, 50)  # Dark gray
    
    for frame_num in range(total_frames):
        # Create background
        frame = np.full((height, width, 3), road_color, dtype=np.uint8)
        
        # Add road markings
        cv2.line(frame, (0, height//2), (width, height//2), (255, 255, 255), 3)
        cv2.line(frame, (0, height//2 + 50), (width, height//2 + 50), (255, 255, 255), 3)
        
        # Add moving cars
        car_positions = [
            (frame_num * 5 % width, height//2 - 30),
            ((frame_num * 3 + 200) % width, height//2 + 80),
            ((frame_num * 7 + 400) % width, height//2 - 60)
        ]
        
        for pos in car_positions:
            # Draw car rectangle
            cv2.rectangle(frame, (pos[0], pos[1]), (pos[0] + 60, pos[1] + 30), (0, 0, 255), -1)
            # Add car details
            cv2.rectangle(frame, (pos[0] + 5, pos[1] + 5), (pos[0] + 55, pos[1] + 25), (255, 255, 255), 2)
        
        # Add pedestrians
        if frame_num % 60 < 30:  # Pedestrian appears every 2 seconds
            ped_pos = (width//2, height - 50)
            cv2.circle(frame, ped_pos, 15, (0, 255, 0), -1)  # Head
            cv2.line(frame, (ped_pos[0], ped_pos[1] + 15), (ped_pos[0], ped_pos[1] + 40), (0, 255, 0), 3)  # Body
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created: {output_path}")

def create_sample_accident_video():
    """Create a sample accident video"""
    print("Creating sample accident video...")
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration = 8  # seconds
    total_frames = fps * duration
    
    # Create video writer
    output_path = Path("data/samples/sample_accident_video.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Create background (road)
    road_color = (50, 50, 50)
    
    for frame_num in range(total_frames):
        # Create background
        frame = np.full((height, width, 3), road_color, dtype=np.uint8)
        
        # Add road markings
        cv2.line(frame, (0, height//2), (width, height//2), (255, 255, 255), 3)
        
        # Normal traffic for first 4 seconds
        if frame_num < fps * 4:
            # Add moving cars
            car1_pos = (frame_num * 4 % width, height//2 - 30)
            car2_pos = ((frame_num * 3 + 300) % width, height//2 + 30)
            
            cv2.rectangle(frame, (car1_pos[0], car1_pos[1]), (car1_pos[0] + 60, car1_pos[1] + 30), (0, 0, 255), -1)
            cv2.rectangle(frame, (car2_pos[0], car2_pos[1]), (car2_pos[0] + 60, car2_pos[1] + 30), (255, 0, 0), -1)
        
        # Accident simulation (frames 4-6 seconds)
        elif frame_num < fps * 6:
            # Cars collide in the middle
            collision_x = width // 2
            car1_pos = (collision_x - 30, height//2 - 15)
            car2_pos = (collision_x + 30, height//2 + 15)
            
            # Draw damaged cars
            cv2.rectangle(frame, (car1_pos[0], car1_pos[1]), (car1_pos[0] + 60, car1_pos[1] + 30), (0, 0, 128), -1)
            cv2.rectangle(frame, (car2_pos[0], car2_pos[1]), (car2_pos[0] + 60, car2_pos[1] + 30), (128, 0, 0), -1)
            
            # Add debris
            for _ in range(10):
                debris_x = collision_x + random.randint(-50, 50)
                debris_y = height//2 + random.randint(-30, 30)
                cv2.circle(frame, (debris_x, debris_y), 3, (255, 255, 0), -1)
        
        # Aftermath (frames 6-8 seconds)
        else:
            # Stationary damaged cars
            car1_pos = (width//2 - 30, height//2 - 15)
            car2_pos = (width//2 + 30, height//2 + 15)
            
            cv2.rectangle(frame, (car1_pos[0], car1_pos[1]), (car1_pos[0] + 60, car1_pos[1] + 30), (0, 0, 128), -1)
            cv2.rectangle(frame, (car2_pos[0], car2_pos[1]), (car2_pos[0] + 60, car2_pos[1] + 30), (128, 0, 0), -1)
            
            # Add emergency indicators
            if frame_num % 20 < 10:  # Flashing lights
                cv2.circle(frame, (width//2, height//2), 20, (0, 255, 255), -1)
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created: {output_path}")

def create_sample_normal_traffic():
    """Create a sample normal traffic video"""
    print("Creating sample normal traffic video...")
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration = 12  # seconds
    total_frames = fps * duration
    
    # Create video writer
    output_path = Path("data/samples/sample_normal_traffic.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Create background (road)
    road_color = (50, 50, 50)
    
    for frame_num in range(total_frames):
        # Create background
        frame = np.full((height, width, 3), road_color, dtype=np.uint8)
        
        # Add road markings
        cv2.line(frame, (0, height//2), (width, height//2), (255, 255, 255), 3)
        cv2.line(frame, (0, height//2 + 50), (width, height//2 + 50), (255, 255, 255), 3)
        
        # Add various vehicles moving at different speeds
        vehicles = [
            ((frame_num * 3 % width, height//2 - 40), (0, 0, 255)),  # Red car
            (((frame_num * 2 + 150) % width, height//2 + 60), (255, 0, 0)),  # Blue car
            (((frame_num * 4 + 300) % width, height//2 - 20), (0, 255, 0)),  # Green car
            (((frame_num * 1 + 450) % width, height//2 + 80), (255, 255, 0)),  # Yellow car
        ]
        
        for pos, color in vehicles:
            # Draw vehicle
            cv2.rectangle(frame, (pos[0], pos[1]), (pos[0] + 50, pos[1] + 25), color, -1)
            # Add vehicle details
            cv2.rectangle(frame, (pos[0] + 5, pos[1] + 5), (pos[0] + 45, pos[1] + 20), (255, 255, 255), 1)
        
        # Add occasional pedestrians
        if frame_num % 90 < 30:  # Pedestrian every 3 seconds
            ped_pos = (width//2, height - 50)
            cv2.circle(frame, ped_pos, 12, (0, 255, 0), -1)  # Head
            cv2.line(frame, (ped_pos[0], ped_pos[1] + 12), (ped_pos[0], ped_pos[1] + 35), (0, 255, 0), 2)  # Body
        
        # Add traffic signs
        if frame_num % 120 < 60:  # Traffic light
            light_pos = (width - 50, 50)
            cv2.circle(frame, light_pos, 15, (0, 255, 0), -1)  # Green light
        
        out.write(frame)
    
    out.release()
    print(f"✅ Created: {output_path}")

def main():
    """Create all sample videos"""
    print("🎬 Creating Sample Videos for Accident Detection Testing")
    print("=" * 60)
    
    # Create sample videos
    create_sample_traffic_video()
    create_sample_accident_video()
    create_sample_normal_traffic()
    
    print("\n" + "=" * 60)
    print("🎉 All sample videos created successfully!")
    print("\n📁 Videos saved in: data/samples/")
    print("   • sample_traffic_video.mp4 - General traffic scene")
    print("   • sample_accident_video.mp4 - Simulated accident")
    print("   • sample_normal_traffic.mp4 - Normal traffic flow")
    
    print("\n💡 Usage:")
    print("   1. Go to the Live Detection page")
    print("   2. Select 'Sample Videos' from the video source dropdown")
    print("   3. Choose a sample video and start detection")
    print("   4. Test the accident detection system")

if __name__ == "__main__":
    main()
