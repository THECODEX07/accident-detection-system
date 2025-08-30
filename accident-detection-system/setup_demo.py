#!/usr/bin/env python3
"""
Demo Setup Script for Accident Detection System
Sets up the system without requiring SMTP or Twilio credentials
"""

import os
from pathlib import Path

def create_demo_env():
    """Create a demo environment file"""
    env_content = """# Accident Detection System - Demo Configuration
# This configuration runs without external alert services

# Database Configuration
DATABASE_URL=sqlite:///accidents.db

# Detection Settings
DETECTION_CONFIDENCE=0.5
ACCIDENT_THRESHOLD=0.7
FRAME_RATE=30
BUFFER_SIZE=60

# System Settings
DEBUG_MODE=True
LOG_LEVEL=INFO
MAX_VIDEO_SIZE=100
RETAIN_VIDEO_DAYS=30

# Dashboard Settings
DASHBOARD_PORT=8501
DASHBOARD_HOST=0.0.0.0
ENABLE_WEBCAM=True
ENABLE_FILE_UPLOAD=True

# Performance Settings
USE_GPU=True
BATCH_SIZE=4
NUM_WORKERS=2

# Demo Mode - No external alerts
# Leave these empty for demo mode
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
TWILIO_PHONE_NUMBER=
SMTP_SERVER=
SMTP_PORT=
EMAIL_USERNAME=
EMAIL_PASSWORD=
EMERGENCY_NUMBERS=
HOSPITAL_EMAILS=
POLICE_EMAILS=
"""
    
    with open('.env', 'w') as f:
        f.write(env_content)
    
    print("✅ Demo environment file created (.env)")
    print("📝 The system will run in demo mode without external alerts")

def create_directories():
    """Create necessary directories"""
    directories = [
        'data',
        'data/models',
        'data/samples',
        'logs',
        'incidents',
        'recordings',
        'temp'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def main():
    """Main setup function"""
    print("🚨 Accident Detection System - Demo Setup")
    print("=" * 50)
    print("This will set up the system for demo/testing without external services")
    print()
    
    # Create demo environment
    create_demo_env()
    
    # Create directories
    create_directories()
    
    print("\n" + "=" * 50)
    print("🎉 Demo setup complete!")
    print()
    print("Next steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run the application: streamlit run app.py")
    print("3. Open your browser to: http://localhost:8501")
    print()
    print("📱 The system will:")
    print("   ✅ Detect accidents and incidents")
    print("   ✅ Log everything to the database")
    print("   ✅ Show real-time detection results")
    print("   ✅ Save incident frames and videos")
    print("   ⚠️  NOT send external alerts (demo mode)")
    print()
    print("💡 To add alerts later:")
    print("   - Get a free Twilio account for SMS alerts")
    print("   - Or use Gmail SMTP for email alerts")
    print("   - Then update the .env file with your credentials")

if __name__ == "__main__":
    main()
