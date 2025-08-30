# AI-based Accident Detection & Emergency Alert System

A software-only AI/ML system that detects road accidents using CCTV or drone footage, triggers emergency alerts via SMS/Email, and logs incidents in a centralized dashboard.

## 🚀 Features

- **Real-time Accident Detection**: Uses YOLOv8 for object detection and LSTM for motion anomaly analysis
- **Emergency Alerts**: Automatic SMS/Email notifications via Twilio and SMTP
- **Live Dashboard**: Streamlit-based web interface for monitoring and incident history
- **Video Processing**: Handles both pre-recorded and live CCTV/drone footage
- **Scalable Architecture**: Designed for multiple concurrent video streams

## 📋 Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)
- Webcam or video files for testing

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd accident-detection-system
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and configuration
   ```

## 🚀 Quick Start

1. **Run the dashboard**
   ```bash
   python app.py
   ```

2. **Access the web interface**
   - Open your browser and go to `http://localhost:8501`

3. **Test with sample video**
   - Upload a video file through the dashboard
   - Or use your webcam for real-time detection

## 📁 Project Structure

```
accident-detection-system/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variables template
├── config/
│   └── settings.py           # Configuration settings
├── models/
│   ├── __init__.py
│   ├── yolo_detector.py      # YOLOv8 object detection
│   ├── lstm_detector.py      # LSTM accident detection
│   └── motion_tracker.py     # DeepSORT motion tracking
├── utils/
│   ├── __init__.py
│   ├── alert_system.py       # SMS/Email alert functionality
│   ├── database.py           # Database operations
│   └── video_processor.py    # Video processing utilities
├── data/
│   ├── models/               # Pre-trained model weights
│   └── samples/              # Sample videos for testing
└── dashboard/
    ├── __init__.py
    ├── pages/
    │   ├── live_detection.py # Live detection page
    │   ├── history.py        # Incident history page
    │   └── settings.py       # System settings page
    └── components/
        ├── __init__.py
        └── video_player.py   # Custom video player component
```

## 🔧 Configuration

### Environment Variables (.env)

```env
# Twilio Configuration (for SMS alerts)
TWILIO_ACCOUNT_SID=your_account_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_PHONE_NUMBER=your_twilio_number

# Email Configuration (for email alerts)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
EMAIL_USERNAME=your_email@gmail.com
EMAIL_PASSWORD=your_app_password

# Database Configuration
DATABASE_URL=sqlite:///accidents.db

# Google Maps API (for location tagging)
GOOGLE_MAPS_API_KEY=your_google_maps_api_key

# Model Configuration
YOLO_MODEL_PATH=models/yolov8n.pt
LSTM_MODEL_PATH=models/accident_detector.pth
```

## 📊 Dashboard Features

- **Live Detection**: Real-time accident detection from video feeds
- **Incident History**: View and search through past accidents
- **Alert Management**: Configure and monitor emergency alerts
- **System Settings**: Adjust detection sensitivity and notification preferences

## 🤖 AI Models

### YOLOv8 Object Detection
- Detects vehicles, pedestrians, and obstacles
- Real-time processing with high accuracy
- Configurable confidence thresholds

### LSTM Accident Detection
- Analyzes motion patterns for collision detection
- Reduces false positives from normal traffic stops
- Trained on annotated accident datasets

### DeepSORT Motion Tracking
- Tracks individual vehicles across frames
- Maintains object identity for collision analysis
- Kalman filter-based prediction

## 📈 Performance Metrics

- **Detection Accuracy**: >90% for clear accident scenarios
- **False Positive Rate**: <10% for MVP
- **Latency**: <5 seconds detection-to-alert time
- **Scalability**: Supports multiple concurrent video streams

## 🔒 Privacy & Compliance

- GDPR-compliant data handling
- Local processing option for sensitive footage
- Configurable data retention policies
- Secure API key management

## 🚀 Deployment

### Local Development
```bash
python app.py
```

### Production Deployment
```bash
# Using Docker
docker build -t accident-detection .
docker run -p 8501:8501 accident-detection

# Using Streamlit Cloud
# Deploy directly to Streamlit Cloud for easy hosting
```

## 📝 API Documentation

### Emergency Alert Endpoints

- `POST /api/alert/sms` - Send SMS alert
- `POST /api/alert/email` - Send email alert
- `GET /api/incidents` - Get incident history
- `POST /api/detect` - Process video for accident detection

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support and questions:
- Create an issue in the repository
- Check the documentation in the `/docs` folder
- Review the troubleshooting guide

## 🔮 Future Enhancements

- IoT sensor integration for improved accuracy
- Severity estimation using damage analysis AI
- Automatic traffic light control for emergency vehicles
- Mobile app for citizen accident reporting
- Multi-language support for international deployment
