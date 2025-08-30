"""
Configuration settings for the Accident Detection System
"""

import os
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from pydantic import validator

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings and configuration"""
    
    # Environment
    environment: str = "development"
    debug_mode: bool = False
    log_level: str = "INFO"
    
    # Twilio Configuration
    twilio_account_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_phone_number: Optional[str] = None
    
    # Email Configuration
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    email_username: Optional[str] = None
    email_password: Optional[str] = None
    
    # Database Configuration
    database_url: str = "sqlite:///accidents.db"
    
    # Google Maps API
    google_maps_api_key: Optional[str] = None
    
    # Model Configuration
    yolo_model_path: str = "models/yolov8n.pt"
    lstm_model_path: str = "models/accident_detector.pth"
    
    # Detection Settings
    detection_confidence: float = 0.5
    accident_threshold: float = 0.7
    frame_rate: int = 30
    buffer_size: int = 60
    
    # Alert Settings
    alert_cooldown: int = 300  # 5 minutes
    emergency_numbers: List[str] = ["911", "112", "999"]
    hospital_emails: List[str] = []
    police_emails: List[str] = []
    
    # System Settings
    max_video_size: int = 100  # MB
    retain_video_days: int = 30
    
    # Dashboard Settings
    dashboard_port: int = 8501
    dashboard_host: str = "0.0.0.0"
    enable_webcam: bool = True
    enable_file_upload: bool = True
    
    # Performance Settings
    use_gpu: bool = True
    batch_size: int = 4
    num_workers: int = 2
    
    # File paths
    data_dir: Path = Path("data")
    models_dir: Path = Path("data/models")
    samples_dir: Path = Path("data/samples")
    logs_dir: Path = Path("logs")
    
    @validator('emergency_numbers', 'hospital_emails', 'police_emails', pre=True)
    def parse_list_fields(cls, v):
        """Parse comma-separated strings into lists"""
        if isinstance(v, str):
            return [item.strip() for item in v.split(',') if item.strip()]
        return v
    
    @validator('detection_confidence', 'accident_threshold')
    def validate_probability(cls, v):
        """Validate probability values are between 0 and 1"""
        if not 0 <= v <= 1:
            raise ValueError('Probability must be between 0 and 1')
        return v
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_directories()
        self._load_from_env()
    
    def _ensure_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [
            self.data_dir,
            self.models_dir,
            self.samples_dir,
            self.logs_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _load_from_env(self):
        """Load additional settings from environment variables"""
        # Twilio
        self.twilio_account_sid = os.getenv('TWILIO_ACCOUNT_SID')
        self.twilio_auth_token = os.getenv('TWILIO_AUTH_TOKEN')
        self.twilio_phone_number = os.getenv('TWILIO_PHONE_NUMBER')
        
        # Email
        self.email_username = os.getenv('EMAIL_USERNAME')
        self.email_password = os.getenv('EMAIL_PASSWORD')
        
        # Google Maps
        self.google_maps_api_key = os.getenv('GOOGLE_MAPS_API_KEY')
        
        # Model paths
        if os.getenv('YOLO_MODEL_PATH'):
            self.yolo_model_path = os.getenv('YOLO_MODEL_PATH')
        if os.getenv('LSTM_MODEL_PATH'):
            self.lstm_model_path = os.getenv('LSTM_MODEL_PATH')
        
        # Detection settings
        if os.getenv('DETECTION_CONFIDENCE'):
            self.detection_confidence = float(os.getenv('DETECTION_CONFIDENCE'))
        if os.getenv('ACCIDENT_THRESHOLD'):
            self.accident_threshold = float(os.getenv('ACCIDENT_THRESHOLD'))
        
        # Alert settings
        if os.getenv('ALERT_COOLDOWN'):
            self.alert_cooldown = int(os.getenv('ALERT_COOLDOWN'))
        if os.getenv('EMERGENCY_NUMBERS'):
            self.emergency_numbers = [x.strip() for x in os.getenv('EMERGENCY_NUMBERS').split(',')]
        if os.getenv('HOSPITAL_EMAILS'):
            self.hospital_emails = [x.strip() for x in os.getenv('HOSPITAL_EMAILS').split(',')]
        if os.getenv('POLICE_EMAILS'):
            self.police_emails = [x.strip() for x in os.getenv('POLICE_EMAILS').split(',')]
        
        # System settings
        if os.getenv('DEBUG_MODE'):
            self.debug_mode = os.getenv('DEBUG_MODE').lower() == 'true'
        if os.getenv('LOG_LEVEL'):
            self.log_level = os.getenv('LOG_LEVEL')
        if os.getenv('MAX_VIDEO_SIZE'):
            self.max_video_size = int(os.getenv('MAX_VIDEO_SIZE'))
        if os.getenv('RETAIN_VIDEO_DAYS'):
            self.retain_video_days = int(os.getenv('RETAIN_VIDEO_DAYS'))
        
        # Dashboard settings
        if os.getenv('DASHBOARD_PORT'):
            self.dashboard_port = int(os.getenv('DASHBOARD_PORT'))
        if os.getenv('DASHBOARD_HOST'):
            self.dashboard_host = os.getenv('DASHBOARD_HOST')
        if os.getenv('ENABLE_WEBCAM'):
            self.enable_webcam = os.getenv('ENABLE_WEBCAM').lower() == 'true'
        if os.getenv('ENABLE_FILE_UPLOAD'):
            self.enable_file_upload = os.getenv('ENABLE_FILE_UPLOAD').lower() == 'true'
        
        # Performance settings
        if os.getenv('USE_GPU'):
            self.use_gpu = os.getenv('USE_GPU').lower() == 'true'
        if os.getenv('BATCH_SIZE'):
            self.batch_size = int(os.getenv('BATCH_SIZE'))
        if os.getenv('NUM_WORKERS'):
            self.num_workers = int(os.getenv('NUM_WORKERS'))
    
    def is_system_ready(self) -> bool:
        """Check if the system is ready to run"""
        # Check if essential directories exist
        if not self.data_dir.exists():
            return False
        
        # Check if models directory exists
        if not self.models_dir.exists():
            return False
        
        # Alert services are optional - system can run in demo mode
        return True
    
    def get_model_path(self, model_type: str) -> Path:
        """Get the full path to a model file"""
        if model_type == "yolo":
            return self.models_dir / Path(self.yolo_model_path).name
        elif model_type == "lstm":
            return self.models_dir / Path(self.lstm_model_path).name
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def get_alert_config(self) -> dict:
        """Get alert configuration"""
        return {
            "sms": {
                "enabled": bool(self.twilio_account_sid and self.twilio_auth_token),
                "account_sid": self.twilio_account_sid,
                "auth_token": self.twilio_auth_token,
                "phone_number": self.twilio_phone_number
            },
            "email": {
                "enabled": bool(self.email_username and self.email_password),
                "server": self.smtp_server,
                "port": self.smtp_port,
                "username": self.email_username,
                "password": self.email_password
            },
            "cooldown": self.alert_cooldown,
            "emergency_numbers": self.emergency_numbers,
            "hospital_emails": self.hospital_emails,
            "police_emails": self.police_emails
        }
    
    def get_detection_config(self) -> dict:
        """Get detection configuration"""
        return {
            "confidence": self.detection_confidence,
            "threshold": self.accident_threshold,
            "frame_rate": self.frame_rate,
            "buffer_size": self.buffer_size,
            "use_gpu": self.use_gpu,
            "batch_size": self.batch_size
        }
    
    model_config = {
        "extra": "ignore",
        "env_file": ".env",
        "case_sensitive": False
    }
