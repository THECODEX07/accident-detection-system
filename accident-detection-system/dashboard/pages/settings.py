"""
System Settings Page for Accident Detection Dashboard
"""

import streamlit as st
import json
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime

class SettingsPage:
    """System settings page for configuration management"""
    
    def __init__(self, settings, database):
        self.settings = settings
        self.database = database
    
    def render(self):
        """Render the settings page"""
        st.header("⚙️ System Settings")
        
        # Create tabs for different setting categories
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Detection Settings", 
            "Alert Configuration", 
            "System Configuration",
            "Model Settings",
            "Test & Validation"
        ])
        
        with tab1:
            self._render_detection_settings()
        
        with tab2:
            self._render_alert_settings()
        
        with tab3:
            self._render_system_settings()
        
        with tab4:
            self._render_model_settings()
        
        with tab5:
            self._render_test_settings()
    
    def _render_detection_settings(self):
        """Render detection-related settings"""
        st.subheader("Detection Settings")
        
        # Detection thresholds
        st.write("**Detection Thresholds:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            new_confidence = st.slider(
                "Detection Confidence Threshold",
                min_value=0.1,
                max_value=1.0,
                value=self.settings.detection_confidence,
                step=0.05,
                help="Minimum confidence for object detection"
            )
            
            new_accident_threshold = st.slider(
                "Accident Detection Threshold",
                min_value=0.1,
                max_value=1.0,
                value=self.settings.accident_threshold,
                step=0.05,
                help="Minimum confidence for accident detection"
            )
        
        with col2:
            new_frame_rate = st.number_input(
                "Frame Rate (FPS)",
                min_value=1,
                max_value=60,
                value=self.settings.frame_rate,
                help="Processing frame rate"
            )
            
            new_buffer_size = st.number_input(
                "Buffer Size",
                min_value=10,
                max_value=200,
                value=self.settings.buffer_size,
                help="Number of frames to buffer for analysis"
            )
        
        # Performance settings
        st.write("**Performance Settings:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            use_gpu = st.checkbox(
                "Use GPU Acceleration",
                value=self.settings.use_gpu,
                help="Enable GPU acceleration if available"
            )
            
            batch_size = st.number_input(
                "Batch Size",
                min_value=1,
                max_value=16,
                value=self.settings.batch_size,
                help="Batch size for model inference"
            )
        
        with col2:
            num_workers = st.number_input(
                "Number of Workers",
                min_value=1,
                max_value=8,
                value=self.settings.num_workers,
                help="Number of worker threads"
            )
        
        # Save detection settings
        if st.button("Save Detection Settings"):
            try:
                self.settings.detection_confidence = new_confidence
                self.settings.accident_threshold = new_accident_threshold
                self.settings.frame_rate = new_frame_rate
                self.settings.buffer_size = new_buffer_size
                self.settings.use_gpu = use_gpu
                self.settings.batch_size = batch_size
                self.settings.num_workers = num_workers
                
                st.success("Detection settings saved successfully!")
                
            except Exception as e:
                st.error(f"Error saving detection settings: {str(e)}")
        
        # Current detection configuration
        st.write("**Current Detection Configuration:**")
        detection_config = self.settings.get_detection_config()
        st.json(detection_config)
    
    def _render_alert_settings(self):
        """Render alert-related settings"""
        st.subheader("Alert Configuration")
        
        # SMS Settings
        st.write("**SMS Alert Settings:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            twilio_sid = st.text_input(
                "Twilio Account SID",
                value=self.settings.twilio_account_sid or "",
                type="password",
                help="Your Twilio Account SID"
            )
            
            twilio_token = st.text_input(
                "Twilio Auth Token",
                value=self.settings.twilio_auth_token or "",
                type="password",
                help="Your Twilio Auth Token"
            )
        
        with col2:
            twilio_number = st.text_input(
                "Twilio Phone Number",
                value=self.settings.twilio_phone_number or "",
                help="Your Twilio phone number (e.g., +1234567890)"
            )
        
        # Email Settings
        st.write("**Email Alert Settings:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            smtp_server = st.text_input(
                "SMTP Server",
                value=self.settings.smtp_server,
                help="SMTP server address"
            )
            
            smtp_port = st.number_input(
                "SMTP Port",
                min_value=1,
                max_value=65535,
                value=self.settings.smtp_port,
                help="SMTP server port"
            )
        
        with col2:
            email_username = st.text_input(
                "Email Username",
                value=self.settings.email_username or "",
                help="Email username/address"
            )
            
            email_password = st.text_input(
                "Email Password",
                value=self.settings.email_password or "",
                type="password",
                help="Email password or app password"
            )
        
        # Alert recipients
        st.write("**Alert Recipients:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            emergency_numbers = st.text_area(
                "Emergency Phone Numbers",
                value=", ".join(self.settings.emergency_numbers),
                help="Comma-separated list of emergency phone numbers"
            )
            
            hospital_emails = st.text_area(
                "Hospital Email Addresses",
                value=", ".join(self.settings.hospital_emails),
                help="Comma-separated list of hospital email addresses"
            )
        
        with col2:
            police_emails = st.text_area(
                "Police Email Addresses",
                value=", ".join(self.settings.police_emails),
                help="Comma-separated list of police email addresses"
            )
            
            alert_cooldown = st.number_input(
                "Alert Cooldown (seconds)",
                min_value=60,
                max_value=3600,
                value=self.settings.alert_cooldown,
                help="Minimum time between alerts for same location"
            )
        
        # Save alert settings
        if st.button("Save Alert Settings"):
            try:
                # Update SMS settings
                self.settings.twilio_account_sid = twilio_sid if twilio_sid else None
                self.settings.twilio_auth_token = twilio_token if twilio_token else None
                self.settings.twilio_phone_number = twilio_number if twilio_number else None
                
                # Update email settings
                self.settings.smtp_server = smtp_server
                self.settings.smtp_port = smtp_port
                self.settings.email_username = email_username if email_username else None
                self.settings.email_password = email_password if email_password else None
                
                # Update recipients
                self.settings.emergency_numbers = [x.strip() for x in emergency_numbers.split(',') if x.strip()]
                self.settings.hospital_emails = [x.strip() for x in hospital_emails.split(',') if x.strip()]
                self.settings.police_emails = [x.strip() for x in police_emails.split(',') if x.strip()]
                self.settings.alert_cooldown = alert_cooldown
                
                st.success("Alert settings saved successfully!")
                
            except Exception as e:
                st.error(f"Error saving alert settings: {str(e)}")
        
        # Test alert functionality
        st.write("**Test Alert System:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_phone = st.text_input("Test Phone Number", help="Phone number to test SMS alerts")
            if st.button("Test SMS Alert") and test_phone:
                self._test_sms_alert(test_phone)
        
        with col2:
            test_email = st.text_input("Test Email", help="Email address to test email alerts")
            if st.button("Test Email Alert") and test_email:
                self._test_email_alert(test_email)
        
        # Current alert configuration
        st.write("**Current Alert Configuration:**")
        alert_config = self.settings.get_alert_config()
        st.json(alert_config)
    
    def _render_system_settings(self):
        """Render system-related settings"""
        st.subheader("System Configuration")
        
        # Database settings
        st.write("**Database Settings:**")
        
        database_url = st.text_input(
            "Database URL",
            value=self.settings.database_url,
            help="Database connection string"
        )
        
        # File management
        st.write("**File Management:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            max_video_size = st.number_input(
                "Max Video Size (MB)",
                min_value=10,
                max_value=1000,
                value=self.settings.max_video_size,
                help="Maximum video file size for upload"
            )
            
            retain_video_days = st.number_input(
                "Retain Videos (days)",
                min_value=1,
                max_value=365,
                value=self.settings.retain_video_days,
                help="Number of days to retain video files"
            )
        
        with col2:
            # Dashboard settings
            dashboard_port = st.number_input(
                "Dashboard Port",
                min_value=1024,
                max_value=65535,
                value=self.settings.dashboard_port,
                help="Port for the web dashboard"
            )
            
            dashboard_host = st.text_input(
                "Dashboard Host",
                value=self.settings.dashboard_host,
                help="Host address for the dashboard"
            )
        
        # Feature toggles
        st.write("**Feature Toggles:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            enable_webcam = st.checkbox(
                "Enable Webcam",
                value=self.settings.enable_webcam,
                help="Enable webcam input"
            )
            
            enable_file_upload = st.checkbox(
                "Enable File Upload",
                value=self.settings.enable_file_upload,
                help="Enable video file upload"
            )
        
        with col2:
            debug_mode = st.checkbox(
                "Debug Mode",
                value=self.settings.debug_mode,
                help="Enable debug logging"
            )
        
        # Logging
        st.write("**Logging Settings:**")
        
        log_level = st.selectbox(
            "Log Level",
            ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            index=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"].index(self.settings.log_level)
        )
        
        # Save system settings
        if st.button("Save System Settings"):
            try:
                self.settings.database_url = database_url
                self.settings.max_video_size = max_video_size
                self.settings.retain_video_days = retain_video_days
                self.settings.dashboard_port = dashboard_port
                self.settings.dashboard_host = dashboard_host
                self.settings.enable_webcam = enable_webcam
                self.settings.enable_file_upload = enable_file_upload
                self.settings.debug_mode = debug_mode
                self.settings.log_level = log_level
                
                st.success("System settings saved successfully!")
                
            except Exception as e:
                st.error(f"Error saving system settings: {str(e)}")
        
        # System information
        st.write("**System Information:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Environment", self.settings.environment)
            st.metric("Debug Mode", "Enabled" if self.settings.debug_mode else "Disabled")
            st.metric("Log Level", self.settings.log_level)
        
        with col2:
            st.metric("Database", "SQLite" if "sqlite" in self.settings.database_url else "Other")
            st.metric("GPU Available", "Yes" if self.settings.use_gpu else "No")
            st.metric("System Ready", "Yes" if self.settings.is_system_ready() else "No")
    
    def _render_model_settings(self):
        """Render model-related settings"""
        st.subheader("Model Configuration")
        
        # Model paths
        st.write("**Model Paths:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            yolo_model_path = st.text_input(
                "YOLO Model Path",
                value=self.settings.yolo_model_path,
                help="Path to YOLO model weights"
            )
            
            lstm_model_path = st.text_input(
                "LSTM Model Path",
                value=self.settings.lstm_model_path,
                help="Path to LSTM model weights"
            )
        
        with col2:
            # Model download section
            st.write("**Download Models:**")
            
            if st.button("Download YOLOv8 Model"):
                self._download_yolo_model()
            
            if st.button("Download Sample LSTM Model"):
                self._download_lstm_model()
        
        # Model information
        st.write("**Model Information:**")
        
        # Check if models exist
        yolo_exists = Path(self.settings.get_model_path("yolo")).exists()
        lstm_exists = Path(self.settings.get_model_path("lstm")).exists()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("YOLO Model", "Available" if yolo_exists else "Missing")
            if yolo_exists:
                yolo_size = Path(self.settings.get_model_path("yolo")).stat().st_size / (1024 * 1024)
                st.metric("YOLO Size", f"{yolo_size:.1f} MB")
        
        with col2:
            st.metric("LSTM Model", "Available" if lstm_exists else "Missing")
            if lstm_exists:
                lstm_size = Path(self.settings.get_model_path("lstm")).stat().st_size / (1024 * 1024)
                st.metric("LSTM Size", f"{lstm_size:.1f} MB")
        
        # Save model settings
        if st.button("Save Model Settings"):
            try:
                self.settings.yolo_model_path = yolo_model_path
                self.settings.lstm_model_path = lstm_model_path
                
                st.success("Model settings saved successfully!")
                
            except Exception as e:
                st.error(f"Error saving model settings: {str(e)}")
        
        # Model validation
        st.write("**Model Validation:**")
        
        if st.button("Validate Models"):
            self._validate_models()
    
    def _render_test_settings(self):
        """Render test and validation settings"""
        st.subheader("Test & Validation")
        
        # System health check
        st.write("**System Health Check:**")
        
        if st.button("Run Health Check"):
            self._run_health_check()
        
        # Performance test
        st.write("**Performance Test:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_duration = st.number_input(
                "Test Duration (seconds)",
                min_value=10,
                max_value=300,
                value=60,
                help="Duration of performance test"
            )
        
        with col2:
            if st.button("Run Performance Test"):
                self._run_performance_test(test_duration)
        
        # Database maintenance
        st.write("**Database Maintenance:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Clean Old Data"):
                self._clean_old_data()
        
        with col2:
            if st.button("Export Database"):
                self._export_database()
        
        # System reset
        st.write("**System Reset:**")
        
        if st.button("Reset All Settings", type="secondary"):
            if st.checkbox("I understand this will reset all settings to defaults"):
                self._reset_all_settings()
    
    def _test_sms_alert(self, phone_number: str):
        """Test SMS alert functionality"""
        try:
            from utils.alert_system import AlertSystem
            
            alert_config = self.settings.get_alert_config()
            alert_system = AlertSystem(alert_config)
            
            result = alert_system.test_sms_alert(phone_number)
            
            if result['success']:
                st.success("SMS test alert sent successfully!")
            else:
                st.error(f"SMS test failed: {result['response']}")
                
        except Exception as e:
            st.error(f"Error testing SMS alert: {str(e)}")
    
    def _test_email_alert(self, email: str):
        """Test email alert functionality"""
        try:
            from utils.alert_system import AlertSystem
            
            alert_config = self.settings.get_alert_config()
            alert_system = AlertSystem(alert_config)
            
            result = alert_system.test_email_alert(email)
            
            if result['success']:
                st.success("Email test alert sent successfully!")
            else:
                st.error(f"Email test failed: {result['response']}")
                
        except Exception as e:
            st.error(f"Error testing email alert: {str(e)}")
    
    def _download_yolo_model(self):
        """Download YOLO model"""
        try:
            from ultralytics import YOLO
            
            st.info("Downloading YOLOv8 model...")
            
            # Download YOLOv8n model
            model = YOLO('yolov8n.pt')
            
            # Save to models directory
            model_path = self.settings.get_model_path("yolo")
            model.save(model_path)
            
            st.success(f"YOLO model downloaded to {model_path}")
            
        except Exception as e:
            st.error(f"Error downloading YOLO model: {str(e)}")
    
    def _download_lstm_model(self):
        """Download sample LSTM model"""
        try:
            st.info("Creating sample LSTM model...")
            
            # Create a simple LSTM model for demonstration
            from models.lstm_detector import AccidentLSTM
            import torch
            
            model = AccidentLSTM()
            
            # Save model
            model_path = self.settings.get_model_path("lstm")
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_size': 64,
                'hidden_size': 128,
                'num_layers': 2
            }, model_path)
            
            st.success(f"Sample LSTM model created at {model_path}")
            
        except Exception as e:
            st.error(f"Error creating LSTM model: {str(e)}")
    
    def _validate_models(self):
        """Validate model files"""
        try:
            st.info("Validating models...")
            
            results = {}
            
            # Check YOLO model
            yolo_path = self.settings.get_model_path("yolo")
            if Path(yolo_path).exists():
                try:
                    from ultralytics import YOLO
                    model = YOLO(yolo_path)
                    results['yolo'] = "Valid"
                except Exception as e:
                    results['yolo'] = f"Invalid: {str(e)}"
            else:
                results['yolo'] = "Missing"
            
            # Check LSTM model
            lstm_path = self.settings.get_model_path("lstm")
            if Path(lstm_path).exists():
                try:
                    import torch
                    checkpoint = torch.load(lstm_path, map_location='cpu')
                    results['lstm'] = "Valid"
                except Exception as e:
                    results['lstm'] = f"Invalid: {str(e)}"
            else:
                results['lstm'] = "Missing"
            
            # Display results
            st.write("**Validation Results:**")
            for model, status in results.items():
                if status == "Valid":
                    st.success(f"{model.upper()}: {status}")
                elif status == "Missing":
                    st.warning(f"{model.upper()}: {status}")
                else:
                    st.error(f"{model.upper()}: {status}")
                    
        except Exception as e:
            st.error(f"Error validating models: {str(e)}")
    
    def _run_health_check(self):
        """Run system health check"""
        try:
            st.info("Running health check...")
            
            checks = {}
            
            # Check database
            try:
                total_incidents = self.database.get_total_incidents()
                checks['database'] = "Healthy"
            except Exception as e:
                checks['database'] = f"Error: {str(e)}"
            
            # Check models directory
            if self.settings.models_dir.exists():
                checks['models_directory'] = "Healthy"
            else:
                checks['models_directory'] = "Missing"
            
            # Check alert system
            alert_config = self.settings.get_alert_config()
            if alert_config['sms']['enabled'] or alert_config['email']['enabled']:
                checks['alert_system'] = "Configured"
            else:
                checks['alert_system'] = "Not configured"
            
            # Check system readiness
            if self.settings.is_system_ready():
                checks['system_ready'] = "Ready"
            else:
                checks['system_ready'] = "Not ready"
            
            # Display results
            st.write("**Health Check Results:**")
            for component, status in checks.items():
                if "Error" in status or "Missing" in status or "Not" in status:
                    st.error(f"{component.replace('_', ' ').title()}: {status}")
                else:
                    st.success(f"{component.replace('_', ' ').title()}: {status}")
                    
        except Exception as e:
            st.error(f"Error running health check: {str(e)}")
    
    def _run_performance_test(self, duration: int):
        """Run performance test"""
        try:
            st.info(f"Running performance test for {duration} seconds...")
            
            # This would run an actual performance test
            # For now, just show a placeholder
            st.warning("Performance test functionality not implemented yet")
            
        except Exception as e:
            st.error(f"Error running performance test: {str(e)}")
    
    def _clean_old_data(self):
        """Clean old data"""
        try:
            st.info("Cleaning old data...")
            
            deleted_count = self.database.cleanup_old_data(days=30)
            
            st.success(f"Cleaned up {deleted_count} old log entries")
            
        except Exception as e:
            st.error(f"Error cleaning old data: {str(e)}")
    
    def _export_database(self):
        """Export database"""
        try:
            st.info("Exporting database...")
            
            # Export incidents
            incidents = self.database.get_incidents(limit=10000)
            
            if incidents:
                # Create export data
                export_data = {
                    'incidents': incidents,
                    'export_timestamp': str(datetime.now()),
                    'total_incidents': len(incidents)
                }
                
                # Convert to JSON
                json_data = json.dumps(export_data, indent=2, default=str)
                
                # Download button
                st.download_button(
                    label="Download Database Export",
                    data=json_data,
                    file_name=f"database_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
                
                st.success(f"Database export ready ({len(incidents)} incidents)")
            else:
                st.warning("No data to export")
                
        except Exception as e:
            st.error(f"Error exporting database: {str(e)}")
    
    def _reset_all_settings(self):
        """Reset all settings to defaults"""
        try:
            st.warning("Resetting all settings to defaults...")
            
            # Reset to default values
            self.settings.detection_confidence = 0.5
            self.settings.accident_threshold = 0.7
            self.settings.frame_rate = 30
            self.settings.buffer_size = 60
            self.settings.use_gpu = True
            self.settings.batch_size = 4
            self.settings.num_workers = 2
            
            # Clear sensitive data
            self.settings.twilio_account_sid = None
            self.settings.twilio_auth_token = None
            self.settings.twilio_phone_number = None
            self.settings.email_username = None
            self.settings.email_password = None
            
            st.success("All settings reset to defaults!")
            
        except Exception as e:
            st.error(f"Error resetting settings: {str(e)}")
