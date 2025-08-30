"""
Alert system for emergency notifications
"""

import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import json
from loguru import logger

try:
    from twilio.rest import Client
    from twilio.base.exceptions import TwilioException
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    logger.warning("Twilio not available. SMS alerts will be disabled.")

class AlertSystem:
    """Manages emergency alerts via SMS and email"""
    
    def __init__(self, config: Dict[str, any]):
        self.config = config
        self.sms_config = config.get('sms', {})
        self.email_config = config.get('email', {})
        self.cooldown = config.get('cooldown', 300)  # 5 minutes
        self.emergency_numbers = config.get('emergency_numbers', [])
        self.hospital_emails = config.get('hospital_emails', [])
        self.police_emails = config.get('police_emails', [])
        
        # Initialize Twilio client if available
        self.twilio_client = None
        if TWILIO_AVAILABLE and self.sms_config.get('enabled'):
            try:
                self.twilio_client = Client(
                    self.sms_config['account_sid'],
                    self.sms_config['auth_token']
                )
                logger.info("Twilio client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Twilio client: {str(e)}")
                self.sms_config['enabled'] = False
        
        # Track recent alerts to prevent spam
        self.recent_alerts = {}
    
    def send_emergency_alert(self,
                           incident_id: int,
                           location: str,
                           severity: str,
                           confidence: float,
                           latitude: float = None,
                           longitude: float = None,
                           description: str = None) -> Dict[str, any]:
        """
        Send emergency alert for an incident
        
        Returns:
            Dict with alert results for SMS and email
        """
        try:
            # Check cooldown
            if self._is_in_cooldown(location):
                logger.info(f"Alert for {location} is in cooldown period")
                return {
                    'sms_sent': False,
                    'email_sent': False,
                    'reason': 'cooldown'
                }
            
            # Prepare alert message
            message = self._prepare_alert_message(
                incident_id, location, severity, confidence, 
                latitude, longitude, description
            )
            
            results = {
                'sms_sent': False,
                'email_sent': False,
                'sms_response': None,
                'email_response': None
            }
            
            # Send SMS alerts
            if self.sms_config.get('enabled'):
                sms_result = self._send_sms_alert(message, location)
                results['sms_sent'] = sms_result['success']
                results['sms_response'] = sms_result['response']
            
            # Send email alerts
            if self.email_config.get('enabled'):
                email_result = self._send_email_alert(message, location, severity)
                results['email_sent'] = email_result['success']
                results['email_response'] = email_result['response']
            
            # Update cooldown
            self._update_cooldown(location)
            
            logger.info(f"Emergency alert sent for incident {incident_id}: {results}")
            return results
            
        except Exception as e:
            logger.error(f"Error sending emergency alert: {str(e)}")
            return {
                'sms_sent': False,
                'email_sent': False,
                'error': str(e)
            }
    
    def _prepare_alert_message(self,
                              incident_id: int,
                              location: str,
                              severity: str,
                              confidence: float,
                              latitude: float = None,
                              longitude: float = None,
                              description: str = None) -> str:
        """Prepare the alert message"""
        
        # Base message
        message = f"🚨 EMERGENCY ALERT 🚨\n\n"
        message += f"Accident detected at: {location}\n"
        message += f"Incident ID: {incident_id}\n"
        message += f"Severity: {severity.upper()}\n"
        message += f"Confidence: {confidence:.1%}\n"
        message += f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        
        # Add coordinates if available
        if latitude and longitude:
            message += f"Coordinates: {latitude:.6f}, {longitude:.6f}\n"
            # Add Google Maps link
            maps_url = f"https://maps.google.com/?q={latitude},{longitude}"
            message += f"Map: {maps_url}\n"
        
        # Add description if available
        if description:
            message += f"Details: {description}\n"
        
        message += f"\nPlease respond immediately!"
        
        return message
    
    def _send_sms_alert(self, message: str, location: str) -> Dict[str, any]:
        """Send SMS alert via Twilio"""
        if not self.twilio_client:
            return {'success': False, 'response': 'Twilio client not available'}
        
        try:
            # Send to emergency numbers
            results = []
            for number in self.emergency_numbers:
                try:
                    # Format phone number
                    formatted_number = self._format_phone_number(number)
                    
                    # Send SMS
                    message_obj = self.twilio_client.messages.create(
                        body=message,
                        from_=self.sms_config['phone_number'],
                        to=formatted_number
                    )
                    
                    results.append({
                        'number': formatted_number,
                        'status': message_obj.status,
                        'sid': message_obj.sid
                    })
                    
                    logger.info(f"SMS sent to {formatted_number}: {message_obj.status}")
                    
                except TwilioException as e:
                    logger.error(f"Failed to send SMS to {number}: {str(e)}")
                    results.append({
                        'number': number,
                        'status': 'failed',
                        'error': str(e)
                    })
            
            return {
                'success': any(r['status'] == 'queued' for r in results),
                'response': results
            }
            
        except Exception as e:
            logger.error(f"Error sending SMS alerts: {str(e)}")
            return {'success': False, 'response': str(e)}
    
    def _send_email_alert(self, message: str, location: str, severity: str) -> Dict[str, any]:
        """Send email alert via SMTP"""
        if not self.email_config.get('enabled'):
            return {'success': False, 'response': 'Email alerts not configured'}
        
        try:
            # Create email message
            email_msg = MIMEMultipart()
            email_msg['From'] = self.email_config['username']
            email_msg['Subject'] = f"EMERGENCY: Accident Detected at {location}"
            
            # Add text content
            text_content = message.replace('\n', '<br>')
            html_content = f"""
            <html>
            <body>
                <h2 style="color: red;">🚨 EMERGENCY ALERT 🚨</h2>
                <p><strong>Accident detected at:</strong> {location}</p>
                <p><strong>Severity:</strong> {severity.upper()}</p>
                <p><strong>Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <hr>
                <p>{text_content}</p>
                <hr>
                <p><em>This is an automated alert from the Accident Detection System.</em></p>
            </body>
            </html>
            """
            
            email_msg.attach(MIMEText(html_content, 'html'))
            
            # Send to hospital emails
            hospital_results = []
            for email in self.hospital_emails:
                try:
                    email_msg['To'] = email
                    self._send_single_email(email_msg)
                    hospital_results.append({
                        'email': email,
                        'status': 'sent'
                    })
                except Exception as e:
                    logger.error(f"Failed to send email to {email}: {str(e)}")
                    hospital_results.append({
                        'email': email,
                        'status': 'failed',
                        'error': str(e)
                    })
            
            # Send to police emails
            police_results = []
            for email in self.police_emails:
                try:
                    email_msg['To'] = email
                    self._send_single_email(email_msg)
                    police_results.append({
                        'email': email,
                        'status': 'sent'
                    })
                except Exception as e:
                    logger.error(f"Failed to send email to {email}: {str(e)}")
                    police_results.append({
                        'email': email,
                        'status': 'failed',
                        'error': str(e)
                    })
            
            all_results = hospital_results + police_results
            success = any(r['status'] == 'sent' for r in all_results)
            
            return {
                'success': success,
                'response': {
                    'hospitals': hospital_results,
                    'police': police_results
                }
            }
            
        except Exception as e:
            logger.error(f"Error sending email alerts: {str(e)}")
            return {'success': False, 'response': str(e)}
    
    def _send_single_email(self, email_msg: MIMEMultipart):
        """Send a single email"""
        context = ssl.create_default_context()
        
        with smtplib.SMTP(self.email_config['server'], self.email_config['port']) as server:
            server.starttls(context=context)
            server.login(self.email_config['username'], self.email_config['password'])
            server.send_message(email_msg)
    
    def _format_phone_number(self, number: str) -> str:
        """Format phone number for Twilio"""
        # Remove any non-digit characters
        digits = ''.join(filter(str.isdigit, number))
        
        # Add country code if not present
        if len(digits) == 10:
            return f"+1{digits}"  # Assume US
        elif len(digits) == 11 and digits.startswith('1'):
            return f"+{digits}"
        elif len(digits) > 11:
            return f"+{digits}"
        else:
            return number  # Return as-is if can't format
    
    def _is_in_cooldown(self, location: str) -> bool:
        """Check if location is in cooldown period"""
        if location not in self.recent_alerts:
            return False
        
        last_alert_time = self.recent_alerts[location]
        time_since_last = datetime.now() - last_alert_time
        
        return time_since_last.total_seconds() < self.cooldown
    
    def _update_cooldown(self, location: str):
        """Update cooldown for location"""
        self.recent_alerts[location] = datetime.now()
        
        # Clean up old entries
        cutoff_time = datetime.now() - timedelta(hours=1)
        self.recent_alerts = {
            loc: time for loc, time in self.recent_alerts.items()
            if time > cutoff_time
        }
    
    def test_sms_alert(self, test_number: str) -> Dict[str, any]:
        """Test SMS alert functionality"""
        if not self.sms_config.get('enabled'):
            return {'success': False, 'response': 'SMS alerts not configured'}
        
        test_message = "🧪 TEST ALERT: This is a test message from the Accident Detection System."
        
        try:
            formatted_number = self._format_phone_number(test_number)
            message_obj = self.twilio_client.messages.create(
                body=test_message,
                from_=self.sms_config['phone_number'],
                to=formatted_number
            )
            
            return {
                'success': True,
                'response': {
                    'status': message_obj.status,
                    'sid': message_obj.sid
                }
            }
            
        except Exception as e:
            logger.error(f"Test SMS failed: {str(e)}")
            return {'success': False, 'response': str(e)}
    
    def test_email_alert(self, test_email: str) -> Dict[str, any]:
        """Test email alert functionality"""
        if not self.email_config.get('enabled'):
            return {'success': False, 'response': 'Email alerts not configured'}
        
        test_message = "🧪 TEST ALERT: This is a test message from the Accident Detection System."
        
        try:
            email_msg = MIMEMultipart()
            email_msg['From'] = self.email_config['username']
            email_msg['To'] = test_email
            email_msg['Subject'] = "TEST: Accident Detection System"
            
            html_content = f"""
            <html>
            <body>
                <h2>🧪 Test Alert</h2>
                <p>This is a test message from the Accident Detection System.</p>
                <p>Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <hr>
                <p><em>If you received this, email alerts are working correctly.</em></p>
            </body>
            </html>
            """
            
            email_msg.attach(MIMEText(html_content, 'html'))
            
            self._send_single_email(email_msg)
            
            return {
                'success': True,
                'response': 'Test email sent successfully'
            }
            
        except Exception as e:
            logger.error(f"Test email failed: {str(e)}")
            return {'success': False, 'response': str(e)}
    
    def get_alert_status(self) -> Dict[str, any]:
        """Get current alert system status"""
        return {
            'sms_enabled': self.sms_config.get('enabled', False),
            'email_enabled': self.email_config.get('enabled', False),
            'cooldown_period': self.cooldown,
            'emergency_numbers': self.emergency_numbers,
            'hospital_emails': self.hospital_emails,
            'police_emails': self.police_emails,
            'recent_alerts_count': len(self.recent_alerts)
        }
