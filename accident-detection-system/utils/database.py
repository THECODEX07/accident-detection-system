"""
Database management for the Accident Detection System
"""

import sqlite3
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from loguru import logger

Base = declarative_base()

class Incident(Base):
    """Database model for accident incidents"""
    __tablename__ = 'incidents'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    location = Column(String(255))
    latitude = Column(Float)
    longitude = Column(Float)
    confidence = Column(Float)
    severity = Column(String(50))  # low, medium, high, critical
    video_path = Column(String(500))
    thumbnail_path = Column(String(500))
    description = Column(Text)
    status = Column(String(50), default='detected')  # detected, verified, false_positive
    verified_by = Column(String(100))
    verified_at = Column(DateTime)

class Alert(Base):
    """Database model for emergency alerts"""
    __tablename__ = 'alerts'
    
    id = Column(Integer, primary_key=True)
    incident_id = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow)
    alert_type = Column(String(50))  # sms, email, both
    recipient = Column(String(255))
    message = Column(Text)
    status = Column(String(50), default='sent')  # sent, delivered, failed
    response = Column(Text)

class SystemLog(Base):
    """Database model for system logs"""
    __tablename__ = 'system_logs'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    level = Column(String(20))  # INFO, WARNING, ERROR, CRITICAL
    component = Column(String(100))
    message = Column(Text)
    details = Column(Text)

class DatabaseManager:
    """Manages database operations for the accident detection system"""
    
    def __init__(self, database_url: str = "sqlite:///accidents.db"):
        self.database_url = database_url
        self.engine = create_engine(database_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(bind=self.engine)
        
        logger.info(f"Database initialized: {database_url}")
    
    def get_session(self) -> Session:
        """Get a database session"""
        return self.SessionLocal()
    
    def add_incident(self, 
                    location: str,
                    latitude: float,
                    longitude: float,
                    confidence: float,
                    severity: str = "medium",
                    video_path: str = None,
                    thumbnail_path: str = None,
                    description: str = None) -> int:
        """Add a new incident to the database"""
        try:
            with self.get_session() as session:
                incident = Incident(
                    location=location,
                    latitude=latitude,
                    longitude=longitude,
                    confidence=confidence,
                    severity=severity,
                    video_path=video_path,
                    thumbnail_path=thumbnail_path,
                    description=description
                )
                session.add(incident)
                session.commit()
                session.refresh(incident)
                
                logger.info(f"Incident added: ID {incident.id} at {location}")
                return incident.id
                
        except Exception as e:
            logger.error(f"Error adding incident: {str(e)}")
            raise
    
    def add_alert(self,
                  incident_id: int,
                  alert_type: str,
                  recipient: str,
                  message: str,
                  status: str = "sent",
                  response: str = None) -> int:
        """Add a new alert to the database"""
        try:
            with self.get_session() as session:
                alert = Alert(
                    incident_id=incident_id,
                    alert_type=alert_type,
                    recipient=recipient,
                    message=message,
                    status=status,
                    response=response
                )
                session.add(alert)
                session.commit()
                session.refresh(alert)
                
                logger.info(f"Alert added: ID {alert.id} for incident {incident_id}")
                return alert.id
                
        except Exception as e:
            logger.error(f"Error adding alert: {str(e)}")
            raise
    
    def add_system_log(self,
                      level: str,
                      component: str,
                      message: str,
                      details: str = None) -> int:
        """Add a system log entry"""
        try:
            with self.get_session() as session:
                log = SystemLog(
                    level=level,
                    component=component,
                    message=message,
                    details=details
                )
                session.add(log)
                session.commit()
                session.refresh(log)
                
                return log.id
                
        except Exception as e:
            logger.error(f"Error adding system log: {str(e)}")
            raise
    
    def get_incident(self, incident_id: int) -> Optional[Dict[str, Any]]:
        """Get incident by ID"""
        try:
            with self.get_session() as session:
                incident = session.query(Incident).filter(Incident.id == incident_id).first()
                if incident:
                    return {
                        'id': incident.id,
                        'timestamp': incident.timestamp,
                        'location': incident.location,
                        'latitude': incident.latitude,
                        'longitude': incident.longitude,
                        'confidence': incident.confidence,
                        'severity': incident.severity,
                        'video_path': incident.video_path,
                        'thumbnail_path': incident.thumbnail_path,
                        'description': incident.description,
                        'status': incident.status,
                        'verified_by': incident.verified_by,
                        'verified_at': incident.verified_at
                    }
                return None
                
        except Exception as e:
            logger.error(f"Error getting incident {incident_id}: {str(e)}")
            return None
    
    def get_incidents(self, 
                     limit: int = 100,
                     offset: int = 0,
                     status: str = None,
                     severity: str = None,
                     start_date: datetime = None,
                     end_date: datetime = None) -> List[Dict[str, Any]]:
        """Get incidents with optional filtering"""
        try:
            with self.get_session() as session:
                query = session.query(Incident)
                
                if status:
                    query = query.filter(Incident.status == status)
                if severity:
                    query = query.filter(Incident.severity == severity)
                if start_date:
                    query = query.filter(Incident.timestamp >= start_date)
                if end_date:
                    query = query.filter(Incident.timestamp <= end_date)
                
                incidents = query.order_by(Incident.timestamp.desc()).offset(offset).limit(limit).all()
                
                return [
                    {
                        'id': incident.id,
                        'timestamp': incident.timestamp,
                        'location': incident.location,
                        'latitude': incident.latitude,
                        'longitude': incident.longitude,
                        'confidence': incident.confidence,
                        'severity': incident.severity,
                        'video_path': incident.video_path,
                        'thumbnail_path': incident.thumbnail_path,
                        'description': incident.description,
                        'status': incident.status,
                        'verified_by': incident.verified_by,
                        'verified_at': incident.verified_at
                    }
                    for incident in incidents
                ]
                
        except Exception as e:
            logger.error(f"Error getting incidents: {str(e)}")
            return []
    
    def get_alerts_for_incident(self, incident_id: int) -> List[Dict[str, Any]]:
        """Get all alerts for a specific incident"""
        try:
            with self.get_session() as session:
                alerts = session.query(Alert).filter(Alert.incident_id == incident_id).all()
                
                return [
                    {
                        'id': alert.id,
                        'incident_id': alert.incident_id,
                        'timestamp': alert.timestamp,
                        'alert_type': alert.alert_type,
                        'recipient': alert.recipient,
                        'message': alert.message,
                        'status': alert.status,
                        'response': alert.response
                    }
                    for alert in alerts
                ]
                
        except Exception as e:
            logger.error(f"Error getting alerts for incident {incident_id}: {str(e)}")
            return []
    
    def update_incident_status(self, incident_id: int, status: str, verified_by: str = None) -> bool:
        """Update incident status"""
        try:
            with self.get_session() as session:
                incident = session.query(Incident).filter(Incident.id == incident_id).first()
                if incident:
                    incident.status = status
                    if verified_by:
                        incident.verified_by = verified_by
                        incident.verified_at = datetime.utcnow()
                    session.commit()
                    
                    logger.info(f"Incident {incident_id} status updated to {status}")
                    return True
                return False
                
        except Exception as e:
            logger.error(f"Error updating incident status: {str(e)}")
            return False
    
    def get_total_incidents(self) -> int:
        """Get total number of incidents"""
        try:
            with self.get_session() as session:
                return session.query(Incident).count()
        except Exception as e:
            logger.error(f"Error getting total incidents: {str(e)}")
            return 0
    
    def get_today_incidents(self) -> int:
        """Get number of incidents today"""
        try:
            today = datetime.utcnow().date()
            with self.get_session() as session:
                return session.query(Incident).filter(
                    Incident.timestamp >= today
                ).count()
        except Exception as e:
            logger.error(f"Error getting today's incidents: {str(e)}")
            return 0
    
    def get_total_alerts(self) -> int:
        """Get total number of alerts sent"""
        try:
            with self.get_session() as session:
                return session.query(Alert).count()
        except Exception as e:
            logger.error(f"Error getting total alerts: {str(e)}")
            return 0
    
    def get_incident_statistics(self, days: int = 30) -> Dict[str, Any]:
        """Get incident statistics for the last N days"""
        try:
            start_date = datetime.utcnow() - timedelta(days=days)
            
            with self.get_session() as session:
                # Total incidents
                total = session.query(Incident).filter(
                    Incident.timestamp >= start_date
                ).count()
                
                # Incidents by severity
                severity_counts = {}
                for severity in ['low', 'medium', 'high', 'critical']:
                    count = session.query(Incident).filter(
                        Incident.timestamp >= start_date,
                        Incident.severity == severity
                    ).count()
                    severity_counts[severity] = count
                
                # Incidents by status
                status_counts = {}
                for status in ['detected', 'verified', 'false_positive']:
                    count = session.query(Incident).filter(
                        Incident.timestamp >= start_date,
                        Incident.status == status
                    ).count()
                    status_counts[status] = count
                
                # Daily incidents
                daily_data = []
                for i in range(days):
                    date = datetime.utcnow().date() - timedelta(days=i)
                    count = session.query(Incident).filter(
                        Incident.timestamp >= date,
                        Incident.timestamp < date + timedelta(days=1)
                    ).count()
                    daily_data.append({'date': date.strftime('%Y-%m-%d'), 'count': count})
                
                return {
                    'total_incidents': total,
                    'severity_distribution': severity_counts,
                    'status_distribution': status_counts,
                    'daily_trend': daily_data
                }
                
        except Exception as e:
            logger.error(f"Error getting incident statistics: {str(e)}")
            return {}
    
    def export_incidents_to_csv(self, filepath: str, start_date: datetime = None, end_date: datetime = None) -> bool:
        """Export incidents to CSV file"""
        try:
            incidents = self.get_incidents(limit=10000, start_date=start_date, end_date=end_date)
            
            if incidents:
                df = pd.DataFrame(incidents)
                df.to_csv(filepath, index=False)
                logger.info(f"Incidents exported to {filepath}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error exporting incidents: {str(e)}")
            return False
    
    def cleanup_old_data(self, days: int = 30) -> int:
        """Clean up old system logs and data"""
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            
            with self.get_session() as session:
                # Clean up old system logs
                deleted_logs = session.query(SystemLog).filter(
                    SystemLog.timestamp < cutoff_date
                ).delete()
                
                session.commit()
                
                logger.info(f"Cleaned up {deleted_logs} old system logs")
                return deleted_logs
                
        except Exception as e:
            logger.error(f"Error cleaning up old data: {str(e)}")
            return 0
