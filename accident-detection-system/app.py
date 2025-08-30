#!/usr/bin/env python3
"""
AI-based Accident Detection & Emergency Alert System
Main Streamlit Application
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config.settings import Settings
from utils.database import DatabaseManager
from dashboard.pages.live_detection import LiveDetectionPage
from dashboard.pages.history import HistoryPage
from dashboard.pages.settings import SettingsPage

# Configure Streamlit page
st.set_page_config(
    page_title="Accident Detection System",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize settings
@st.cache_resource
def get_settings():
    return Settings()

# Initialize database
@st.cache_resource
def get_database():
    return DatabaseManager()

def main():
    """Main application function"""
    
    # Load settings and database
    settings = get_settings()
    db = get_database()
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #ff4b4b;
        text-align: center;
        margin-bottom: 2rem;
    }
    .status-indicator {
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .status-active {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .status-inactive {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🚨 Accident Detection System</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    
    # System status
    st.sidebar.markdown("### System Status")
    if settings.is_system_ready():
        st.sidebar.markdown(
            '<div class="status-indicator status-active">🟢 System Active</div>',
            unsafe_allow_html=True
        )
    else:
        st.sidebar.markdown(
            '<div class="status-indicator status-inactive">🔴 System Inactive</div>',
            unsafe_allow_html=True
        )
    
    # Navigation menu
    page = st.sidebar.selectbox(
        "Select Page",
        ["Live Detection", "Incident History", "System Settings"]
    )
    
    # Display selected page
    if page == "Live Detection":
        LiveDetectionPage(settings, db).render()
    elif page == "Incident History":
        HistoryPage(settings, db).render()
    elif page == "System Settings":
        SettingsPage(settings, db).render()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Stats")
    
    # Get quick statistics
    try:
        total_incidents = db.get_total_incidents()
        today_incidents = db.get_today_incidents()
        alerts_sent = db.get_total_alerts()
        
        st.sidebar.metric("Total Incidents", total_incidents)
        st.sidebar.metric("Today's Incidents", today_incidents)
        st.sidebar.metric("Alerts Sent", alerts_sent)
        
    except Exception as e:
        st.sidebar.error(f"Error loading stats: {str(e)}")
    
    # Version info
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Version:** 1.0.0")
    st.sidebar.markdown(f"**Environment:** {settings.environment}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        st.exception(e)
