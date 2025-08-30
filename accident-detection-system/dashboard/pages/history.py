"""
Incident History Page for Accident Detection Dashboard
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json
from pathlib import Path

class HistoryPage:
    """Incident history page for viewing past accidents and incidents"""
    
    def __init__(self, settings, database):
        self.settings = settings
        self.database = database
    
    def render(self):
        """Render the incident history page"""
        st.header("📊 Incident History")
        
        # Filters
        self._render_filters()
        
        # Statistics overview
        self._render_statistics()
        
        # Incident list
        self._render_incident_list()
        
        # Charts and analytics
        self._render_analytics()
        
        # Export functionality
        self._render_export()
    
    def _render_filters(self):
        """Render filter controls"""
        st.subheader("Filters")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # Date range filter
            date_range = st.selectbox(
                "Date Range",
                ["Last 24 hours", "Last 7 days", "Last 30 days", "Last 90 days", "All time"],
                index=2
            )
            
            # Calculate date range
            if date_range == "Last 24 hours":
                start_date = datetime.now() - timedelta(days=1)
                end_date = datetime.now()
            elif date_range == "Last 7 days":
                start_date = datetime.now() - timedelta(days=7)
                end_date = datetime.now()
            elif date_range == "Last 30 days":
                start_date = datetime.now() - timedelta(days=30)
                end_date = datetime.now()
            elif date_range == "Last 90 days":
                start_date = datetime.now() - timedelta(days=90)
                end_date = datetime.now()
            else:  # All time
                start_date = None
                end_date = None
        
        with col2:
            # Status filter
            status_filter = st.selectbox(
                "Status",
                ["All", "detected", "verified", "false_positive"],
                index=0
            )
            
            if status_filter == "All":
                status_filter = None
        
        with col3:
            # Severity filter
            severity_filter = st.selectbox(
                "Severity",
                ["All", "low", "medium", "high", "critical"],
                index=0
            )
            
            if severity_filter == "All":
                severity_filter = None
        
        with col4:
            # Confidence threshold
            min_confidence = st.slider(
                "Min Confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1
            )
        
        # Store filters
        self.filters = {
            'start_date': start_date,
            'end_date': end_date,
            'status': status_filter,
            'severity': severity_filter,
            'min_confidence': min_confidence
        }
    
    def _render_statistics(self):
        """Render statistics overview"""
        st.subheader("Statistics Overview")
        
        try:
            # Get incident statistics
            stats = self.database.get_incident_statistics(days=30)
            
            if not stats:
                st.info("No incident data available")
                return
            
            # Create metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Total Incidents",
                    stats.get('total_incidents', 0),
                    delta=None
                )
            
            with col2:
                # Calculate trend
                daily_data = stats.get('daily_trend', [])
                if len(daily_data) >= 2:
                    recent = sum(d['count'] for d in daily_data[-7:])  # Last 7 days
                    previous = sum(d['count'] for d in daily_data[-14:-7])  # Previous 7 days
                    delta = recent - previous
                else:
                    delta = 0
                
                st.metric(
                    "Last 7 Days",
                    recent if 'daily_data' in locals() else 0,
                    delta=delta
                )
            
            with col3:
                # Most common severity
                severity_dist = stats.get('severity_distribution', {})
                if severity_dist:
                    most_common = max(severity_dist.items(), key=lambda x: x[1])
                    st.metric(
                        "Most Common Severity",
                        most_common[0].title(),
                        delta=None
                    )
                else:
                    st.metric("Most Common Severity", "N/A")
            
            with col4:
                # Average confidence
                incidents = self.database.get_incidents(limit=1000, **self.filters)
                if incidents:
                    avg_confidence = sum(i['confidence'] for i in incidents) / len(incidents)
                    st.metric(
                        "Avg Confidence",
                        f"{avg_confidence:.1%}",
                        delta=None
                    )
                else:
                    st.metric("Avg Confidence", "N/A")
            
        except Exception as e:
            st.error(f"Error loading statistics: {str(e)}")
    
    def _render_incident_list(self):
        """Render incident list"""
        st.subheader("Incident List")
        
        try:
            # Get incidents with filters
            incidents = self.database.get_incidents(limit=100, **self.filters)
            
            if not incidents:
                st.info("No incidents found matching the current filters")
                return
            
            # Create DataFrame
            df = pd.DataFrame(incidents)
            
            # Format timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['timestamp'].dt.date
            df['time'] = df['timestamp'].dt.time
            
            # Format confidence as percentage
            df['confidence_pct'] = df['confidence'].apply(lambda x: f"{x:.1%}")
            
            # Display incidents
            for _, incident in df.iterrows():
                self._render_incident_card(incident)
                
        except Exception as e:
            st.error(f"Error loading incidents: {str(e)}")
    
    def _render_incident_card(self, incident: pd.Series):
        """Render individual incident card"""
        # Create expandable card
        with st.expander(f"Incident #{incident['id']} - {incident['date']} {incident['time']}"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Location:** {incident['location']}")
                st.write(f"**Severity:** {incident['severity'].title()}")
                st.write(f"**Status:** {incident['status'].replace('_', ' ').title()}")
                st.write(f"**Confidence:** {incident['confidence_pct']}")
                
                if incident['description']:
                    st.write(f"**Description:** {incident['description']}")
                
                if incident['verified_by']:
                    st.write(f"**Verified by:** {incident['verified_by']}")
                    st.write(f"**Verified at:** {incident['verified_at']}")
            
            with col2:
                # Severity indicator
                severity_colors = {
                    'low': '🟢',
                    'medium': '🟡',
                    'high': '🟠',
                    'critical': '🔴'
                }
                severity_icon = severity_colors.get(incident['severity'], '⚪')
                st.write(f"{severity_icon} **{incident['severity'].title()}**")
                
                # Status indicator
                status_colors = {
                    'detected': '🔵',
                    'verified': '✅',
                    'false_positive': '❌'
                }
                status_icon = status_colors.get(incident['status'], '⚪')
                st.write(f"{status_icon} **{incident['status'].replace('_', ' ').title()}**")
                
                # Actions
                if st.button(f"View Details", key=f"details_{incident['id']}"):
                    self._show_incident_details(incident)
                
                if st.button(f"Update Status", key=f"update_{incident['id']}"):
                    self._update_incident_status(incident)
            
            # Show thumbnail if available
            if incident['thumbnail_path'] and Path(incident['thumbnail_path']).exists():
                st.image(incident['thumbnail_path'], caption="Incident Frame", use_column_width=True)
    
    def _show_incident_details(self, incident: pd.Series):
        """Show detailed incident information"""
        st.subheader(f"Incident #{incident['id']} Details")
        
        # Basic information
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Basic Information:**")
            st.write(f"- **ID:** {incident['id']}")
            st.write(f"- **Timestamp:** {incident['timestamp']}")
            st.write(f"- **Location:** {incident['location']}")
            st.write(f"- **Coordinates:** {incident['latitude']:.6f}, {incident['longitude']:.6f}")
        
        with col2:
            st.write("**Detection Information:**")
            st.write(f"- **Confidence:** {incident['confidence_pct']}")
            st.write(f"- **Severity:** {incident['severity'].title()}")
            st.write(f"- **Status:** {incident['status'].replace('_', ' ').title()}")
            st.write(f"- **Description:** {incident['description'] or 'N/A'}")
        
        # Alerts sent
        st.subheader("Alerts Sent")
        alerts = self.database.get_alerts_for_incident(incident['id'])
        
        if alerts:
            alert_df = pd.DataFrame(alerts)
            st.dataframe(alert_df[['timestamp', 'alert_type', 'recipient', 'status']])
        else:
            st.info("No alerts sent for this incident")
        
        # Files
        st.subheader("Associated Files")
        if incident['thumbnail_path'] and Path(incident['thumbnail_path']).exists():
            st.write(f"**Thumbnail:** {incident['thumbnail_path']}")
            st.image(incident['thumbnail_path'], use_column_width=True)
        
        if incident['video_path'] and Path(incident['video_path']).exists():
            st.write(f"**Video:** {incident['video_path']}")
            st.video(incident['video_path'])
    
    def _update_incident_status(self, incident: pd.Series):
        """Update incident status"""
        st.subheader(f"Update Incident #{incident['id']} Status")
        
        new_status = st.selectbox(
            "New Status",
            ["detected", "verified", "false_positive"],
            index=["detected", "verified", "false_positive"].index(incident['status'])
        )
        
        verified_by = st.text_input("Verified by (optional)")
        
        if st.button("Update Status"):
            try:
                success = self.database.update_incident_status(
                    incident['id'], 
                    new_status, 
                    verified_by if verified_by else None
                )
                
                if success:
                    st.success("Status updated successfully!")
                    st.rerun()
                else:
                    st.error("Failed to update status")
                    
            except Exception as e:
                st.error(f"Error updating status: {str(e)}")
    
    def _render_analytics(self):
        """Render analytics charts"""
        st.subheader("Analytics")
        
        try:
            # Get statistics
            stats = self.database.get_incident_statistics(days=30)
            
            if not stats:
                st.info("No data available for analytics")
                return
            
            # Create tabs for different charts
            tab1, tab2, tab3, tab4 = st.tabs(["Daily Trend", "Severity Distribution", "Status Distribution", "Confidence Analysis"])
            
            with tab1:
                self._render_daily_trend_chart(stats)
            
            with tab2:
                self._render_severity_chart(stats)
            
            with tab3:
                self._render_status_chart(stats)
            
            with tab4:
                self._render_confidence_chart()
                
        except Exception as e:
            st.error(f"Error rendering analytics: {str(e)}")
    
    def _render_daily_trend_chart(self, stats: Dict):
        """Render daily trend chart"""
        daily_data = stats.get('daily_trend', [])
        
        if not daily_data:
            st.info("No daily trend data available")
            return
        
        df = pd.DataFrame(daily_data)
        df['date'] = pd.to_datetime(df['date'])
        
        fig = px.line(
            df, 
            x='date', 
            y='count',
            title="Daily Incident Trend",
            labels={'count': 'Number of Incidents', 'date': 'Date'}
        )
        
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Number of Incidents",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_severity_chart(self, stats: Dict):
        """Render severity distribution chart"""
        severity_dist = stats.get('severity_distribution', {})
        
        if not severity_dist:
            st.info("No severity data available")
            return
        
        # Create pie chart
        fig = px.pie(
            values=list(severity_dist.values()),
            names=list(severity_dist.keys()),
            title="Incident Severity Distribution"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_status_chart(self, stats: Dict):
        """Render status distribution chart"""
        status_dist = stats.get('status_distribution', {})
        
        if not status_dist:
            st.info("No status data available")
            return
        
        # Create bar chart
        fig = px.bar(
            x=list(status_dist.keys()),
            y=list(status_dist.values()),
            title="Incident Status Distribution",
            labels={'x': 'Status', 'y': 'Count'}
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_confidence_chart(self):
        """Render confidence analysis chart"""
        try:
            incidents = self.database.get_incidents(limit=1000, **self.filters)
            
            if not incidents:
                st.info("No incident data available for confidence analysis")
                return
            
            df = pd.DataFrame(incidents)
            
            # Create histogram
            fig = px.histogram(
                df,
                x='confidence',
                nbins=20,
                title="Incident Confidence Distribution",
                labels={'confidence': 'Confidence', 'count': 'Number of Incidents'}
            )
            
            fig.update_layout(
                xaxis_title="Confidence",
                yaxis_title="Number of Incidents"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Confidence statistics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Mean Confidence", f"{df['confidence'].mean():.1%}")
            
            with col2:
                st.metric("Median Confidence", f"{df['confidence'].median():.1%}")
            
            with col3:
                st.metric("Std Deviation", f"{df['confidence'].std():.1%}")
                
        except Exception as e:
            st.error(f"Error rendering confidence chart: {str(e)}")
    
    def _render_export(self):
        """Render export functionality"""
        st.subheader("Export Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Export to CSV"):
                self._export_to_csv()
        
        with col2:
            if st.button("Export to JSON"):
                self._export_to_json()
    
    def _export_to_csv(self):
        """Export incidents to CSV"""
        try:
            incidents = self.database.get_incidents(limit=10000, **self.filters)
            
            if not incidents:
                st.error("No data to export")
                return
            
            df = pd.DataFrame(incidents)
            
            # Format timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Create filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"incidents_export_{timestamp}.csv"
            
            # Convert to CSV
            csv = df.to_csv(index=False)
            
            # Download button
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=filename,
                mime="text/csv"
            )
            
            st.success(f"Exported {len(incidents)} incidents to CSV")
            
        except Exception as e:
            st.error(f"Error exporting to CSV: {str(e)}")
    
    def _export_to_json(self):
        """Export incidents to JSON"""
        try:
            incidents = self.database.get_incidents(limit=10000, **self.filters)
            
            if not incidents:
                st.error("No data to export")
                return
            
            # Convert timestamps to strings
            for incident in incidents:
                if incident['timestamp']:
                    incident['timestamp'] = incident['timestamp'].isoformat()
                if incident['verified_at']:
                    incident['verified_at'] = incident['verified_at'].isoformat()
            
            # Create filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"incidents_export_{timestamp}.json"
            
            # Convert to JSON
            json_data = json.dumps(incidents, indent=2)
            
            # Download button
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name=filename,
                mime="application/json"
            )
            
            st.success(f"Exported {len(incidents)} incidents to JSON")
            
        except Exception as e:
            st.error(f"Error exporting to JSON: {str(e)}")
