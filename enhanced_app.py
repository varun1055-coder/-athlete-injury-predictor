#!/usr/bin/env python3
"""
Enhanced Streamlit-based Athlete Injury Predictor
With Dashboard, Better Error Handling, and Reliable Processing
"""
import streamlit as st
import sys
import os
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
import time
import traceback
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.append('src')

# Set page config
st.set_page_config(
    page_title="🏃‍♂️ Athlete Injury Predictor",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc, #e2e8f0);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border: 1px solid #e2e8f0;
    }
    .risk-high { background: linear-gradient(135deg, #fee2e2, #fecaca) !important; }
    .risk-medium { background: linear-gradient(135deg, #fef3c7, #fde68a) !important; }
    .risk-low { background: linear-gradient(135deg, #dcfce7, #bbf7d0) !important; }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = []
if 'processing' not in st.session_state:
    st.session_state.processing = False

# Header
st.markdown("""
<div class="main-header">
    <h1>🏃‍♂️ AI-Powered Athlete Injury Predictor</h1>
    <p>Advanced multi-person injury risk assessment with real-time dashboard</p>
</div>
""", unsafe_allow_html=True)

# Navigation
tab1, tab2, tab3 = st.tabs(["📹 Analysis", "📊 Dashboard", "📈 Reports"])

with tab1:
    # Analysis Tab
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ Settings")
        
        # File upload
        uploaded_file = st.file_uploader(
            "📹 Upload Video",
            type=['mp4'],
            help="Upload a video file containing athletes for analysis"
        )
        
        # Parameters
        movement = st.selectbox(
            "🏈 Sport/Movement",
            ["football", "rugby", "tennis", "basketball", "soccer", "volleyball", "general"],
            index=0
        )
        
        age = st.slider("👤 Age", 15, 60, 25)
        gender = st.selectbox("⚧ Gender", ["M", "F"], index=0)
        
        with st.expander("🔧 Advanced Settings"):
            step = st.slider("⚡ Frame Step", 1, 10, 3, help="Process every Nth frame")
            max_frames = st.slider("🎬 Max Frames", 100, 2000, 800)
            timeout = st.slider("⏱️ Timeout (seconds)", 30, 300, 120)
    
    with col1:
        if uploaded_file is not None:
            st.video(uploaded_file)
            
            # Video info
            st.markdown("### 📊 Video Information")
            info_col1, info_col2, info_col3 = st.columns(3)
            with info_col1:
                st.metric("📁 Filename", uploaded_file.name)
            with info_col2:
                st.metric("💾 Size", f"{uploaded_file.size / (1024*1024):.1f} MB")
            with info_col3:
                st.metric("🏈 Sport", movement)
            
            # Analysis button
            if st.button("🚀 Analyze Video", type="primary", use_container_width=True, disabled=st.session_state.processing):
                st.session_state.processing = True
                
                # Create containers for progress
                progress_container = st.container()
                result_container = st.container()
                
                with progress_container:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        temp_video_path = tmp_file.name
                    
                    # Step 1: Initialize
                    status_text.text("🔍 Initializing analysis modules...")
                    progress_bar.progress(10)
                    time.sleep(1)
                    
                    # Import modules with timeout
                    try:
                        from multi_person_analyze import run
                        status_text.text("✅ Modules loaded successfully")
                        progress_bar.progress(20)
                        time.sleep(0.5)
                    except Exception as e:
                        st.error(f"❌ Failed to load analysis modules: {str(e)}")
                        st.session_state.processing = False
                        st.stop()
                    
                    # Step 2: Start analysis
                    status_text.text("👥 Detecting athletes and analyzing poses...")
                    progress_bar.progress(30)
                    
                    # Run analysis with timeout handling
                    start_time = time.time()
                    try:
                        result_csv = run(
                            video_path=temp_video_path,
                            movement=movement,
                            age=age,
                            gender=gender,
                            step=step,
                            max_frames=max_frames
                        )
                        
                        elapsed_time = time.time() - start_time
                        if elapsed_time > timeout:
                            st.warning(f"⚠️ Analysis took {elapsed_time:.1f}s (longer than expected)")
                        
                        progress_bar.progress(80)
                        status_text.text("📊 Processing results...")
                        
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
                        st.error("**Error Details:**")
                        st.code(traceback.format_exc())
                        st.session_state.processing = False
                        st.stop()
                    
                    # Step 3: Load and display results
                    if result_csv and Path(result_csv).exists():
                        df = pd.read_csv(result_csv)
                        progress_bar.progress(100)
                        status_text.text("✅ Analysis complete!")
                        
                        # Store results in session state
                        analysis_record = {
                            'timestamp': datetime.now(),
                            'filename': uploaded_file.name,
                            'movement': movement,
                            'age': age,
                            'gender': gender,
                            'results': df,
                            'processing_time': elapsed_time
                        }
                        st.session_state.analysis_results.append(analysis_record)
                        
                        # Display results
                        with result_container:
                            st.success(f"🎉 Successfully analyzed {len(df)} athletes in {elapsed_time:.1f} seconds!")
                            
                            # Summary metrics
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("👥 Athletes", len(df))
                            with col2:
                                risky_count = len(df[df['label'] == 'risky'])
                                st.metric("⚠️ High Risk", risky_count, delta=f"{risky_count/len(df)*100:.0f}%")
                            with col3:
                                avg_risk = df['risk_score'].mean()
                                st.metric("🎯 Avg Risk", f"{avg_risk:.2f}")
                            with col4:
                                total_frames = df['frames'].sum()
                                st.metric("🎬 Frames", total_frames)
                            
                            # Individual results
                            st.markdown("### 👥 Individual Athlete Analysis")
                            
                            for idx, row in df.iterrows():
                                risk_class = "risk-high" if row['risk_score'] >= 0.7 else "risk-medium" if row['risk_score'] >= 0.4 else "risk-low"
                                
                                with st.expander(f"🏃‍♂️ Athlete {row['track_id']} - {row['label'].upper()} (Risk: {row['risk_score']:.2f})", expanded=idx==0):
                                    athlete_col1, athlete_col2 = st.columns([1, 2])
                                    
                                    with athlete_col1:
                                        # Risk indicator
                                        if row['risk_score'] >= 0.7:
                                            st.error(f"🔴 HIGH RISK: {row['risk_score']:.2f}")
                                        elif row['risk_score'] >= 0.4:
                                            st.warning(f"🟡 MEDIUM RISK: {row['risk_score']:.2f}")
                                        else:
                                            st.success(f"🟢 LOW RISK: {row['risk_score']:.2f}")
                                        
                                        st.info(f"**Injury Type:** {row.get('injury_type', 'General')}")
                                        st.info(f"**Frames:** {row['frames']}")
                                        
                                        # Knee angles
                                        st.markdown("**Knee Angles:**")
                                        st.write(f"Left: {row['mean_l']:.1f}° ± {row['std_l']:.1f}°")
                                        st.write(f"Right: {row['mean_r']:.1f}° ± {row['std_r']:.1f}°")
                                    
                                    with athlete_col2:
                                        st.markdown("**💡 Personalized Recommendations:**")
                                        suggestion = row.get('suggestion', 'No specific recommendations available.')
                                        st.write(suggestion)
                                        
                                        # Simple visualization
                                        angles_data = {
                                            'Side': ['Left', 'Right'],
                                            'Mean Angle': [row['mean_l'], row['mean_r']],
                                            'Std Dev': [row['std_l'], row['std_r']]
                                        }
                                        fig = px.bar(angles_data, x='Side', y='Mean Angle', 
                                                   title=f"Knee Angles - Athlete {row['track_id']}")
                                        st.plotly_chart(fig, use_container_width=True)
                            
                            # Download results
                            csv_data = df.to_csv(index=False)
                            st.download_button(
                                label="📄 Download Full Report",
                                data=csv_data,
                                file_name=f"injury_analysis_{uploaded_file.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                    
                    else:
                        st.error("❌ Analysis failed - no results generated")
                        st.info("This might be due to:")
                        st.write("- No athletes detected in the video")
                        st.write("- Video quality too low for pose detection")
                        st.write("- Processing timeout")
                
                except Exception as e:
                    st.error(f"❌ Unexpected error: {str(e)}")
                    st.error("**Full Error Trace:**")
                    st.code(traceback.format_exc())
                
                finally:
                    # Cleanup
                    st.session_state.processing = False
                    if 'temp_video_path' in locals():
                        try:
                            os.unlink(temp_video_path)
                        except:
                            pass
        
        else:
            # Welcome message
            st.markdown("""
            ### 🎯 Welcome to AI-Powered Injury Prediction
            
            Upload a video to get started with advanced multi-person analysis:
            
            - 🤖 **AI Detection** - Automatic athlete identification
            - 🦴 **Pose Analysis** - Joint angle measurements  
            - 📊 **Risk Assessment** - ML-based injury prediction
            - 💡 **Personalized Advice** - Individual recommendations
            """)

with tab2:
    # Dashboard Tab
    st.markdown("## 📊 Analysis Dashboard")
    
    if st.session_state.analysis_results:
        # Overall statistics
        all_results = []
        for record in st.session_state.analysis_results:
            for _, row in record['results'].iterrows():
                all_results.append({
                    'timestamp': record['timestamp'],
                    'filename': record['filename'],
                    'movement': record['movement'],
                    'track_id': row['track_id'],
                    'risk_score': row['risk_score'],
                    'label': row['label'],
                    'injury_type': row.get('injury_type', 'General')
                })
        
        dashboard_df = pd.DataFrame(all_results)
        
        # KPI Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Analyses", len(st.session_state.analysis_results))
        with col2:
            st.metric("👥 Total Athletes", len(dashboard_df))
        with col3:
            high_risk_count = len(dashboard_df[dashboard_df['label'] == 'risky'])
            st.metric("⚠️ High Risk Athletes", high_risk_count)
        with col4:
            avg_risk = dashboard_df['risk_score'].mean()
            st.metric("🎯 Average Risk Score", f"{avg_risk:.2f}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk distribution
            fig_risk = px.histogram(dashboard_df, x='risk_score', nbins=20, 
                                  title="Risk Score Distribution")
            st.plotly_chart(fig_risk, use_container_width=True)
        
        with col2:
            # Risk by sport
            risk_by_sport = dashboard_df.groupby('movement')['risk_score'].mean().reset_index()
            fig_sport = px.bar(risk_by_sport, x='movement', y='risk_score',
                             title="Average Risk by Sport")
            st.plotly_chart(fig_sport, use_container_width=True)
        
        # Timeline
        dashboard_df['date'] = pd.to_datetime(dashboard_df['timestamp']).dt.date
        timeline_data = dashboard_df.groupby('date').agg({
            'risk_score': 'mean',
            'track_id': 'count'
        }).reset_index()
        timeline_data.columns = ['date', 'avg_risk', 'athlete_count']
        
        fig_timeline = px.line(timeline_data, x='date', y='avg_risk',
                             title="Risk Trends Over Time")
        st.plotly_chart(fig_timeline, use_container_width=True)
        
        # Recent analyses table
        st.markdown("### 📋 Recent Analyses")
        recent_data = dashboard_df.sort_values('timestamp', ascending=False).head(20)
        st.dataframe(recent_data, use_container_width=True)
        
    else:
        st.info("📊 No analysis data available yet. Upload and analyze videos to see dashboard insights.")

with tab3:
    # Reports Tab
    st.markdown("## 📈 Detailed Reports")
    
    if st.session_state.analysis_results:
        # Report selection
        report_options = [f"{r['filename']} - {r['timestamp'].strftime('%Y-%m-%d %H:%M')}" 
                         for r in st.session_state.analysis_results]
        
        selected_report = st.selectbox("Select Analysis Report", report_options)
        
        if selected_report:
            report_idx = report_options.index(selected_report)
            report_data = st.session_state.analysis_results[report_idx]
            
            # Report details
            st.markdown(f"### 📄 Report: {report_data['filename']}")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"**Date:** {report_data['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
            with col2:
                st.info(f"**Sport:** {report_data['movement']}")
            with col3:
                st.info(f"**Processing Time:** {report_data.get('processing_time', 0):.1f}s")
            
            # Detailed results
            st.dataframe(report_data['results'], use_container_width=True)
            
            # Export options
            csv_data = report_data['results'].to_csv(index=False)
            st.download_button(
                label="📥 Download Report CSV",
                data=csv_data,
                file_name=f"report_{report_data['filename']}_{report_data['timestamp'].strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    else:
        st.info("📈 No reports available yet. Complete some analyses to generate reports.")

# Footer
st.markdown("---")
st.markdown("**🏃‍♂️ Athlete Injury Predictor** - Enhanced with Dashboard & Analytics")
