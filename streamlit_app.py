#!/usr/bin/env python3
"""
Streamlit-based Athlete Injury Predictor
A simple, working alternative to the FastAPI version
"""
import streamlit as st
import sys
import os
from pathlib import Path
import tempfile
import pandas as pd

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
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🏃‍♂️ AI-Powered Athlete Injury Predictor</h1>
    <p>Advanced multi-person injury risk assessment using computer vision and machine learning</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Analysis Settings")

# File upload
uploaded_file = st.sidebar.file_uploader(
    "📹 Upload Video",
    type=['mp4'],
    help="Upload a video file containing athletes for analysis"
)

# Parameters
movement = st.sidebar.selectbox(
    "🏈 Sport/Movement",
    ["football", "rugby", "tennis", "basketball", "soccer", "volleyball", "general"],
    index=0
)

age = st.sidebar.slider("👤 Age", 15, 60, 25)
gender = st.sidebar.selectbox("⚧ Gender", ["M", "F"], index=0)
step = st.sidebar.slider("⚡ Frame Step", 1, 10, 3, help="Process every Nth frame")
max_frames = st.sidebar.slider("🎬 Max Frames", 100, 3000, 1200)

# Main content
if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_video_path = tmp_file.name

    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.video(uploaded_file)
    
    with col2:
        st.markdown("### 📊 Video Info")
        st.info(f"**Filename:** {uploaded_file.name}")
        st.info(f"**Size:** {uploaded_file.size / (1024*1024):.1f} MB")
        st.info(f"**Sport:** {movement}")
        st.info(f"**Age/Gender:** {age}/{gender}")

    # Analysis button
    if st.button("🚀 Analyze Video", type="primary", use_container_width=True):
        try:
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Import and run analysis
            status_text.text("🔍 Loading analysis modules...")
            progress_bar.progress(20)
            
            from multi_person_analyze import run
            
            status_text.text("👥 Detecting athletes...")
            progress_bar.progress(40)
            
            # Run analysis
            result_csv = run(
                video_path=temp_video_path,
                movement=movement,
                age=age,
                gender=gender,
                step=step,
                max_frames=max_frames
            )
            
            status_text.text("📊 Processing results...")
            progress_bar.progress(80)
            
            # Load results
            if result_csv.exists():
                df = pd.read_csv(result_csv)
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                # Display results
                st.success(f"🎉 Successfully analyzed {len(df)} athletes!")
                
                # Summary metrics
                st.markdown("### 📈 Analysis Summary")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("👥 Athletes Detected", len(df))
                
                with col2:
                    risky_count = len(df[df['label'] == 'risky'])
                    st.metric("⚠️ High Risk", risky_count)
                
                with col3:
                    avg_risk = df['risk_score'].mean()
                    st.metric("🎯 Avg Risk Score", f"{avg_risk:.2f}")
                
                with col4:
                    total_frames = df['frames'].sum()
                    st.metric("🎬 Total Frames", total_frames)
                
                # Individual results
                st.markdown("### 👥 Individual Athlete Analysis")
                
                for idx, row in df.iterrows():
                    with st.expander(f"🏃‍♂️ Athlete {row['track_id']} - {row['label'].upper()} (Risk: {row['risk_score']:.2f})"):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            # Risk indicator
                            if row['risk_score'] >= 0.7:
                                st.error(f"🔴 HIGH RISK: {row['risk_score']:.2f}")
                            elif row['risk_score'] >= 0.4:
                                st.warning(f"🟡 MEDIUM RISK: {row['risk_score']:.2f}")
                            else:
                                st.success(f"🟢 LOW RISK: {row['risk_score']:.2f}")
                            
                            st.info(f"**Injury Type:** {row['injury_type']}")
                            st.info(f"**Frames Analyzed:** {row['frames']}")
                            
                            # Knee angles
                            st.markdown("**Knee Angles:**")
                            st.write(f"Left: {row['mean_l']:.1f}° ± {row['std_l']:.1f}°")
                            st.write(f"Right: {row['mean_r']:.1f}° ± {row['std_r']:.1f}°")
                        
                        with col2:
                            st.markdown("**💡 Personalized Recommendations:**")
                            st.write(row['suggestion'])
                
                # Download results
                st.markdown("### 📥 Download Results")
                csv_data = df.to_csv(index=False)
                st.download_button(
                    label="📄 Download CSV Report",
                    data=csv_data,
                    file_name=f"injury_analysis_{uploaded_file.name}.csv",
                    mime="text/csv"
                )
                
                # Data table
                with st.expander("📊 View Raw Data"):
                    st.dataframe(df, use_container_width=True)
            
            else:
                st.error("❌ Analysis failed - no results generated")
                
        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.exception(e)
        
        finally:
            # Cleanup
            if 'temp_video_path' in locals():
                try:
                    os.unlink(temp_video_path)
                except:
                    pass

else:
    # Welcome screen
    st.markdown("### 🎯 How to Use")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        #### 1. 📹 Upload Video
        - Upload an MP4 video file
        - Video should contain athletes
        - Multiple people supported
        """)
    
    with col2:
        st.markdown("""
        #### 2. ⚙️ Configure Settings
        - Select sport/movement type
        - Set athlete age and gender
        - Adjust processing parameters
        """)
    
    with col3:
        st.markdown("""
        #### 3. 🚀 Analyze & Review
        - Click analyze to start processing
        - Review individual athlete results
        - Download detailed CSV report
        """)
    
    # Features
    st.markdown("### ✨ Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        - 🤖 **AI-Powered Detection** - YOLO-based person detection
        - 🦴 **Pose Analysis** - MediaPipe joint angle extraction
        - 📊 **Risk Assessment** - Machine learning injury prediction
        - 👥 **Multi-Person Support** - Analyze multiple athletes simultaneously
        """)
    
    with col2:
        st.markdown("""
        - 💡 **Personalized Advice** - Individual recommendations per athlete
        - 🏈 **Sport-Specific** - Tailored analysis for different sports
        - 📈 **Detailed Metrics** - Comprehensive knee angle statistics
        - 📄 **Export Results** - Download analysis reports as CSV
        """)

# Footer
st.markdown("---")
st.markdown("**🏃‍♂️ Athlete Injury Predictor** - Powered by AI and Computer Vision")
"""
Streamlit-based Athlete Injury Predictor
A simple, working alternative to the FastAPI version
"""
import streamlit as st
import sys
import os
from pathlib import Path
import tempfile
import pandas as pd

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
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🏃‍♂️ AI-Powered Athlete Injury Predictor</h1>
    <p>Advanced multi-person injury risk assessment using computer vision and machine learning</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Analysis Settings")

# File upload
uploaded_file = st.sidebar.file_uploader(
    "📹 Upload Video",
    type=['mp4'],
    help="Upload a video file containing athletes for analysis"
)

# Parameters
movement = st.sidebar.selectbox(
    "🏈 Sport/Movement",
    ["football", "rugby", "tennis", "basketball", "soccer", "volleyball", "general"],
    index=0
)

age = st.sidebar.slider("👤 Age", 15, 60, 25)
gender = st.sidebar.selectbox("⚧ Gender", ["M", "F"], index=0)
step = st.sidebar.slider("⚡ Frame Step", 1, 10, 3, help="Process every Nth frame")
max_frames = st.sidebar.slider("🎬 Max Frames", 100, 3000, 1200)

# Main content
if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_video_path = tmp_file.name

    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.video(uploaded_file)
    
    with col2:
        st.markdown("### 📊 Video Info")
        st.info(f"**Filename:** {uploaded_file.name}")
        st.info(f"**Size:** {uploaded_file.size / (1024*1024):.1f} MB")
        st.info(f"**Sport:** {movement}")
        st.info(f"**Age/Gender:** {age}/{gender}")

    # Analysis button
    if st.button("🚀 Analyze Video", type="primary", use_container_width=True):
        try:
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Import and run analysis
            status_text.text("🔍 Loading analysis modules...")
            progress_bar.progress(20)
            
            from multi_person_analyze import run
            
            status_text.text("👥 Detecting athletes...")
            progress_bar.progress(40)
            
            # Run analysis
            result_csv = run(
                video_path=temp_video_path,
                movement=movement,
                age=age,
                gender=gender,
                step=step,
                max_frames=max_frames
            )
            
            status_text.text("📊 Processing results...")
            progress_bar.progress(80)
            
            # Load results
            if result_csv.exists():
                df = pd.read_csv(result_csv)
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                # Display results
                st.success(f"🎉 Successfully analyzed {len(df)} athletes!")
                
                # Summary metrics
                st.markdown("### 📈 Analysis Summary")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("👥 Athletes Detected", len(df))
                
                with col2:
                    risky_count = len(df[df['label'] == 'risky'])
                    st.metric("⚠️ High Risk", risky_count)
                
                with col3:
                    avg_risk = df['risk_score'].mean()
                    st.metric("🎯 Avg Risk Score", f"{avg_risk:.2f}")
                
                with col4:
                    total_frames = df['frames'].sum()
                    st.metric("🎬 Total Frames", total_frames)
                
                # Individual results
                st.markdown("### 👥 Individual Athlete Analysis")
                
                for idx, row in df.iterrows():
                    with st.expander(f"🏃‍♂️ Athlete {row['track_id']} - {row['label'].upper()} (Risk: {row['risk_score']:.2f})"):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            # Risk indicator
                            if row['risk_score'] >= 0.7:
                                st.error(f"🔴 HIGH RISK: {row['risk_score']:.2f}")
                            elif row['risk_score'] >= 0.4:
                                st.warning(f"🟡 MEDIUM RISK: {row['risk_score']:.2f}")
                            else:
                                st.success(f"🟢 LOW RISK: {row['risk_score']:.2f}")
                            
                            st.info(f"**Injury Type:** {row['injury_type']}")
                            st.info(f"**Frames Analyzed:** {row['frames']}")
                            
                            # Knee angles
                            st.markdown("**Knee Angles:**")
                            st.write(f"Left: {row['mean_l']:.1f}° ± {row['std_l']:.1f}°")
                            st.write(f"Right: {row['mean_r']:.1f}° ± {row['std_r']:.1f}°")
                        
                        with col2:
                            st.markdown("**💡 Personalized Recommendations:**")
                            st.write(row['suggestion'])
                
                # Download results
                st.markdown("### 📥 Download Results")
                csv_data = df.to_csv(index=False)
                st.download_button(
                    label="📊 Download CSV Report",
                    data=csv_data,
                    file_name=f"injury_analysis_{uploaded_file.name}.csv",
                    mime="text/csv"
                )
                
                # Raw data table
                with st.expander("📋 View Raw Data"):
                    st.dataframe(df, use_container_width=True)
                    
            else:
                st.error("❌ Analysis failed - no results generated")
                
        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            st.exception(e)
        
        finally:
            # Cleanup
            if os.path.exists(temp_video_path):
                os.unlink(temp_video_path)
            progress_bar.empty()
            status_text.empty()

else:
    # Welcome screen
    st.markdown("""
    ### 🎯 How to Use
    
    1. **📹 Upload a video** containing athletes in the sidebar
    2. **⚙️ Configure settings** (sport, age, gender, etc.)
    3. **🚀 Click "Analyze Video"** to start the analysis
    4. **📊 Review results** for each detected athlete
    5. **📥 Download** the detailed CSV report
    
    ### ✨ Features
    
    - 🤖 **AI-powered detection** using YOLO and MediaPipe
    - 👥 **Multi-person analysis** with individual tracking
    - 🎯 **Risk assessment** with personalized recommendations
    - 📊 **Detailed reporting** with knee angle analysis
    - 🏈 **Sport-specific advice** for different movements
    
    ### 📋 Supported Formats
    
    - **Video:** MP4 files
    - **Sports:** Football, Rugby, Tennis, Basketball, Soccer, Volleyball
    - **Analysis:** Knee angle measurement, pose stability, injury risk
    """)
    
    # Sample results preview
    st.markdown("### 📊 Sample Analysis Results")
    sample_data = {
        'Athlete': ['Track 1', 'Track 2', 'Track 3'],
        'Risk Level': ['🔴 HIGH', '🟢 LOW', '🟡 MEDIUM'],
        'Risk Score': [0.85, 0.25, 0.55],
        'Injury Type': ['Lower-limb sprain', 'General', 'Knee instability'],
        'Recommendation': [
            'Immediate form review needed',
            'Continue current technique',
            'Focus on balance training'
        ]
    }
    st.table(sample_data)
