import streamlit as st
import cv2
import time
import tempfile
import pathlib
import numpy as np
from load_model import load_yolo_model, process_frame, HF_MODEL_ID


@st.cache_resource
def cached_load_model(model_id):
    
    with st.spinner(f"Loading model '{model_id}'... This may take a moment."):
        try:
            model = load_yolo_model(model_id)
            return model
        except Exception as e:
            st.error(f"Error loading model '{model_id}': {e}")
            st.error("Please ensure you have an internet connection and necessary permissions.")
            st.error("Check console logs for more details.")
            return None 

# --- Streamlit App UI ---
st.set_page_config(page_title="Football Player Detection", layout="wide")

st.title("⚽ Real-Time Football Player Detection")

st.sidebar.header("⚙️ Configuration")

confidence_thresh = st.sidebar.slider(
    "Confidence Threshold", 0.0, 1.0, 0.25, 0.05,
    help="Minimum probability to consider a detection valid."
)

iou_thresh = st.sidebar.slider(
    "IoU Threshold", 0.0, 1.0, 0.45, 0.05,
    help="Intersection over Union threshold for Non-Maximum Suppression (NMS)."
)

# source_option = st.sidebar.radio(
#     "Select Input Source",
#     ("Webcam", "Upload Video File"),
#     index=0 # Default to Webcam
# )

st.sidebar.markdown("---")
start_processing = st.sidebar.button("🚀 Start Detection", key="start")
stop_processing = st.sidebar.button("⏹️ Stop Detection", key="stop")
st.sidebar.markdown("---")



model = cached_load_model(HF_MODEL_ID)

if model is None:
    st.warning("Model could not be loaded. Cannot proceed with detection.")
    st.stop() 

# --- Main Area ---
col1, col2 = st.columns(2) 
with col1:
    st.header("Input Source")
    uploaded_file = None 
    # if source_option == "Webcam":
    #     st.info("Using Webcam Feed. Ensure camera permissions are granted by your browser/OS.")
    #     use_webcam = True
    # else:
    uploaded_file = st.file_uploader("Choose a video file...", type=["mp4", "avi", "mov", "mkv"])
    use_webcam = False
    if uploaded_file:
        st.video(uploaded_file) 

with col2:
    st.header("Detection Output")
    frame_placeholder = st.empty()
    fps_placeholder = st.empty()


# --- Session State Initialization ---
if 'detection_on' not in st.session_state:
    st.session_state.detection_on = False
if 'video_cap' not in st.session_state:
    st.session_state.video_cap = None
if 'temp_file_path' not in st.session_state:
    st.session_state.temp_file_path = None
if 'source_ready' not in st.session_state:
    st.session_state.source_ready = False


# --- Button Logic ---
if start_processing:
    st.session_state.detection_on = True
    st.session_state.source_ready = False 

    if st.session_state.video_cap is not None:
        st.session_state.video_cap.release()
    if st.session_state.temp_file_path is not None:
        try: pathlib.Path(st.session_state.temp_file_path).unlink(missing_ok=True)
        except Exception as e: print(f"Error deleting previous temp file: {e}")
        st.session_state.temp_file_path = None

    if use_webcam:
        st.session_state.video_cap = cv2.VideoCapture(0) 
        if st.session_state.video_cap.isOpened():
            st.session_state.source_ready = True
        else:
            st.error("Could not open webcam.")
            st.session_state.detection_on = False 
    elif uploaded_file is not None:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=pathlib.Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                st.session_state.temp_file_path = tmp_file.name 

            st.session_state.video_cap = cv2.VideoCapture(st.session_state.temp_file_path)
            if st.session_state.video_cap.isOpened():
                 st.session_state.source_ready = True
            else:
                st.error(f"Could not open uploaded video file.")
                st.session_state.detection_on = False
                if st.session_state.temp_file_path: 
                    pathlib.Path(st.session_state.temp_file_path).unlink(missing_ok=True)
                    st.session_state.temp_file_path = None
        except Exception as e:
             st.error(f"Error processing uploaded file: {e}")
             st.session_state.detection_on = False
    else:
        st.warning("Please select a source (Webcam or Uploaded File) before starting.")
        st.session_state.detection_on = False

if stop_processing:
    st.session_state.detection_on = False
    st.info("Detection stopped by user.")

# --- Real-time Processing Loop ---
prev_frame_time = 0
if st.session_state.detection_on and st.session_state.source_ready:
    status_placeholder = st.empty() 
    status_placeholder.info("Detection running...")

    while st.session_state.detection_on:
        if st.session_state.video_cap is None: 
             st.session_state.detection_on = False
             st.warning("Video source lost.")
             break

        ret, frame = st.session_state.video_cap.read()
        if not ret:
            st.info("End of video stream or cannot read frame.")
            st.session_state.detection_on = False
            break

        # --- Performance Measurement (FPS) ---
        new_frame_time = time.time()
        if prev_frame_time > 0:
            fps = 1 / (new_frame_time - prev_frame_time)
        else:
            fps = 0 
        prev_frame_time = new_frame_time
        fps_text = f"FPS: {int(fps)}"

        try:
            rendered_frame, _ = process_frame(frame, model, confidence_thresh, iou_thresh)
        except Exception as e:
            st.error(f"Error during frame processing: {e}")
            st.session_state.detection_on = False 
            break
        cv2.putText(rendered_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    
        frame_placeholder.image(cv2.cvtColor(rendered_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
        fps_placeholder.caption(fps_text) 
        if not st.session_state.detection_on:
             break

    status_placeholder.empty() 

if not st.session_state.detection_on:
    if st.session_state.video_cap is not None:
        st.session_state.video_cap.release()
        st.session_state.video_cap = None
        print("Video capture released.")
    if st.session_state.temp_file_path is not None:
        try:
            pathlib.Path(st.session_state.temp_file_path).unlink(missing_ok=True)
            st.session_state.temp_file_path = None
            print("Temporary file deleted.") 
        except Exception as e:
            print(f"Error deleting temp file on stop/end: {e}") 


st.markdown("---")
st.caption("Developed using Streamlit and UltralyticsPLUS.")