import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import cv2
import tempfile
import os
import subprocess
import imageio_ffmpeg
from collections import Counter

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PawVision | Dog Breed AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background-color: #111C2D;
    border-right: 1px solid #29384D;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 5px;
}
.subtitle {
    color: #AAB8CC;
    font-size: 16px;
    margin-bottom: 25px;
}
.hero {
    background: linear-gradient(110deg, #263D59, #355C72);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #49677F;
    margin-bottom: 25px;
}
.hero h2 {
    color: white;
    font-size: 27px;
}
.hero p {
    color: #D9E7F2;
    font-size: 15px;
}
.section-title {
    color: #FFFFFF;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
}
.stButton > button {
    background: linear-gradient(90deg, #14B8A6, #0D9488);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 600;
    width: 100%;
}
.stButton > button:hover {
    background: #0F766E;
    color: white;
}
div[data-testid="stFileUploader"] {
    background-color: #1D2B40;
    border: 1px dashed #54738C;
    border-radius: 14px;
    padding: 12px;
}
div[data-testid="stMetric"] {
    background-color: #1D2B40;
    border: 1px solid #34465D;
    padding: 15px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #FFFFFF;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return YOLO("best.pt")


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h2>🐾 Welcome to PawVision AI</h2>
    <p>
        Discover dog breeds using Artificial Intelligence.
        Upload an image or video and let our trained YOLO11
        model recognise your furry friend.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">Dog Breed Recognition</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">An intelligent dog breed detection system powered by YOLO11.</div>',
    unsafe_allow_html=True
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("## 🐾 PawVision AI")
st.sidebar.caption("YOLO11 Dog Breed Recognition")
st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Model Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05,
    help="Higher confidence means stricter detection."
)

image_size = st.sidebar.select_slider(
    "Image Size",
    options=[320, 480, 640, 800],
    value=640
)

st.sidebar.divider()
st.sidebar.markdown("### 🐕 Supported Breeds")
for breed in model.names.values():
    st.sidebar.markdown(f"• {breed}")

st.sidebar.divider()
st.sidebar.caption("Model: YOLO11")
st.sidebar.caption("Application: PawVision AI")


# ==========================================
# TOP METRICS
# ==========================================

breed_count = len(model.names)
m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Supported Breeds", breed_count)
with m2:
    st.metric("AI Model", "YOLO11")
with m3:
    st.metric("Input Modes", "Image + Video")

st.divider()


# ==========================================
# IMAGE AND VIDEO TABS
# ==========================================

image_tab, video_tab, about_tab = st.tabs([
    "🖼️ Image Recognition",
    "🎥 Video Recognition",
    "ℹ️ About Project"
])


# ==========================================
# IMAGE RECOGNITION
# ==========================================

with image_tab:
    st.markdown(
        '<div class="section-title">Upload Your Dog Image</div>',
        unsafe_allow_html=True
    )
    st.write("Upload a JPG, JPEG or PNG image to identify the dog breed.")

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")

        if st.button("🔍 Recognise Dog Breed", key="image_predict"):
            with st.spinner("AI is analysing your image..."):
                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=image_size,
                    verbose=False
                )
                result = results[0]

            st.markdown("### Detection Results")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Original Image**")
                st.image(image, use_container_width=True)

            with col2:
                st.markdown("**AI Prediction**")
                annotated_image = cv2.cvtColor(
                    result.plot(), cv2.COLOR_BGR2RGB
                )
                st.image(annotated_image, use_container_width=True)

            if result.boxes is not None and len(result.boxes) > 0:
                predictions = []

                for box in result.boxes:
                    class_id = int(box.cls.item())
                    score = float(box.conf.item())
                    predictions.append({
                        "Breed": model.names[class_id],
                        "Confidence": round(score * 100, 2)
                    })

                df = pd.DataFrame(predictions)
                st.divider()
                st.markdown("### 🐶 Recognised Dog Breeds")
                highest = df.loc[df["Confidence"].idxmax()]
                c1, c2 = st.columns(2)

                with c1:
                    st.metric("Highest Confidence Breed", highest["Breed"])
                with c2:
                    st.metric(
                        "Confidence Score",
                        f'{highest["Confidence"]:.2f}%'
                    )

                st.dataframe(
                    df, use_container_width=True, hide_index=True
                )
                st.success(
                    f"Successfully detected {len(df)} dog detection(s)!"
                )
            else:
                st.warning(
                    "No dog breed detected. Try another image "
                    "or adjust the confidence threshold."
                )


# ==========================================
# VIDEO RECOGNITION - BOUNDING BOX DETECTION
# ==========================================

with video_tab:
    st.markdown(
        '<div class="section-title">Dog Breed Detection in Video</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Upload a video and YOLO11 will draw a bounding box around "
        "each detected dog, showing its breed and confidence score."
    )

    uploaded_video = st.file_uploader(
        "Upload your dog video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:
        st.markdown("### Original Video")
        st.video(uploaded_video)

        if st.button("▶ Start Video Detection", key="start_video"):
            input_path = None
            raw_output_path = None
            final_output_path = None
            cap = None
            out = None

            try:
                # Save uploaded video to a temporary file
                extension = os.path.splitext(uploaded_video.name)[1].lower()
                if extension not in [".mp4", ".avi", ".mov", ".mkv"]:
                    extension = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=extension
                ) as temp_input:
                    temp_input.write(uploaded_video.getbuffer())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error(
                        "OpenCV could not open this video. "
                        "Try uploading another MP4 video."
                    )
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    fps = 25.0

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                if width <= 0 or height <= 0:
                    st.error("Invalid video dimensions.")
                    st.stop()

                # Temporary OpenCV output video
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix="_raw.mp4"
                ) as temp_output:
                    raw_output_path = temp_output.name

                final_output_path = raw_output_path.replace(
                    "_raw.mp4", "_annotated.mp4"
                )

                # OpenCV writes the processed frames to this file
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(
                    raw_output_path, fourcc, fps, (width, height)
                )

                if not out.isOpened():
                    st.error("Unable to create the processed video.")
                    st.stop()

                st.markdown("### 🔴 Live Detection Preview")
                live_frame = st.empty()
                progress_bar = st.progress(0)
                status = st.empty()

                breed_counts = Counter()
                frames_processed = 0

                # Read each video frame, detect dogs, and draw boxes
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    results = model.predict(
                        source=frame,
                        conf=confidence,
                        imgsz=image_size,
                        verbose=False
                    )
                    result = results[0]

                    # Count detections by breed (one count per box per frame)
                    if result.boxes is not None:
                        for box in result.boxes:
                            class_id = int(box.cls.item())
                            breed = model.names[class_id]
                            breed_counts[breed] += 1

                    # result.plot() draws bounding boxes, breed names,
                    # and confidence scores on the frame.
                    annotated_frame = result.plot()

                    # Save the annotated frame into the output video
                    out.write(annotated_frame)

                    frames_processed += 1

                    # Show annotated frames in Streamlit while processing
                    live_frame.image(
                        cv2.cvtColor(
                            annotated_frame, cv2.COLOR_BGR2RGB
                        ),
                        channels="RGB",
                        use_container_width=True
                    )

                    if total_frames > 0:
                        progress_bar.progress(
                            min(frames_processed / total_frames, 1.0)
                        )

                    status.markdown(
                        f"**Processing:** {frames_processed} / "
                        f"{total_frames if total_frames > 0 else 'Unknown'} frames"
                    )

                # Release video handles before converting/reading output
                cap.release()
                cap = None
                out.release()
                out = None

                if frames_processed == 0:
                    st.warning("No frames could be read from this video.")
                    st.stop()

                progress_bar.progress(1.0)
                status.success("Video detection completed!")

                # Convert the OpenCV MP4 to browser-friendly H.264
                # so Streamlit can play the annotated video reliably.
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                conversion = subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i", raw_output_path,
                        "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        "-an",
                        final_output_path
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )

                if conversion.returncode != 0 or not os.path.exists(
                    final_output_path
                ):
                    st.warning(
                        "H.264 conversion was unavailable. "
                        "Trying to display the OpenCV output instead."
                    )
                    final_output_path = raw_output_path

                st.markdown("### 🎬 Complete Video with Bounding Boxes")
                with open(final_output_path, "rb") as video_file:
                    processed_video = video_file.read()

                st.video(processed_video, format="video/mp4")

                # Detection summary
                st.markdown("### 📊 Detection Summary")
                total_detections = sum(breed_counts.values())
                col1, col2 = st.columns(2)

                col1.metric("Frames Processed", frames_processed)
                col2.metric("Total Detections", total_detections)

                if breed_counts:
                    summary = pd.DataFrame(
                        breed_counts.most_common(),
                        columns=["Dog Breed", "Detection Count"]
                    )
                    st.markdown("### Breed-wise Detection")
                    chart_col, table_col = st.columns(2)

                    with chart_col:
                        st.bar_chart(summary.set_index("Dog Breed"))

                    with table_col:
                        st.dataframe(
                            summary,
                            use_container_width=True,
                            hide_index=True
                        )
                else:
                    st.warning(
                        "No dog breeds were detected. Try lowering the "
                        "confidence threshold in the sidebar."
                    )

                st.caption(
                    "Detection Count represents the number of bounding-box "
                    "detections across all processed frames, not the number "
                    "of unique dogs."
                )

            except Exception as e:
                st.error(f"Video processing error: {e}")

            finally:
                if cap is not None:
                    cap.release()
                if out is not None:
                    out.release()

                for temporary_path in [
                    input_path, raw_output_path, final_output_path
                ]:
                    if temporary_path and os.path.exists(temporary_path):
                        try:
                            os.remove(temporary_path)
                        except OSError:
                            pass


# ==========================================
# ABOUT PROJECT
# ==========================================

with about_tab:
    st.markdown("### About PawVision AI")
    st.write(
        """
        PawVision AI is a dog breed recognition application
        developed using a trained YOLO11 model.

        The application supports image-based and video-based
        dog breed detection. In video mode, the model draws
        bounding boxes, breed labels, and confidence scores
        on detected dogs in each frame.
        """
    )

    st.markdown("### Technologies Used")
    technologies = [
        "Python",
        "YOLO11",
        "Streamlit",
        "OpenCV",
        "Pillow",
        "Pandas",
        "FFmpeg"
    ]

    for tech in technologies:
        st.markdown(f"✓ {tech}")

    st.markdown("### Supported Dog Breeds")
    breed_columns = st.columns(3)

    for index, breed in enumerate(model.names.values()):
        with breed_columns[index % 3]:
            st.info(f"🐶 {breed}")


# ==========================================
# FOOTER
# ==========================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#91A4BA; padding:15px;">
        🐾 PawVision AI | Dog Breed Recognition
        <br>
        Built with Python, YOLO11 and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
