"""Interactive Streamlit dashboard for video-based exercise form analysis."""

from __future__ import annotations

import subprocess
import tempfile
import threading
from pathlib import Path

import av
import cv2
import imageio_ffmpeg
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from exercise_analysis import EXERCISES, RepTracker


def draw_panel(frame, tracker: RepTracker, joint_angle: float | None) -> None:
    lines = [
        f"Reps {tracker.reps} | Passed {tracker.clean_reps} | Partial {tracker.short_reps}",
        tracker.message,
    ]
    if joint_angle is not None:
        label = EXERCISES[tracker.exercise].angle_label
        lines.insert(1, f"{label} {joint_angle:.0f} deg")
    scale = min(0.7, frame.shape[1] / 760)
    line_height = max(16, int(40 * scale))
    cv2.rectangle(frame, (0, 0), (frame.shape[1], len(lines) * line_height + 8), (24, 20, 16), -1)
    for index, line in enumerate(lines, start=1):
        cv2.putText(frame, line, (8, index * line_height), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (240, 240, 240), 1, cv2.LINE_AA)


def analyze_frame(frame, result, pose_module, tracker):
    points = result.pose_landmarks
    height, width = frame.shape[:2]
    joint_angle = tracker.update(
        points.landmark if points else None, pose_module.PoseLandmark, width, height
    )
    if points:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, points, pose_module.POSE_CONNECTIONS,
            landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style(),
        )
    draw_panel(frame, tracker, joint_angle)


class LiveExerciseProcessor(VideoProcessorBase):
    """Process browser webcam frames with one tracker per session."""

    def __init__(self, tracker: RepTracker) -> None:
        self.tracker = tracker
        self.pose_module = mp.solutions.pose
        self.pose = self.pose_module.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.lock = threading.Lock()

    def recv(self, video_frame: av.VideoFrame) -> av.VideoFrame:
        frame = video_frame.to_ndarray(format="bgr24")
        with self.lock:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            result = self.pose.process(rgb_frame)
            analyze_frame(frame, result, self.pose_module, self.tracker)

        return av.VideoFrame.from_ndarray(frame, format="bgr24")

    def __del__(self) -> None:
        pose = getattr(self, "pose", None)
        if pose is not None:
            pose.close()


def make_browser_video(raw_path: Path, browser_path: Path) -> Path:
    """Convert OpenCV's output to browser-friendly H.264 when possible."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(raw_path),
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(browser_path),
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    return browser_path if result.returncode == 0 and browser_path.exists() else raw_path


def process_video(video_bytes: bytes, tracker: RepTracker) -> bytes:
    """Analyze an uploaded video and return annotated MP4 bytes."""
    pose_module = mp.solutions.pose

    with tempfile.TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        input_path = temp_dir / "upload.mp4"
        raw_path = temp_dir / "annotated_raw.mp4"
        browser_path = temp_dir / "annotated.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 30.0
        total_frames = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        writer = cv2.VideoWriter(
            str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Could not create the processed video file.")

        progress = st.progress(0, text="Preparing analysis…")
        frame_number = 0

        try:
            with pose_module.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb_frame.flags.writeable = False
                    result = pose.process(rgb_frame)

                    analyze_frame(frame, result, pose_module, tracker)
                    writer.write(frame)
                    frame_number += 1
                    if frame_number % 5 == 0 or frame_number == total_frames:
                        progress.progress(
                            min(frame_number / total_frames, 1.0),
                            text=f"Analyzing frame {frame_number:,} of {total_frames:,}",
                        )
        finally:
            capture.release()
            writer.release()

        progress.progress(1.0, text="Analysis complete")
        final_path = make_browser_video(raw_path, browser_path)
        return final_path.read_bytes()


def render_app() -> None:
    st.set_page_config(
        page_title="FormCheck Studio", page_icon="🏋️", layout="wide"
    )
    st.markdown(
        """
        <style>
        .stApp { background: #090d14; }
        [data-testid="stSidebar"] { background: #101722; }
        .hero {
            padding: 1.4rem 1.6rem; border: 1px solid #263143;
            border-radius: 18px; background: linear-gradient(135deg, #111b29, #0d121b);
            margin-bottom: 1.4rem;
        }
        .hero h1 { margin: 0; font-size: 2.25rem; letter-spacing: -0.04em; }
        .hero p { color: #aeb9c9; margin: .45rem 0 0; }
        .tag {
            display: inline-block; padding: .28rem .65rem; margin: .25rem .2rem 0 0;
            border-radius: 999px; border: 1px solid #334155; color: #aeb9c9;
            font-size: .78rem;
        }
        </style>
        <div class="hero">
          <h1>FormCheck Studio</h1>
          <p>Upload a lift. See every rep, joint angle, and form cue directly on video.</p>
          <span class="tag">Pose tracking</span>
          <span class="tag">Rep counting</span>
          <span class="tag">Form feedback</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Analysis setup")
        exercise = st.selectbox("Exercise", list(EXERCISES))
        side = st.radio("Side closest to the camera", ["Right", "Left"], horizontal=True)
        input_mode = st.radio(
            "Input source", ["Upload MP4", "Live camera"], horizontal=True
        )
        curl_top, curl_extension, arm_tolerance = 30, 160, 20
        if exercise == "Bicep Curl":
            st.subheader("Curl thresholds")
            curl_top = st.slider("Curled angle", 15, 60, 30, format="%d°")
            curl_extension = st.slider("Extended angle", 130, 175, 160, format="%d°")
            arm_tolerance = st.slider("Upper-arm tolerance", 5, 40, 20, format="%d°")

    tracker_config = (exercise, side, curl_top, curl_extension, arm_tolerance)
    if input_mode == "Live camera":
        st.subheader(f"Live {exercise.lower()} analysis")
        st.write("Select **START** and allow camera access. " + EXERCISES[exercise].setup)
        st.caption("Use a steady side view and keep the working side visible.")
        webrtc_streamer(
            key="formcheck-live-" + "-".join(map(str, tracker_config)),
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: LiveExerciseProcessor(RepTracker(*tracker_config)),
            async_processing=True,
        )
        st.caption(
            "Stopping and restarting the camera begins a new session and resets the rep count."
        )
        return

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("Upload workout video")
        uploaded = st.file_uploader(
            "MP4 video", type=["mp4"], help="A side-on view gives the clearest joint angles."
        )
        if uploaded:
            st.video(uploaded.getvalue())

    with right:
        st.subheader("How to record")
        st.write("Film from the side with the working joints visible. " + EXERCISES[exercise].setup)
        st.caption("Passed reps met the range target without triggering the available form check.")
        process_clicked = st.button(
            "Analyze video", type="primary", use_container_width=True,
            disabled=uploaded is None,
        )

    upload_key = (
        tracker_config, uploaded.file_id
    ) if uploaded is not None else None
    if process_clicked and uploaded is not None:
        try:
            tracker = RepTracker(*tracker_config)
            output_bytes = process_video(uploaded.getvalue(), tracker)
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        else:
            st.session_state["analysis"] = (upload_key, output_bytes, tracker)

    analysis = st.session_state.get("analysis")
    if analysis and analysis[0] == upload_key:
        _, output_bytes, tracker = analysis
        st.divider()
        st.subheader("Analysis results")
        completed, passed, partial = st.columns(3)
        completed.metric("Completed reps", tracker.reps)
        passed.metric("Passed form check", tracker.clean_reps)
        partial.metric("Partial reps", tracker.short_reps)
        st.video(output_bytes)
        st.download_button(
            "Download analyzed video", output_bytes,
            file_name=f"formcheck_{exercise.lower().replace(' ', '_')}.mp4",
            mime="video/mp4",
        )


if __name__ == "__main__":
    render_app()
