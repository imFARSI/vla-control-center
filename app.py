import streamlit as st
import cv2
import time
import pandas as pd
import base64
import os

from yolo_detector import detect_objects, annotate_frame, load_yolo
from nim_api import get_vlm_reasoning, MODELS

st.set_page_config(layout="wide", page_title="VLA Control Center", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .stApp { background-color: #0D0D0D; color: #D0D0D0; font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header {visibility: hidden;}
    h1, h2, h3, h4 { color: #FFFFFF !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important; }
    .metric-card { background: #1A1A1A; border: 1px solid #2A2A2A; border-radius: 8px; padding: 16px; margin-bottom: 10px; }
    .metric-label { font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
    .metric-value { font-size: 22px; font-weight: 700; color: #FFFFFF; }
    .metric-sub   { font-size: 12px; color: #76B900; margin-top: 2px; }
    .trace-box {
        background: #111; border: 1px solid #2A2A2A; border-left: 3px solid #76B900;
        border-radius: 6px; padding: 14px 16px; font-family: 'Consolas', monospace;
        font-size: 12px; line-height: 1.8; color: #C0C0C0;
    }
    .badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 11px; font-weight: 600; margin-right: 4px; }
    .badge-green  { background: #1A3A0A; color: #76B900; border: 1px solid #76B900; }
    .badge-red    { background: #3A0A0A; color: #FF4B4B; border: 1px solid #FF4B4B; }
    .badge-blue   { background: #0A1A3A; color: #4B9BFF; border: 1px solid #4B9BFF; }
    .badge-yellow { background: #3A2E00; color: #FFD700; border: 1px solid #FFD700; }
    .badge-purple { background: #2A0A3A; color: #CC88FF; border: 1px solid #CC88FF; }
    .stButton>button { background: #76B900; color: #000; font-weight: 700; border: none; border-radius: 6px; padding: 10px 24px; width: 100%; font-size: 14px; }
    .stButton>button:hover { background: #8ED400; color: #000; }
    .stProgress > div > div { background-color: #76B900 !important; }
    hr { border-color: #222; margin: 20px 0; }
    [data-testid="stSidebar"] { background: #111 !important; border-right: 1px solid #222 !important; }
    .section-header { font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px; color: #666; margin-bottom: 12px; padding-bottom: 6px; border-bottom: 1px solid #222; }
    .pipeline-label { font-size: 10px; background: #222; color: #76B900; padding: 2px 8px; border-radius: 3px; letter-spacing: 1px; display: inline-block; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 8px;">
  <div style="font-size: 11px; color: #76B900; letter-spacing: 2px; text-transform: uppercase;">NVIDIA NIM + YOLOv8 · Hybrid Perception-Planning Pipeline</div>
  <h1 style="margin: 4px 0; font-size: 28px;">VLA Autonomous Control Center <span style="font-size: 14px; color: #888; font-weight: normal;">- Developed By Salman Farsi</span></h1>
  <div style="font-size: 13px; color: #555; margin-top: 4px;">
    Perception: YOLOv8 (local)&nbsp;&nbsp;|&nbsp;&nbsp;Reasoning: NVIDIA NIM Vision API&nbsp;&nbsp;|&nbsp;&nbsp;Consistency Analysis: Real-time
  </div>
</div>
<hr>
""", unsafe_allow_html=True)

# Security: Load API key from environment variables (do not hardcode before pushing to GitHub)
API_KEY = os.environ.get("NVIDIA_NIM_API_KEY", "YOUR_API_KEY_HERE")

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("<div class='section-header'>Reasoning Model (NVIDIA NIM)</div>", unsafe_allow_html=True)
selected_model_name = st.sidebar.selectbox("Model", list(MODELS.keys()), index=1)
selected_model_id   = MODELS[selected_model_name]

st.sidebar.markdown("<div class='section-header'>Detection Threshold</div>", unsafe_allow_html=True)
conf_threshold = st.sidebar.slider("YOLO Confidence", min_value=0.2, max_value=0.8, value=0.35, step=0.05,
                                   help="Lower = more detections, higher = only confident objects")

st.sidebar.markdown("<div class='section-header'>Sampling Rate</div>", unsafe_allow_html=True)
samples_per_sec = st.sidebar.slider("Frames per second", min_value=1, max_value=4, value=2)

st.sidebar.markdown("<div class='section-header'>Video Source</div>", unsafe_allow_html=True)
video_file = st.sidebar.file_uploader("Upload Dashcam Video (.mp4)", type=["mp4"])

st.sidebar.markdown("<div class='section-header'>Control</div>", unsafe_allow_html=True)
run_btn = st.sidebar.button("Start Analysis")

# Pre-load YOLO model on startup so first frame isn't slow
@st.cache_resource
def get_yolo():
    return load_yolo()

if run_btn:
    if not video_file:
        st.sidebar.error("No video uploaded.")
    else:
        # Pre-load YOLO
        with st.spinner("Loading YOLOv8 perception module..."):
            get_yolo()

        temp_path = "temp_dashcam.mp4"
        with open(temp_path, "wb") as f:
            f.write(video_file.read())

        cap          = cv2.VideoCapture(temp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        frame_skip   = max(1, video_fps // samples_per_sec)

        # ── LAYOUT ────────────────────────────────────────────────────────────
        prog_label   = st.empty()
        progress_bar = st.progress(0.0)
        st.markdown("<hr>", unsafe_allow_html=True)

        left, right = st.columns([3, 2])
        with left:
            st.markdown("<div class='pipeline-label'>YOLO PERCEPTION</div>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>Sensor Feed — Annotated by YOLOv8</div>", unsafe_allow_html=True)
            video_ph = st.empty()
        with right:
            st.markdown("<div class='pipeline-label'>NIM REASONING</div>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>Live Telemetry</div>", unsafe_allow_html=True)
            tel_ph = st.empty()
            st.markdown("<div class='section-header' style='margin-top:14px;'>Scene Analysis Log</div>", unsafe_allow_html=True)
            trace_ph = st.empty()

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Vehicle Control Outputs (NIM Predicted)</div>", unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1: steer_ph    = st.empty()
        with a2: throttle_ph = st.empty()
        with a3: brake_ph    = st.empty()

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Reasoning Consistency Index — Per Frame</div>", unsafe_allow_html=True)
        st.caption("Measures whether the NIM model's reasoning and driving commands are internally consistent with what YOLOv8 detected. Drops indicate the VLM reasoning contradicted the ground-truth perception.")
        chart_ph = st.empty()

        # ── STATE ─────────────────────────────────────────────────────────────
        prev_context   = "First frame. No prior context."
        prev_steer     = 0.0
        prev_throttle  = 0.0
        frame_count    = 0
        decisions_made = 0
        total_latency  = 0.0
        yolo_latency   = 0.0
        total_hazards  = 0
        total_inconsistencies = 0
        history = pd.DataFrame(columns=["Consistency Index", "VLM Confidence", "YOLO Objects"])

        # ── MAIN LOOP ─────────────────────────────────────────────────────────
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            # Pre-process
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if w > 1280:
                rgb = cv2.resize(rgb, (1280, int(h * (1280 / w))))

            # ── STAGE 1: YOLO Perception ──────────────────────────────────────
            t_yolo = time.time()
            detections = detect_objects(rgb, confidence_threshold=conf_threshold)
            yolo_time  = time.time() - t_yolo
            yolo_latency += yolo_time

            # Annotate frame with YOLO boxes
            annotated = annotate_frame(rgb, detections)
            yolo_labels = [d["label"] for d in detections]

            # ── STAGE 2: NIM Reasoning (Vision) ───────────────────────────────
            # Resize image aggressively to 512px wide. This cuts base64 size and 
            # latency by ~70% while still letting the Vision model see the scene.
            nim_frame = cv2.resize(annotated, (512, int(h * (512 / w)))) if w > 512 else annotated
            _, buf = cv2.imencode('.jpg', nim_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
            b64 = base64.b64encode(buf).decode('utf-8')

            t_vlm = time.time()
            data  = get_vlm_reasoning(API_KEY, b64, detections, prev_context, selected_model_id)
            vlm_time = time.time() - t_vlm

            decisions_made += 1
            total_latency  += vlm_time

            # ── SYNC FIX: UPDATE ALL UI ELEMENTS TOGETHER ──
            progress = min(1.0, frame_count / total_frames) if total_frames > 0 else 0
            progress_bar.progress(progress)
            prog_label.markdown(
                f"<div style='font-size:12px;color:#666;'>Frame {frame_count} / {total_frames} &nbsp;·&nbsp; {progress*100:.1f}%</div>",
                unsafe_allow_html=True
            )
            
            video_ph.image(annotated, channels="RGB", use_column_width=True)

            if not data:
                continue

            # Parse
            hazards   = data.get("active_hazards", [])
            scene     = data.get("scene_type", "unknown")
            raw_wx    = data.get("weather", "clear").lower()
            weather   = ("cloudy" if any(w in raw_wx for w in ["cloud","overcast"]) else
                         "rain"   if "rain" in raw_wx else
                         "fog"    if "fog"  in raw_wx else
                         "night"  if "night" in raw_wx else "clear")
            conf      = float(data.get("confidence", 0.5))
            steer     = float(data.get("steering", 0.0))
            throttle  = float(data.get("throttle", 0.5))
            brake     = float(data.get("brake", 0.0))
            speed_rec = int(data.get("speed_recommendation", 50))
            reasoning = data.get("reasoning", "")

            total_hazards += len(hazards)

            # ── Consistency Index ─────────────────────────────────────────────
            penalty = 0.0

            # C1: VLM says hazard but YOLO found nothing
            if hazards and not detections:
                penalty += 0.35

            # C2: YOLO found objects but VLM said road is clear when it should brake
            if detections and not hazards and brake > 0.5:
                penalty += 0.20

            # C3: VLM says pedestrian hazard but YOLO found no person
            vlm_says_person = any("pedestrian" in h.lower() or "person" in h.lower() for h in hazards)
            yolo_has_person = "person" in yolo_labels
            if vlm_says_person and not yolo_has_person:
                penalty += 0.40

            # C4: Physical contradiction — braking and accelerating simultaneously
            if brake > 0.4 and throttle > 0.5:
                penalty += 0.25

            # C5: VLM low confidence but commanding aggressive speed
            if conf < 0.4 and speed_rec > 80:
                penalty += 0.10

            # C6: Temporal Control Jitter (LLMs are notoriously bad at smooth continuous control)
            if frame_count > 1:
                if abs(steer - prev_steer) > 0.3:
                    penalty += 0.15  # Jerky steering
                if abs(throttle - prev_throttle) > 0.4:
                    penalty += 0.15  # Jerky acceleration

            prev_steer = steer
            prev_throttle = throttle

            consistency = max(0.0, round(1.0 - penalty, 3))
            if penalty > 0:
                total_inconsistencies += 1

            # ── Telemetry Card ────────────────────────────────────────────────
            scene_badge = f"<span class='badge badge-blue'>{scene.upper()}</span>"
            wx_badge    = f"<span class='badge badge-yellow'>{weather.upper()}</span>" if weather != "clear" else ""
            hz_badge    = (f"<span class='badge badge-red'>{len(hazards)} HAZARD{'S' if len(hazards)!=1 else ''}</span>"
                           if hazards else "<span class='badge badge-green'>CLEAR</span>")
            yolo_badge  = f"<span class='badge badge-purple'>YOLO: {len(detections)} OBJ</span>"

            cons_color = "#76B900" if consistency > 0.85 else "#FFD700" if consistency > 0.70 else "#FF4B4B"

            tel_ph.markdown(f"""
            <div class="metric-card">
              <div style="margin-bottom:10px;">{scene_badge}{wx_badge}{hz_badge}{yolo_badge}</div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
                <div><div class="metric-label">YOLO Time</div><div class="metric-value">{yolo_time*1000:.0f}<span style="font-size:14px"> ms</span></div></div>
                <div><div class="metric-label">NIM Latency</div><div class="metric-value">{vlm_time:.2f}<span style="font-size:14px"> s</span></div></div>
                <div><div class="metric-label">Model Confidence</div><div class="metric-value">{conf*100:.0f}%</div></div>
                <div><div class="metric-label">Consistency</div>
                  <div class="metric-value" style="color:{cons_color};">{consistency:.3f}</div></div>
              </div>
              <div style="margin-top:10px;font-size:11px;color:#444;">NIM Model: {selected_model_name}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Scene Log ─────────────────────────────────────────────────────
            yolo_str   = ", ".join(f"{d['label']} ({d['confidence']:.0%})" for d in detections) if detections else "No objects"
            hazard_str = ", ".join(hazards) if hazards else "None"

            trace_ph.markdown(f"""
            <div class="trace-box">
              <span style="color:#555;">[Frame {frame_count}]</span><br>
              <span style="color:#CC88FF;">[YOLO]</span> {yolo_str}<br>
              <span style="color:#FF4B4B;">[HAZARD]</span> {hazard_str}<br>
              <span style="color:#C0C0C0;">[DECISION]</span> {reasoning}<br>
              <span style="color:{cons_color};">[CONSISTENCY]</span> <b>{consistency:.3f}</b>
              {"&nbsp;&nbsp;<span style='color:#FF4B4B; font-size:11px;'>Contradiction detected</span>" if penalty > 0 else ""}
            </div>
            """, unsafe_allow_html=True)

            # ── Actuator Outputs ──────────────────────────────────────────────
            steer_dir = "Left" if steer < -0.05 else ("Right" if steer > 0.05 else "Straight")
            with steer_ph.container():
                st.markdown("<div class='metric-label'>Steering</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-value'>{steer_dir}</div><div class='metric-sub'>{steer:+.3f} normalized</div>", unsafe_allow_html=True)
                st.progress((steer + 1.0) / 2.0)
            with throttle_ph.container():
                st.markdown("<div class='metric-label'>Throttle</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-value'>{throttle*100:.0f}%</div><div class='metric-sub'>Acceleration command</div>", unsafe_allow_html=True)
                st.progress(float(throttle))
            with brake_ph.container():
                bc = "#FF4B4B" if brake > 0.5 else "#76B900"
                st.markdown("<div class='metric-label'>Brake</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-value' style='color:{bc};'>{brake*100:.0f}%</div><div class='metric-sub'>Braking force command</div>", unsafe_allow_html=True)
                st.progress(float(brake))

            # ── Chart ────────────────────────────────────────────────────────
            history.loc[len(history)] = {
                "Consistency Index": consistency,
                "VLM Confidence":    round(conf, 3),
                "YOLO Objects":      len(detections)
            }
            chart_ph.line_chart(history[["Consistency Index", "VLM Confidence"]], height=200)

            prev_context = (
                f"YOLO detected: {', '.join(yolo_labels) if yolo_labels else 'nothing'}. "
                f"Scene: {scene}, weather: {weather}. "
                f"VLM decision: {reasoning}"
            )

        cap.release()
        try:
            os.remove(temp_path)
        except:
            pass

        progress_bar.progress(1.0)
        prog_label.markdown("<div style='font-size:12px;color:#76B900;'>Analysis complete.</div>", unsafe_allow_html=True)

        # ── POST-MISSION REPORT ───────────────────────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Post-Mission Analysis Report</div>", unsafe_allow_html=True)

        avg_vlm     = total_latency / decisions_made if decisions_made > 0 else 0
        avg_yolo    = (yolo_latency / decisions_made * 1000) if decisions_made > 0 else 0
        avg_cons    = history["Consistency Index"].mean() if len(history) > 0 else 0
        consist_pct = (decisions_made - total_inconsistencies) / decisions_made * 100 if decisions_made > 0 else 0

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Frames Analyzed",         f"{decisions_made}")
        r2.metric("Hazards Detected",         f"{total_hazards}")
        r3.metric("NIM Avg Latency",          f"{avg_vlm:.2f}s")
        r4.metric("Consistent Frames",        f"{consist_pct:.1f}%")

        r5, r6, r7, r8 = st.columns(4)
        r5.metric("YOLO Avg Speed",           f"{avg_yolo:.0f}ms")
        r6.metric("Avg Consistency Index",    f"{avg_cons:.3f}")
        r7.metric("Contradictions Found",     f"{total_inconsistencies}")
        r8.metric("Perception Model",         "YOLOv8n")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("<div class='section-header'>Consistency Index — Per Frame</div>", unsafe_allow_html=True)
            st.bar_chart(history["Consistency Index"], height=200)
        with col_b:
            st.markdown("<div class='section-header'>Objects Detected by YOLO — Per Frame</div>", unsafe_allow_html=True)
            st.bar_chart(history["YOLO Objects"], height=200)

        # Diagnosis
        if avg_cons < 0.75:
            dc = "#FF4B4B"
            diagnosis = (
                f"The {selected_model_name} reasoning model shows significant inconsistency with YOLOv8 ground-truth detections "
                f"(avg consistency: {avg_cons:.3f}, contradictions in {total_inconsistencies}/{decisions_made} frames). "
                f"This demonstrates that general-purpose VLMs, even at 90B parameters, cannot reliably plan from visual input "
                f"without domain-specific fine-tuning — validating the need for a purpose-trained VLA."
            )
        elif avg_cons < 0.90:
            dc = "#FFD700"
            diagnosis = (
                f"The model shows moderate consistency with YOLO detections (avg: {avg_cons:.3f}). "
                f"{total_inconsistencies} reasoning contradictions detected. "
                f"A domain-fine-tuned VLA would significantly reduce these gaps."
            )
        else:
            dc = "#76B900"
            diagnosis = (
                f"Strong consistency between YOLO perception and NIM reasoning (avg: {avg_cons:.3f}). "
                f"Residual contradictions: {total_inconsistencies}. "
                f"Evaluation on edge-case scenarios (night, rain, occlusion) recommended for a complete assessment."
            )

        st.markdown(f"""
        <div class="metric-card" style="margin-top:16px; border-left: 3px solid {dc};">
          <div class="metric-label">System Diagnosis</div>
          <div style="font-size:14px; color:#C0C0C0; margin-top:8px; line-height:1.7;">{diagnosis}</div>
          <div style="font-size:11px; color:#444; margin-top:10px;">
            Perception: YOLOv8 Nano (CPU) &nbsp;·&nbsp; Reasoning: {selected_model_name} &nbsp;·&nbsp; Frames: {decisions_made}
          </div>
        </div>
        """, unsafe_allow_html=True)
