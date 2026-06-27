<div align="center">
  <h1>SafeVLA: Deterministic Cross-Validation for Vision-Language-Action Models in Autonomous Driving</h1>
  <h3>A Hybrid Edge-Cloud Architecture Bridging Probabilistic LLMs with Deterministic Sensor Physics</h3>
  <p><strong>Lead Researcher & Developer: Salman Farsi</strong></p>
</div>

<p align="center">
  <em>Addressing the "black box" safety flaws of pure end-to-end VLA models by introducing a real-time mathematical validation layer between Cloud-based Semantic Reasoning and Edge-based Spatial Perception.</em>
</p>

---

## 🎥 System Demonstration

*(Real-time processing of dashcam telemetry. The VLA reasoning engine is actively cross-checked against local YOLO bounding box physics.)*

![VLA Demo Video](vla_demo.gif)

*(The GIF above autoplays directly in your browser, demonstrating the real-time Dashboard).*

## 🧠 Abstract & Research Motive
Recent advancements in Vision-Language Models (VLMs) have catalyzed the development of Vision-Language-Action (VLA) architectures for autonomous robotics (e.g., Google RT-2). However, deploying purely end-to-end (E2E) VLAs introduces unacceptable safety risks:
1. **Unbounded Hallucinations:** Probabilistic VLMs can invent hazards or confidently ignore vulnerable pedestrians.
2. **Temporal Discontinuity:** LLMs lack inherent continuous control stability, resulting in erratic, high-frequency oscillations in steering and throttle commands (Control Jitter).

**SafeVLA** proposes a **Modular VLA Framework** to solve this. By separating spatial perception (Edge) from semantic planning (Cloud), we establish a **Deterministic Safety Supervisor**. This system calculates a real-time *Consistency Index*, heavily penalizing the VLM when its output mathematically contradicts the physical reality of the edge sensors.

---

## 🏗 System Architecture & Implementation Details

### 1. The Edge: Deterministic Spatial Perception
*   **Model:** `YOLOv4-tiny` deployed via `OpenCV DNN` (CPU-optimized for hardware-agnostic edge simulation).
*   **Coordinate Normalization:** Raw pixel coordinates are mathematically mapped to a normalized 0-1000 coordinate grid space (`norm_coords`). This ensures the logic remains robust regardless of the input video's aspect ratio or resolution.
*   **Physics-Aware Depth Thresholding:** The pipeline calculates the bounding box area as a percentage of the total screen space. Crucially, it applies **class-specific dynamic scaling**: a `person` or `bicycle` occupying just 0.8% of the visual field triggers an immediate "close" hazard, whereas a `car` or `truck` requires a >3% threshold. This prevents phantom hazards while maintaining extreme safety for vulnerable objects.
*   **Intersection Logic:** Hardcoded rules explicitly map horizontal positioning (`cx` coordinates <38% or >62%) to "cross-traffic" behavior. This enables the VLM to correctly brake for cars crossing intersections, while safely ignoring cars parked parallel to the ego vehicle.

### 2. The Cloud: Semantic Reasoning Engine
*   **Model:** **Llama 3.2 Vision (11B/90B)** hosted on **NVIDIA NIM (Inference Microservices)**.
*   **Latency Optimization:** Sending 1280px raw frames as base64 strings to cloud APIs induces unacceptable 10-15s latency spikes. This dashboard mathematically compresses the payload before transmission: it scales the annotated frame down to a 512px max dimension and applies 50% JPEG quality degradation. This slashes the network payload by >70%, dropping VLM inference latency to ~3 seconds while preserving critical semantic context for the H100 GPU clusters.
*   **Asynchronous UI Rendering:** The Streamlit loop is designed to immediately push the Edge YOLO feed to the display *before* executing the blocking NIM network request. This guarantees the user interface never freezes and maintains frame-accurate synchronization with the telemetry log.

### 3. The Supervisor: 6-Point Consistency Validation
The core of the project. The dashboard mathematically enforces rigid safety constraints against the VLM's JSON output per frame, utilizing `st.session_state` to track temporal memory:
1. **Hallucinated Hazards:** VLM declares a hazard without corresponding Edge bounding boxes.
2. **Phantom Braking:** VLM commands severe braking when the normalized path is clear.
3. **Reality Neglect:** YOLO detects proximal objects; VLM ignores them and commands acceleration.
4. **Vulnerable Object Neglect:** Edge detects `person` or `bicycle`; VLM fails to flag them.
5. **Confidence Delta:** VLM reports internal confidence <0.4 but outputs aggressive speed commands.
6. **Temporal Jitter Check:** Analyzes $\Delta$Steering and $\Delta$Throttle between consecutive frames (tracking the values in session memory). Oscillations exceeding safe mechanical limits (e.g., >0.3 steering change in one frame) trigger a rigid penalty.

---

## 🔬 Deep Dive: How the VLA Engine Works (Step-by-Step)
If you are wondering exactly how the code orchestrates this pipeline, here is the lifecycle of a single video frame:

### Step 1: Edge Ingestion & Bounding Box Math (`yolo_detector.py`)
1. The dashboard captures a high-resolution frame from the dashcam feed.
2. The frame is passed locally to OpenCV DNN running `YOLOv4-tiny`.
3. YOLO identifies all vehicles, pedestrians, and bikes. For each object, it calculates the bounding box coordinates `[x, y, w, h]`.
4. **Spatial Intelligence:** The code calculates the center point `(cx, cy)` of the box and normalizes it to a `0-1000` grid. It calculates the screen-space percentage `(w*h) / (frame_width*frame_height)`.
5. Using class-specific physical thresholds, the Edge classifies the object as `close` (immediate hazard), `mid-range` (monitoring), or `far` (safe).

### Step 2: Cloud Compression & Transmission (`nim_api.py`)
1. The dashboard takes the YOLO-annotated frame and shrinks it to a maximum dimension of `512px` and degrades the JPEG quality to 50%. This creates a tiny file size while preserving semantic context.
2. The compressed image is encoded into a `Base64` string.
3. A rigid JSON prompt is constructed, embedding both the Base64 image and the mathematical YOLO data (e.g., *"YOLO detected a car at 450,500 taking up 4% of the screen"*).
4. This payload is transmitted over the network to the **NVIDIA NIM** cloud cluster.

### Step 3: VLM Reasoning & Cross-Validation (`app.py`)
1. The NVIDIA Llama 3.2 Vision model analyzes the image and the YOLO text simultaneously. It outputs a structured JSON decision comprising a driving action (`steer`, `throttle`, `brake`) and a list of perceived hazards.
2. The Streamlit dashboard receives this JSON and instantly runs it through the **Consistency Index Engine**.
3. The engine cross-references the LLM's perceived hazards against YOLO's hard mathematical reality (The 6-Point Rules).
4. If a contradiction is detected (e.g. LLM hallucinates a hazard), a penalty is applied to the score, and the UI immediately flags a Contradiction Warning.
5. The final synchronized data (Video + Logs + Score) is flushed to the UI asynchronously.

---

## 📸 Interface Telemetry

### Mission Control Interface
A production-grade tracking interface built asynchronously using Streamlit to prevent rendering blocking during API transmission.
![Landing Page](landing.png)

### Real-Time Validation & Hybrid Feed
Observe the `[CONSISTENCY]` index dynamically tracking the LLM's adherence to the edge rules.
![Analyzing](analyzing.png)

### Post-Mission Diagnostic Report
A granular breakdown of the AI's driving logic, compiling total detected hallucinations and latency metrics.
![Analyzed Report](report.png)

---

## ⚙️ Deployment Instructions

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/imFARSI/VLA-Autonomous-Driving.git
   cd VLA-Autonomous-Driving
   ```

2. **Install Dependencies:**
   ```bash
   pip install streamlit opencv-python pandas requests
   ```
   *(Note: The perception module runs on pure OpenCV DNN, requiring zero CUDA/PyTorch dependencies for local deployment).*

3. **Configure NVIDIA NIM Authentication:**
   Inject your NVIDIA API Key into the environment to enable the cloud reasoning cluster.
   * **Windows:** `set NVIDIA_NIM_API_KEY=nvapi-...`
   * **Linux/Mac:** `export NVIDIA_NIM_API_KEY="nvapi-..."`

4. **Initialize the Control Center:**
   ```bash
   python -m streamlit run app.py
   ```
