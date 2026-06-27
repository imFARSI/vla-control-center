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

<div align="center">
  <video src="https://github.com/imFARSI/SafeVLA-Deterministic-Cross-Validation/raw/master/vla_demo.mp4" autoplay loop muted playsinline width="800"></video>
</div>

*(Note: If GitHub blocks the autoplay, you can click play on the video player above).*

## 🧠 Abstract & Research Motive
Recent advancements in Vision-Language Models (VLMs) have catalyzed the development of Vision-Language-Action (VLA) architectures for autonomous robotics (e.g., Google RT-2). However, deploying purely end-to-end (E2E) VLAs introduces unacceptable safety risks:
1. **Unbounded Hallucinations:** Probabilistic VLMs can invent hazards or confidently ignore vulnerable pedestrians.
2. **Temporal Discontinuity:** LLMs lack inherent continuous control stability, resulting in erratic, high-frequency oscillations in steering and throttle commands (Control Jitter).

**SafeVLA** proposes a **Modular VLA Framework** to solve this. By separating spatial perception (Edge) from semantic planning (Cloud), we establish a **Deterministic Safety Supervisor**. This system calculates a real-time *Consistency Index*, heavily penalizing the VLM when its output mathematically contradicts the physical reality of the edge sensors.

---

## 🏗 System Architecture & Implementation Details

### 1. The Edge: Deterministic Spatial Perception
*   **Model:** `YOLOv4-tiny` deployed via `OpenCV DNN` (CPU-optimized for hardware-agnostic edge simulation).
*   **Mechanics:** Analyzes raw frames in <50ms. Calculates normalized coordinate transformations (0-1000) and extracts screen-percentage area for dynamic scaling.
*   **Physics-Aware Thresholding:** Implements class-specific spatial thresholds. A pedestrian occupying 0.8% of the visual field triggers an immediate hazard, whereas a vehicle requires a 3% threshold, perfectly mirroring human depth perception priorities.

### 2. The Cloud: Semantic Reasoning Engine
*   **Model:** **Llama 3.2 Vision (11B/90B)** hosted on **NVIDIA NIM (Inference Microservices)**.
*   **Mechanics:** To bypass high latency associated with cloud vision APIs, the dashboard aggressively scales and compresses the annotated visual payload down to 512px before executing base64 encoding. This reduces network payload by >70% while preserving critical semantic context for the H100 GPU clusters.

### 3. The Supervisor: 6-Point Consistency Validation
The dashboard mathematically enforces rigid safety constraints against the VLM's output per frame:
1. **Hallucinated Hazards:** VLM declares a hazard without corresponding Edge bounding boxes.
2. **Phantom Braking:** VLM commands severe braking when the normalized path is clear.
3. **Reality Neglect:** YOLO detects proximal objects; VLM ignores them and commands acceleration.
4. **Vulnerable Object Neglect:** Edge detects `person` or `bicycle`; VLM fails to flag them.
5. **Confidence Delta:** VLM reports internal confidence <0.4 but outputs aggressive speed commands.
6. **Temporal Jitter Check:** Analyzes $\Delta$Steering and $\Delta$Throttle between consecutive frames. Oscillations exceeding safe mechanical limits trigger a rigid penalty.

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
   git clone https://github.com/imFARSI/SafeVLA-Deterministic-Cross-Validation.git
   cd SafeVLA-Deterministic-Cross-Validation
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
