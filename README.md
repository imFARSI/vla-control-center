<div align="center">
  <h1>🚗 VLA Autonomous Control Center</h1>
  <h3>Hybrid Edge-Cloud Vision-Language-Action Pipeline</h3>
  <p><strong>Developed by Salman Farsi</strong></p>
</div>

<p align="center">
  <em>A deterministic safety validation engine that cross-references Cloud LLM reasoning against Local Edge perception to solve autonomous driving hallucinations.</em>
</p>

---

## 🎥 Project Demo

*(The video below demonstrates the real-time VLA dashboard processing dashcam footage, identifying hazards, and catching AI hallucinations.)*

<div align="center">
  <video src="VLA%20PROJECT%20DEMO%20VIDEO.mp4" width="800" controls></video>
</div>

## 🧠 The Motive
Large Language Models (LLMs) and Vision-Language Models (VLMs) possess incredible semantic reasoning capabilities, making them highly attractive for autonomous driving. However, **Pure End-to-End VLAs are black boxes** that suffer from two critical safety flaws:
1. **Hallucinations:** They can confidently declare the road is clear when it isn't, or panic over non-existent hazards.
2. **Temporal Jitter:** They struggle with smooth, continuous control, resulting in erratic steering and throttle commands across frames.

**The Solution:** This project introduces a **Modular VLA Pipeline**. By offloading semantic reasoning to the Cloud (NVIDIA NIM) and deterministic spatial perception to the Edge (YOLO), we can build a mathematical "Consistency Index" that cross-validates the AI's driving plan against raw physics. If the AI hallucinates or jerks the controls, the system catches it, drops the trust score, and overrides it.

---

## 🏗 Architecture & Tech Stack

This project was built using a Hybrid Edge-Cloud architecture to mimic how modern autonomous vehicles balance compute constraints.

*   **[Perception] The Edge:** `YOLOv4-tiny` running locally via **OpenCV DNN**. This processes frames in milliseconds on the CPU, guaranteeing zero-latency object detection. It is responsible for deterministic math (bounding boxes, class categorization, and distance scaling).
*   **[Planning] The Cloud:** **NVIDIA NIM (Inference Microservices)**. The dashboard dynamically scales and compresses the visual feed and transmits it alongside YOLO's metadata to NVIDIA's H100 cloud clusters running **Llama 3.2 Vision**. 
*   **[Validation] The Dashboard:** Built in **Streamlit**. It acts as the "Safety Supervisor", calculating real-time penalties if the NVIDIA VLM contradicts the local YOLO sensor data.

---

## 📸 Interface Showcase

### 1. The Landing Page
A premium, dark-mode command center ready to ingest dashcam footage.
![Landing Page](landing%20page.png)

### 2. Live Telemetry & Analysis
Real-time tracking of Edge Perception vs. Cloud Reasoning. Note the Consistency Index actively monitoring the AI's logic.
![Analyzing](LANDING%20PAGE%20WITH%20ANALYZING%20IMAGE.png)

### 3. Post-Mission Diagnostic Report
A comprehensive breakdown of the AI's performance, including total contradictions detected and hazard accuracy.
![Analyzed Report](ANALYZED%20REPORT.png)

---

## ⚙️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/FARSI/vla-control-center.git
   cd vla-control-center
   ```

2. **Install requirements:**
   ```bash
   pip install streamlit opencv-python pandas requests
   ```
   *(Note: This project deliberately uses OpenCV DNN instead of PyTorch to ensure 100% stable local edge deployment across any hardware).*

3. **Set your NVIDIA API Key:**
   Export your NVIDIA NIM key as an environment variable to allow cloud reasoning:
   * **Windows (Command Prompt):** `set NVIDIA_NIM_API_KEY=nvapi-your-key-here`
   * **Mac/Linux:** `export NVIDIA_NIM_API_KEY="nvapi-your-key-here"`

4. **Run the Dashboard:**
   ```bash
   python -m streamlit run app.py
   ```

## 🛡️ The 6-Point Consistency Engine
To validate the VLM, the dashboard mathematically enforces 6 strict rules per frame:
1. **Hallucinated Hazards:** VLM declares hazard, but YOLO sees nothing.
2. **Phantom Braking:** VLM commands brake, but YOLO sees an empty road.
3. **Ignoring Reality:** YOLO sees multiple close objects, but VLM commands full throttle.
4. **Vulnerable Object Neglect:** YOLO detects a pedestrian/bicycle, but VLM declares 0 hazards.
5. **Dangerous Guessing:** VLM admits low confidence (<40%) but commands high speed (>80).
6. **Temporal Control Jitter:** VLM abruptly jerks steering or throttle between consecutive frames.

---
*Built to push the boundaries of Safe Autonomous AI.*
