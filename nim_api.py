import json
import requests

MODELS = {
    "Llama 3.2 90B Vision (Most Accurate)": "meta/llama-3.2-90b-vision-instruct",
    "Llama 3.2 11B Vision (Faster)": "meta/llama-3.2-11b-vision-instruct",
    "Microsoft Phi-3 Vision": "microsoft/phi-3-vision-128k-instruct",
}

def get_vlm_reasoning(api_key, base64_image, yolo_detections, previous_context="", model_id="meta/llama-3.2-11b-vision-instruct"):
    """
    Calls NVIDIA NIM Vision API.
    YOLO identifies objects, but the VLM actually looks at the image to confirm and reason.
    """
    url = "https://integrate.api.nvidia.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    if yolo_detections:
        yolo_summary = "; ".join(
            f"{d['label']} (conf: {d['confidence']:.0%}, position: {_position_label(d)})"
            for d in yolo_detections[:6]
        )
    else:
        yolo_summary = "No objects detected."

    prompt = f"""You are the PLANNING module of an autonomous vehicle system.
The PERCEPTION module (YOLOv8) has already analyzed this frame and identified these objects:

YOLO DETECTIONS: {yolo_summary}

Your job is ONLY to assess the driving situation and output safe driving commands.
STRICT RULES:
1. Cars or pedestrians that are "close center ahead" are immediate hazards.
2. IMPORTANT: Cars crossing the intersection from the "left" or "right" ARE hazards. If you are at an intersection or crosswalk and cross-traffic is moving in front of you, you MUST brake and declare a hazard.
3. Parked cars or objects far away outside your path are not hazards.
4. If the path is entirely clear, maintain speed (throttle 0.4-0.6).

Output ONLY a raw JSON object. No markdown. No extra text.

{{
  "active_hazards": ["list confirmed hazards from YOLO detections. Use [] if clear."],
  "scene_type": "urban | highway | intersection | rural",
  "reasoning": "One sentence: what is the most important action right now.",
  "confidence": 0.95,
  "steering": 0.0,
  "throttle": 0.5,
  "brake": 0.0,
  "speed_recommendation": 50
}}

IMPORTANT: For 'confidence', you must output a float between 0.0 and 1.0 reflecting how certain you are of this driving decision.

Previous frame context: {previous_context}
"""

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                    }
                ]
            }
        ],
        "max_tokens": 500,
        "temperature": 0.05
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        result_text = response.json()["choices"][0]["message"]["content"]

        start_idx = result_text.find('{')
        end_idx   = result_text.rfind('}') + 1
        if start_idx != -1 and end_idx > 0:
            return json.loads(result_text[start_idx:end_idx])
        return None
    except Exception as e:
        print(f"API Error: {e}")
        return None


def _position_label(det):
    """Returns a human-readable position of a detected object in the frame."""
    nx1, ny1, nx2, ny2 = det["norm_coords"]
    cx = (nx1 + nx2) / 2000.0
    box_area = ((nx2 - nx1) / 1000.0) * ((ny2 - ny1) / 1000.0)
    label = det.get("label", "")

    h_pos = "left" if cx < 0.38 else ("right" if cx > 0.62 else "center ahead")
    
    # A person or bike is physically smaller than a car.
    # If we use the car thresholds, a person would have to be literally 2 meters from the bumper to trigger "close".
    if label in ["person", "bicycle", "motorcycle"]:
        size = "close" if box_area > 0.008 else ("mid-range" if box_area > 0.002 else "far")
    elif label in ["traffic light", "stop sign"]:
        size = "close" if box_area > 0.005 else ("mid-range" if box_area > 0.001 else "far")
    else: # car, truck, bus
        size = "close" if box_area > 0.03 else ("mid-range" if box_area > 0.005 else "far")
    
    return f"{size} {h_pos}"
