import cv2
import numpy as np
import os

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CFG_PATH    = os.path.join(BASE_DIR, "yolov4-tiny.cfg")
WEIGHTS_PATH= os.path.join(BASE_DIR, "yolov4-tiny.weights")
NAMES_PATH  = os.path.join(BASE_DIR, "coco.names")

# COCO class IDs relevant to driving
DRIVING_CLASS_IDS = {0, 1, 2, 3, 5, 7, 9, 11}   # person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign

# Color palette per class (RGB for display)
CLASS_COLORS = {
    "person":        (255,  80,  80),
    "bicycle":       (255, 160,  80),
    "car":           (255, 165,  50),
    "motorcycle":    (255, 200, 100),
    "bus":           (255, 120,   0),
    "truck":         (220, 100,   0),
    "traffic light": (255, 215,   0),
    "stop sign":     (220,   0,   0),
    "default":       (200, 200, 200),
}

_net   = None
_names = None
_output_layers = None

def _load_model():
    global _net, _names, _output_layers
    if _net is not None:
        return

    with open(NAMES_PATH) as f:
        _names = [line.strip() for line in f.readlines()]

    _net = cv2.dnn.readNetFromDarknet(CFG_PATH, WEIGHTS_PATH)
    _net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    _net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layer_names = _net.getLayerNames()
    _output_layers = [layer_names[i - 1] for i in _net.getUnconnectedOutLayers().flatten()]


def detect_objects(frame_rgb, confidence_threshold=0.35, nms_threshold=0.45):
    """
    Runs YOLOv4-tiny on a frame using OpenCV DNN.
    Returns a list of dicts: {label, confidence, x1, y1, x2, y2, norm_coords}
    """
    _load_model()
    h, w = frame_rgb.shape[:2]

    # Prepare blob
    blob = cv2.dnn.blobFromImage(
        cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
        1 / 255.0, (416, 416), swapRB=False, crop=False
    )
    _net.setInput(blob)
    layer_outputs = _net.forward(_output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            cls_id = int(np.argmax(scores))
            conf   = float(scores[cls_id])

            if cls_id not in DRIVING_CLASS_IDS or conf < confidence_threshold:
                continue

            cx, cy, bw, bh = detection[:4]
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(conf)
            class_ids.append(cls_id)

    # Non-maximum suppression
    indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)

    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            x1, y1, bw, bh = boxes[i]
            x2, y2 = x1 + bw, y1 + bh
            label = _names[class_ids[i]] if class_ids[i] < len(_names) else "unknown"
            conf  = round(confidences[i], 3)

            norm = [
                max(0, int((x1 / w) * 1000)),
                max(0, int((y1 / h) * 1000)),
                min(1000, int((x2 / w) * 1000)),
                min(1000, int((y2 / h) * 1000)),
            ]

            detections.append({
                "label":       label,
                "confidence":  conf,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "norm_coords": norm,
            })

    # Sort by area descending (largest = closest to camera)
    detections.sort(key=lambda d: (d["x2"]-d["x1"])*(d["y2"]-d["y1"]), reverse=True)
    return detections


def annotate_frame(frame_rgb, detections):
    """Draws professional bounding boxes on the frame."""
    frame = frame_rgb.copy()

    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        label = det["label"]
        conf  = det["confidence"]
        color = CLASS_COLORS.get(label, CLASS_COLORS["default"])

        # Semi-transparent fill
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, 0.10, frame, 0.90, 0)

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Corner markers
        corner = min(18, max(6, (x2-x1)//5), max(6, (y2-y1)//5))
        for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame, (cx,cy), (cx+dx*corner, cy), color, 2)
            cv2.line(frame, (cx,cy), (cx, cy+dy*corner), color, 2)

        # Label pill
        text = f" {label.upper()} {conf:.0%} "
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ly = y1 - 6 if y1 > th + 10 else y2 + th + 8
        cv2.rectangle(frame, (x1, ly-th-4), (x1+tw, ly+2), color, -1)
        cv2.putText(frame, text, (x1, ly-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0,0,0), 1, cv2.LINE_AA)

    return frame


def load_yolo():
    """Pre-loads the model so first inference isn't slow."""
    _load_model()
    return _net
