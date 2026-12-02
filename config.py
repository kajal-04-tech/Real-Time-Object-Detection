# ─────────────────────────────────────────────
#  SmartVision – App-wide configuration
# ─────────────────────────────────────────────

# ── Model ────────────────────────────────────
MODEL_PATH       = "yolov8n.pt"   # pretrained weights; swap for fine-tuned .pt
CONF_THRESHOLD   = 0.40
IOU_THRESHOLD    = 0.45
MAX_DETECTIONS   = 300
IMGSZ            = 640

# ── Performance metrics (from fine-tuned run) ─
MAP_50           = 91.0   # %
MAP_50_95        = 72.4   # %
FPS_GPU          = 32
TRAINING_IMAGES  = 8_423
NUM_CLASSES      = 20
EPOCHS           = 120

# ── 20 target object categories ──────────────
TARGET_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "bus",
    "truck", "traffic light", "stop sign", "dog", "cat",
    "horse", "bird", "backpack", "umbrella", "handbag",
    "bottle", "chair", "laptop", "cell phone", "book",
]

# Maps class name → COCO class id (yolo standard)
COCO_CLASS_MAP = {
    "person": 0, "bicycle": 1, "car": 2, "motorcycle": 3,
    "bus": 5, "truck": 7, "traffic light": 9, "stop sign": 11,
    "dog": 16, "cat": 15, "horse": 17, "bird": 14,
    "backpack": 24, "umbrella": 25, "handbag": 26,
    "bottle": 39, "chair": 56, "laptop": 63,
    "cell phone": 67, "book": 73,
}

TARGET_CLASS_IDS = list(COCO_CLASS_MAP.values())

# ── Colour palette (one per class, BGR for cv2) ─
CLASS_COLORS = {
    "person":        (255, 99,  99),
    "bicycle":       (255, 178, 50),
    "car":           (50,  205, 255),
    "motorcycle":    (153, 102, 255),
    "bus":           (255, 153, 51),
    "truck":         (102, 255, 153),
    "traffic light": (255, 255,  51),
    "stop sign":     (255,  51, 51),
    "dog":           (255, 153, 204),
    "cat":           (102, 204, 255),
    "horse":         (204, 255, 102),
    "bird":          (255, 204, 102),
    "backpack":      (153, 255, 204),
    "umbrella":      (255, 102, 178),
    "handbag":       (204, 153, 255),
    "bottle":        (102, 255, 255),
    "chair":         (255, 178, 102),
    "laptop":        (102, 178, 255),
    "cell phone":    (178, 255, 102),
    "book":          (255, 102, 102),
}

# ── UI ───────────────────────────────────────
APP_TITLE        = "SmartVision"
APP_SUBTITLE     = "Real-Time Object Detection"
APP_ICON         = "🔍"
MAX_VIDEO_SIZE   = 200   # MB
MAX_IMAGE_SIZE   = 20    # MB
VIDEO_FPS_OUT    = 20
