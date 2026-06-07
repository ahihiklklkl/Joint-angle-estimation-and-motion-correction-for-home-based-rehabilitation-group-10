"""
Rehabilitation Monitoring: A Computer Vision-Based Assistive System
Đặng Anh Khôi & Trịnh Đức Hiển — Hanoi University of Science and Technology

Usage:
    python rehab_monitor.py [--exercise EXERCISE] [--camera INDEX] [--model lite|full]

    EXERCISE : squat, bicep_curl, shoulder_press  (default: squat)
    CAMERA   : webcam device index               (default: 0)
    MODEL    : lite = faster, full = more accurate (default: lite)

Controls:
    Q / ESC  — quit
    S        — cycle exercise
    R        — reset reps
    P        — pause / resume
    H        — show / hide exercise instructions
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import time
import argparse
import collections
import urllib.request
import os
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────
#  MODEL CONFIG
# ─────────────────────────────────────────────

MODEL_CONFIGS = {
    "lite": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
    "full": (
        "pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    ),
}

def ensure_model(model_key: str) -> str:
    path, url = MODEL_CONFIGS[model_key]
    if os.path.exists(path):
        return path
    print(f"[INFO] Downloading pose model (~7 MB) → {path}")
    try:
        urllib.request.urlretrieve(url, path)
        print("[INFO] Model downloaded OK")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}\n  Manual: {url}")
        raise SystemExit(1)
    return path


# ─────────────────────────────────────────────
#  EXERCISE CONFIGURATION
# ─────────────────────────────────────────────

class ExerciseMode(Enum):
    SQUAT          = "Squat"
    BICEP_CURL     = "Bicep Curl"
    SHOULDER_PRESS = "Shoulder Press"

@dataclass
class ExerciseConfig:
    name:             str
    joint_a:          int
    joint_b:          int   # vertex — angle measured here
    joint_c:          int
    down_thresh:      float # angle below which joint is in "curled/down" position
    up_thresh:        float # angle above which joint is in "extended/up" position
    min_safe:         float
    max_safe:         float
    align_joints:     Optional[tuple] = None
    align_thresh:     float = 25.0
    cue_down:         str = "Go down"
    cue_up:           str = "Come up"
    cue_correct:      str = "Good form!"
    cue_error:        str = "Adjust posture"
    alt_joint_a:      Optional[int] = None   # fallback side (auto-selected by visibility)
    alt_joint_b:      Optional[int] = None
    alt_joint_c:      Optional[int] = None
    alt_align_joints: Optional[tuple] = None
    instructions:     tuple = ()

_L = mp_vision.PoseLandmark

EXERCISES = {
    ExerciseMode.SQUAT: ExerciseConfig(
        name         = "Squat",
        joint_a      = _L.LEFT_HIP,
        joint_b      = _L.LEFT_KNEE,
        joint_c      = _L.LEFT_ANKLE,
        alt_joint_a  = _L.RIGHT_HIP,
        alt_joint_b  = _L.RIGHT_KNEE,
        alt_joint_c  = _L.RIGHT_ANKLE,
        down_thresh  = 100,
        up_thresh    = 160,
        min_safe     = 65,
        max_safe     = 175,
        align_joints     = (_L.LEFT_SHOULDER,  _L.LEFT_HIP,  _L.LEFT_KNEE),
        alt_align_joints = (_L.RIGHT_SHOULDER, _L.RIGHT_HIP, _L.RIGHT_KNEE),
        align_thresh = 30,
        cue_down     = "Bend knees",
        cue_up       = "Stand up",
        cue_correct  = "Great depth!",
        cue_error    = "Keep back straight",
        instructions = (
            "POSITION  Stand sideways to the camera (left OR right side)",
            "          Step back until head-to-feet are fully in frame",
            "          Feet shoulder-width apart, toes slightly out",
            "",
            "MOVEMENT  Bend knees and lower hips — thighs parallel to floor",
            "          Keep chest up and back straight throughout",
            "          Push through heels to stand back up",
            "",
            "TIP       If not detected: move further back, ensure good lighting",
        ),
    ),
    ExerciseMode.BICEP_CURL: ExerciseConfig(
        name         = "Bicep Curl",
        joint_a      = _L.RIGHT_SHOULDER,
        joint_b      = _L.RIGHT_ELBOW,
        joint_c      = _L.RIGHT_WRIST,
        alt_joint_a  = _L.LEFT_SHOULDER,
        alt_joint_b  = _L.LEFT_ELBOW,
        alt_joint_c  = _L.LEFT_WRIST,
        down_thresh  = 55,    # arm fully curled
        up_thresh    = 150,   # arm fully extended
        min_safe     = 20,
        max_safe     = 175,
        cue_down     = "Lower arm",
        cue_up       = "Curl up",
        cue_correct  = "Full range!",
        cue_error    = "Keep elbow still",
        instructions = (
            "POSITION  Face the camera or stand at a slight angle",
            "          Upper body visible from waist up",
            "          Hold weight in one hand — system picks the visible arm",
            "",
            "MOVEMENT  Start with arm fully extended at your side",
            "          Curl weight up toward shoulder, keeping elbow still",
            "          Lower fully before the next rep",
            "",
            "TIP       [L] / [R] in the header shows which arm is tracked",
        ),
    ),
    ExerciseMode.SHOULDER_PRESS: ExerciseConfig(
        name         = "Shoulder Press",
        joint_a      = _L.RIGHT_ELBOW,
        joint_b      = _L.RIGHT_SHOULDER,
        joint_c      = _L.RIGHT_HIP,
        down_thresh  = 80,
        up_thresh    = 155,
        min_safe     = 55,
        max_safe     = 182,
        align_joints = (_L.RIGHT_ELBOW, _L.RIGHT_SHOULDER, _L.LEFT_SHOULDER),
        align_thresh = 30,
        cue_down     = "Lower weights",
        cue_up       = "Press overhead",
        cue_correct  = "Arms straight!",
        cue_error    = "Align elbows",
        instructions = (
            "POSITION  Face the camera directly",
            "          Full upper body visible — step back if needed",
            "          Hold weights at shoulder height to start",
            "",
            "MOVEMENT  Press weights straight up until arms are extended",
            "          Lower with control back to shoulder height",
            "          Keep core tight, avoid arching lower back",
            "",
            "TIP       Elbows should stay roughly in line with shoulders",
        ),
    ),
}


# ─────────────────────────────────────────────
#  ADAPTIVE EMA FILTER
# ─────────────────────────────────────────────

class AdaptiveEMA:
    def __init__(self, base_alpha=0.35, sensitivity=0.05):
        self.base_alpha  = base_alpha
        self.sensitivity = sensitivity
        self.value: Optional[float] = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
            return x
        delta      = abs(x - self.value)
        alpha      = min(0.95, self.base_alpha + self.sensitivity * delta)
        self.value = alpha * x + (1 - alpha) * self.value
        return self.value


# ─────────────────────────────────────────────
#  FSM REP COUNTER
# ─────────────────────────────────────────────

class FSMState(Enum):
    START = auto()
    DOWN  = auto()
    UP    = auto()

class RepCounter:
    def __init__(self, config: ExerciseConfig):
        self.cfg     = config
        self.state   = FSMState.START
        self.reps    = 0
        self.quality_history = collections.deque(maxlen=20)
        self.current_quality = 100.0

    def reset(self):
        self.state   = FSMState.START
        self.reps    = 0
        self.quality_history.clear()
        self.current_quality = 100.0

    def update(self, angle: float, posture_ok: bool) -> str:
        cfg = self.cfg
        cue = ""
        if self.state == FSMState.START:
            if angle > cfg.up_thresh:
                self.state = FSMState.UP
                cue = cfg.cue_down
        elif self.state == FSMState.UP:
            cue = cfg.cue_down
            if angle < cfg.down_thresh:
                self.state = FSMState.DOWN
                cue = cfg.cue_up
        elif self.state == FSMState.DOWN:
            cue = cfg.cue_up
            if angle > cfg.up_thresh:
                self.state = FSMState.UP
                self.reps += 1
                q = 100.0 if posture_ok else 60.0
                self.quality_history.append(q)
                self.current_quality = float(np.mean(self.quality_history))
                cue = cfg.cue_correct if posture_ok else cfg.cue_error
        return cue

    def rep_progress(self, angle: float) -> float:
        """0.0 = extended/up position, 1.0 = curled/down position."""
        span = self.cfg.up_thresh - self.cfg.down_thresh
        if abs(span) < 1e-6:
            return 0.0
        return float(np.clip((self.cfg.up_thresh - angle) / span, 0.0, 1.0))

    @property
    def quality_color(self):
        q = self.current_quality
        if q >= 80:  return (0, 220, 100)
        if q >= 55:  return (0, 180, 255)
        return (50, 50, 255)


# ─────────────────────────────────────────────
#  TREMOR DETECTOR
# ─────────────────────────────────────────────

class TremorDetector:
    WINDOW    = 15
    THRESHOLD = 12.0

    def __init__(self):
        self.angles = collections.deque(maxlen=self.WINDOW)
        self.times  = collections.deque(maxlen=self.WINDOW)

    def update(self, angle: float, ts: float) -> float:
        self.angles.append(angle)
        self.times.append(ts)
        if len(self.angles) < 3:
            return 0.0
        diffs = [abs(self.angles[i] - self.angles[i-1]) for i in range(1, len(self.angles))]
        dt    = (self.times[-1] - self.times[0]) / max(len(self.times) - 1, 1)
        return float(np.mean(diffs) / max(dt, 1e-3))


# ─────────────────────────────────────────────
#  BIOMECHANICS
# ─────────────────────────────────────────────

def calculate_angle(a, b, c) -> float:
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc  = a - b, c - b
    nb, nc  = np.linalg.norm(ba), np.linalg.norm(bc)
    if nb < 1e-6 or nc < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (nb * nc), -1.0, 1.0))))


def lm_px(landmarks, idx, w, h):
    lm = landmarks[int(idx)]
    return (int(lm.x * w), int(lm.y * h))


def landmark_min_visibility(landmarks, *indices) -> float:
    return min(landmarks[int(i)].visibility for i in indices)


def select_joints(lms, config: ExerciseConfig):
    """Returns (ja, jb, jc, align_joints) using the more-visible side."""
    if config.alt_joint_a is None:
        return config.joint_a, config.joint_b, config.joint_c, config.align_joints
    pv = landmark_min_visibility(lms, config.joint_a, config.joint_b, config.joint_c)
    av = landmark_min_visibility(lms, config.alt_joint_a, config.alt_joint_b, config.alt_joint_c)
    if av > pv + 0.1:
        return config.alt_joint_a, config.alt_joint_b, config.alt_joint_c, config.alt_align_joints
    return config.joint_a, config.joint_b, config.joint_c, config.align_joints


def check_posture(landmarks, align_joints, align_thresh: float, w, h) -> bool:
    if align_joints is None:
        return True
    a = lm_px(landmarks, align_joints[0], w, h)
    b = lm_px(landmarks, align_joints[1], w, h)
    c = lm_px(landmarks, align_joints[2], w, h)
    ang = calculate_angle(a, b, c)
    return ang <= align_thresh or ang >= (180 - align_thresh)


# ─────────────────────────────────────────────
#  DRAWING
# ─────────────────────────────────────────────

NC = {
    "cyan":   (255, 220,  40),
    "green":  ( 60, 230,  60),
    "yellow": ( 20, 220, 255),
    "red":    ( 50,  50, 255),
    "white":  (240, 240, 240),
    "grey":   (110, 110, 110),
    "orange": (  0, 140, 255),
}

BODY_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),
    (23,25),(25,27),(24,26),(26,28),
    (27,31),(28,32),
]

def draw_skeleton(frame, landmarks, w, h, highlight=None):
    highlight = highlight or set()
    for a, b in BODY_CONNECTIONS:
        try:
            pa, pb = lm_px(landmarks, a, w, h), lm_px(landmarks, b, w, h)
            cv2.line(frame, pa, pb, NC["cyan"], 2, cv2.LINE_AA)
        except Exception:
            pass
    for idx in range(11, 33):
        try:
            pt     = lm_px(landmarks, idx, w, h)
            color  = NC["yellow"] if idx in highlight else NC["grey"]
            r      = 7 if idx in highlight else 4
            cv2.circle(frame, pt, r + 2, (0, 0, 0), -1)
            cv2.circle(frame, pt, r, color, -1)
        except Exception:
            pass


def draw_angle_arc(frame, vertex, angle, min_safe, max_safe, radius=55):
    safe  = min_safe <= angle <= max_safe
    color = NC["green"] if safe else NC["red"]
    cv2.ellipse(frame, vertex, (radius, radius), -90, 0, 180, (60,60,60), 8, cv2.LINE_AA)
    cv2.ellipse(frame, vertex, (radius, radius), -90, 0, int(np.clip(angle,0,180)), color, 8, cv2.LINE_AA)
    tx, ty = vertex[0] - 28, vertex[1] - radius - 12
    cv2.putText(frame, f"{int(angle)}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw_cue_centered(frame, h, w, cue: str, fsm_state: FSMState):
    if not cue:
        return
    font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 1.15, 2
    (tw, th), baseline = cv2.getTextSize(cue, font, scale, thick)
    cx = (w - tw) // 2
    cy = h // 2 - 50
    px, py = 28, 16
    x1, y1, x2, y2 = cx - px, cy - th - py, cx + tw + px, cy + baseline + py

    ov = frame.copy()
    cv2.rectangle(ov, (x1, y1), (x2, y2), (10, 10, 20), -1)
    cv2.addWeighted(ov, 0.68, frame, 0.32, 0, frame)

    bcol = {FSMState.UP: NC["cyan"], FSMState.DOWN: NC["orange"]}.get(fsm_state, NC["grey"])
    cv2.rectangle(frame, (x1, y1), (x2, y2), bcol, 2, cv2.LINE_AA)
    cv2.putText(frame, cue, (cx+2, cy+2), font, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(frame, cue, (cx,   cy),   font, scale, NC["white"], thick, cv2.LINE_AA)


def draw_rom_bar(frame, h, w, progress: float):
    bw, bh = 26, 200
    bx     = w - bw - 14
    bt     = (h - bh) // 2 - 20
    bb     = bt + bh
    cv2.rectangle(frame, (bx, bt), (bx + bw, bb), (28, 28, 28), -1)
    cv2.rectangle(frame, (bx, bt), (bx + bw, bb), (65, 65, 65), 1)
    fh = int(bh * progress)
    if fh > 0:
        col = NC["green"] if progress > 0.8 else NC["cyan"] if progress > 0.35 else NC["grey"]
        cv2.rectangle(frame, (bx, bb - fh), (bx + bw, bb), col, -1)
    cv2.putText(frame, f"{int(progress*100)}%",
                (bx - 4, bt - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, NC["white"], 1, cv2.LINE_AA)
    cv2.putText(frame, "ROM",
                (bx + 2, bb + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, NC["grey"], 1, cv2.LINE_AA)


def draw_panel(frame, h, w, reps, quality, q_color, exercise_name,
               fps, paused, tremor_idx, fsm_state, active_side=""):
    panel_h = 150
    ov = frame.copy()
    cv2.rectangle(ov, (0, h - panel_h), (w, h), (10, 10, 18), -1)
    cv2.addWeighted(ov, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (0, 0), (w, 46), (10, 10, 22), -1)

    title = exercise_name.upper() + (f"  [{active_side} ARM]" if active_side else "")
    cv2.putText(frame, title, (14, 32), cv2.FONT_HERSHEY_DUPLEX, 0.85, NC["cyan"], 2, cv2.LINE_AA)
    status = "  PAUSED" if paused else f"  {fps:.0f} fps"
    cv2.putText(frame, status, (w - 130, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                NC["red"] if paused else NC["grey"], 1, cv2.LINE_AA)

    by = h - panel_h + 8

    # Reps
    cv2.putText(frame, "REPS", (18, by + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, NC["grey"], 1)
    cv2.putText(frame, str(reps), (12, by + 90), cv2.FONT_HERSHEY_DUPLEX, 2.8, NC["yellow"], 4, cv2.LINE_AA)

    # Form quality bar
    bx, bw2, bh2 = 110, 180, 20
    cv2.putText(frame, "FORM", (bx, by + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, NC["grey"], 1)
    cv2.rectangle(frame, (bx, by+38), (bx+bw2, by+38+bh2), (40,40,40), -1)
    cv2.rectangle(frame, (bx, by+38), (bx+int(bw2*quality/100), by+38+bh2), q_color, -1)
    cv2.rectangle(frame, (bx, by+38), (bx+bw2, by+38+bh2), (80,80,80), 1)
    cv2.putText(frame, f"{int(quality)}%", (bx+bw2+8, by+53), cv2.FONT_HERSHEY_SIMPLEX, 0.52, q_color, 1, cv2.LINE_AA)

    # State badge
    slabel = {FSMState.START:"READY", FSMState.UP:"UP   ^", FSMState.DOWN:"DOWN v"}
    scol   = {FSMState.START:NC["grey"], FSMState.UP:NC["green"], FSMState.DOWN:NC["orange"]}
    cv2.putText(frame, "STATE", (bx, by+80), cv2.FONT_HERSHEY_SIMPLEX, 0.52, NC["grey"], 1)
    cv2.putText(frame, slabel.get(fsm_state,"—"), (bx, by+112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, scol.get(fsm_state, NC["grey"]), 2, cv2.LINE_AA)

    # Tremor
    tc = NC["red"] if tremor_idx > TremorDetector.THRESHOLD else NC["grey"]
    cv2.putText(frame, f"TREMOR {tremor_idx:.1f}", (320, by+80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, tc, 1, cv2.LINE_AA)

    # Controls
    cv2.putText(frame, "Q=quit  S=switch  R=reset  P=pause  H=help",
                (16, h-6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, NC["grey"], 1, cv2.LINE_AA)


def draw_warning(frame, w, text):
    cv2.rectangle(frame, (0, 46), (w, 86), (0, 0, 180), -1)
    cv2.putText(frame, f"!  {text}", (16, 76),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255,255,255), 2, cv2.LINE_AA)


def draw_instructions(frame, h, w, config: ExerciseConfig):
    if not config.instructions:
        return
    line_h  = 30
    n_lines = len(config.instructions)
    card_h  = n_lines * line_h + 88
    card_w  = min(w - 60, 600)
    cx      = (w - card_w) // 2
    cy      = (h - card_h) // 2

    ov = frame.copy()
    cv2.rectangle(ov, (cx, cy), (cx + card_w, cy + card_h), (8, 8, 18), -1)
    cv2.addWeighted(ov, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (cx, cy), (cx + card_w, cy + card_h), NC["cyan"], 2, cv2.LINE_AA)

    cv2.putText(frame, f"{config.name.upper()} — HOW TO", (cx + 18, cy + 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.82, NC["cyan"], 2, cv2.LINE_AA)
    cv2.line(frame, (cx + 18, cy + 46), (cx + card_w - 18, cy + 46), NC["grey"], 1)

    for i, line in enumerate(config.instructions):
        col = NC["yellow"] if line.startswith("POSITION") or line.startswith("MOVEMENT") or line.startswith("TIP") else NC["white"]
        cv2.putText(frame, line, (cx + 18, cy + 68 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1, cv2.LINE_AA)

    cv2.putText(frame, "Press H to close", (cx + card_w - 182, cy + card_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, NC["grey"], 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────

MIN_LANDMARK_VIS  = 0.5
INSTRUCTION_SECS  = 5.0   # auto-show instructions this long on exercise switch

def run(camera_index=0, exercise_mode=ExerciseMode.SQUAT, model_key="lite"):
    model_path = ensure_model(model_key)

    exercise_keys = list(EXERCISES.keys())
    config  = EXERCISES[exercise_mode]
    counter = RepCounter(config)
    ema     = AdaptiveEMA()
    tremor  = TremorDetector()

    cue              = config.cue_down
    active_side      = ""
    paused           = False
    fps              = 0.0
    warning          = ""
    warn_ts          = 0.0
    WARN_DUR         = 2.5
    show_instr       = True
    instr_auto_ts    = time.time()   # auto-hide after INSTRUCTION_SECS
    rom_progress     = 0.0

    base_opts = mp_python.BaseOptions(model_asset_path=model_path)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options                  = base_opts,
        running_mode                  = mp_vision.RunningMode.VIDEO,
        min_pose_detection_confidence = 0.5,
        min_pose_presence_confidence  = 0.5,
        min_tracking_confidence       = 0.5,
        num_poses                     = 1,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_index}")
        detector.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time  = time.time()
    start_time = prev_time
    print(f"\n[INFO] Starting: {config.name}  (model: {model_key})")
    print("[INFO] Q/ESC=quit  S=switch  R=reset  P=pause  H=help\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('h'):
            show_instr = not show_instr
        elif key == ord('r'):
            counter.reset(); ema.value = None
            tremor = TremorDetector(); cue = config.cue_down; warning = ""; rom_progress = 0.0
        elif key == ord('s'):
            idx           = (exercise_keys.index(exercise_mode) + 1) % len(exercise_keys)
            exercise_mode = exercise_keys[idx]
            config        = EXERCISES[exercise_mode]
            counter       = RepCounter(config); ema = AdaptiveEMA()
            tremor        = TremorDetector(); cue = config.cue_down
            warning       = ""; active_side = ""; rom_progress = 0.0
            show_instr    = True; instr_auto_ts = time.time()

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-4))
        prev_time = now

        # Auto-hide instructions after timeout
        if show_instr and (now - instr_auto_ts) > INSTRUCTION_SECS:
            show_instr = False

        if paused:
            draw_panel(frame, h, w, counter.reps, counter.current_quality,
                       counter.quality_color, config.name, fps, True, 0, counter.state, active_side)
            if show_instr:
                draw_instructions(frame, h, w, config)
            cv2.imshow("Rehabilitation Monitor", frame)
            continue

        # Pose detection
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts_ms  = int((now - start_time) * 1000)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_img, ts_ms)

        tremor_idx = 0.0

        if result.pose_landmarks:
            lms = result.pose_landmarks[0]
            ja, jb, jc, cur_align = select_joints(lms, config)
            vis = landmark_min_visibility(lms, ja, jb, jc)

            if vis < MIN_LANDMARK_VIS:
                cv2.putText(frame, "Adjust position — landmarks not visible",
                            (30, h // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, NC["orange"], 2, cv2.LINE_AA)
            else:
                a = lm_px(lms, ja, w, h)
                b = lm_px(lms, jb, w, h)
                c = lm_px(lms, jc, w, h)

                if config.alt_joint_a is not None:
                    active_side = "L" if ja == config.alt_joint_a else "R"
                else:
                    active_side = ""

                raw_angle  = calculate_angle(a, b, c)
                angle      = ema.update(raw_angle)
                tremor_idx = tremor.update(angle, now)
                posture_ok = check_posture(lms, cur_align, config.align_thresh, w, h)

                new_cue = counter.update(angle, posture_ok)
                if new_cue:
                    cue = new_cue

                rom_progress = counter.rep_progress(angle)

                if angle < config.min_safe:
                    warning = "JOINT OVEREXTENSION RISK — stop & rest"; warn_ts = now
                elif angle > config.max_safe:
                    warning = "MAXIMUM ROM EXCEEDED"; warn_ts = now
                elif not posture_ok:
                    warning = config.cue_error; warn_ts = now
                elif tremor_idx > TremorDetector.THRESHOLD:
                    warning = f"TREMOR DETECTED ({tremor_idx:.0f} deg/s)"; warn_ts = now

                draw_skeleton(frame, lms, w, h, highlight={int(ja), int(jb), int(jc)})
                draw_angle_arc(frame, b, angle, config.min_safe, config.max_safe)
                draw_rom_bar(frame, h, w, rom_progress)

                if not show_instr:
                    draw_cue_centered(frame, h, w, cue, counter.state)
        else:
            cv2.putText(frame, "No person detected — move into frame",
                        (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, NC["red"], 2, cv2.LINE_AA)
            cv2.putText(frame, "Press H for setup instructions",
                        (30, h // 2 + 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, NC["grey"], 1, cv2.LINE_AA)

        if warning and (now - warn_ts) < WARN_DUR:
            draw_warning(frame, w, warning)
        else:
            warning = ""

        draw_panel(frame, h, w, counter.reps, counter.current_quality,
                   counter.quality_color, config.name,
                   fps, paused, tremor.update(ema.value or 0, now), counter.state, active_side)

        if show_instr:
            draw_instructions(frame, h, w, config)

        cv2.imshow("Rehabilitation Monitor", frame)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print(f"\n[SUMMARY] {config.name} | Reps: {counter.reps} | Avg quality: {counter.current_quality:.0f}%")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", default="squat",
                        choices=["squat", "bicep_curl", "shoulder_press"])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model",  default="lite", choices=["lite", "full"],
                        help="lite = faster, full = more accurate")
    args = parser.parse_args()
    mode_map = {
        "squat":          ExerciseMode.SQUAT,
        "bicep_curl":     ExerciseMode.BICEP_CURL,
        "shoulder_press": ExerciseMode.SHOULDER_PRESS,
    }
    run(camera_index=args.camera,
        exercise_mode=mode_map[args.exercise],
        model_key=args.model)
