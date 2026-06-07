# Rehabilitation Monitor

Computer vision rehab exercise tracker using your webcam.
Tracks reps, form quality, and range of motion in real time.

**Exercises:** Squat · Bicep Curl · Shoulder Press

---

## Requirements

- Python **3.8 – 3.11** (MediaPipe does not support 3.12+ on Windows yet)
- Webcam

---

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Run

```bash
# Default (squat)
python rehab_monitor.py

# Choose exercise
python rehab_monitor.py --exercise bicep_curl
python rehab_monitor.py --exercise shoulder_press
python rehab_monitor.py --exercise squat

# If FPS is low, use lite model (default)
# For better accuracy at lower FPS, use full model
python rehab_monitor.py --model full

# Different camera (if built-in webcam is not index 0)
python rehab_monitor.py --camera 1
```

**Windows shortcut:** double-click `run.bat` — opens squat mode.

---

## Controls

| Key | Action |
|-----|--------|
| `H` | Show / hide exercise instructions |
| `S` | Switch to next exercise |
| `R` | Reset rep counter |
| `P` | Pause / resume |
| `Q` or `ESC` | Quit |

---

## Exercise Setup Guide

Press **H** in-app to see on-screen setup instructions. Quick summary:

### Squat
- Stand **sideways** to the camera (either side)
- Step back until your full body (head to feet) is visible
- Feet shoulder-width apart, toes slightly out
- Lower until thighs are parallel to the floor

### Bicep Curl
- Face the camera or stand at a slight angle
- Upper body (waist up) must be visible
- The system **auto-detects which arm** to track — header shows `[L ARM]` or `[R ARM]`
- Start with arm fully extended, curl up fully before lowering

### Shoulder Press
- Face the camera directly
- Full upper body visible — step back if needed
- Start with weights at shoulder height
- Press straight up until arms are extended

---

## On-screen Display

- **Large number** (bottom left) — rep count
- **FORM bar** — average form quality this session
- **STATE badge** — READY / UP / DOWN tracks where you are in the movement
- **ROM bar** (right edge) — fills as you move through the exercise range
- **Centered text** — movement cue ("Curl up", "Lower arm", etc.)
- **Red banner** — safety warning (overextension, tremor detected)

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Low FPS | Use `--model lite` (default). Lower room lighting can help. |
| Not detected | Press H for position tips. Ensure good lighting, no busy background. |
| Wrong arm tracked | Step back so the active arm has a clear view. |
| Camera not found | Try `--camera 1` or `--camera 2` |
| `mediapipe` install fails on Windows | Ensure Python 3.8–3.11 (not 3.12+) |

---

*Đặng Anh Khôi & Trịnh Đức Hiển — Hanoi University of Science and Technology*
