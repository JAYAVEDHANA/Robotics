"""
standalone_validator.py
=======================
A standalone validation pipeline for Robotics Data.
Implements the 2026-03-29 OpenAI Robotics Data Requirements.

Requirements:
    pip install opencv-python mediapipe requests
"""

import os
import sys
import json
import uuid
import argparse
import datetime
from pathlib import Path

# --- AI & Image Libraries ---
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5
    )
except ImportError:
    MEDIAPIPE_AVAILABLE = False

# --- Constants (OpenAI Spec 2026-03-29) ---
MIN_WIDTH          = 1920
MIN_HEIGHT         = 1080
MIN_FPS            = 30.0
MIN_DURATION_SEC   = 30
MAX_DURATION_SEC   = 1800  # 30 mins
MAX_PAIR_HOURS     = 5.0   # Diversity limit

REQUIRED_METADATA_KEYS = [
    "episode_uuid", "operator_id", "start_time_unix", 
    "device_type", "camera_configuration", 
    "task_description", "environment_label"
]

def format_seconds(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))

def check_video(path: Path):
    """Checks technical specs of a video file."""
    if not OPENCV_AVAILABLE:
        return None, ["OpenCV not installed. Skipping technical check."]
    
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, [f"Could not open video file: {path.name}"]

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames / fps if fps > 0 else 0
    cap.release()

    errors = []
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        errors.append(f"Resolution too low: {width}x{height} (Min: {MIN_WIDTH}x{MIN_HEIGHT})")
    if fps < MIN_FPS:
        errors.append(f"FPS too low: {fps:.1f} (Min: {MIN_FPS})")
    if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
        errors.append(f"Duration invalid: {format_seconds(duration)} (Range: 30s - 30m)")

    return {"width": width, "height": height, "fps": fps, "duration": duration}, errors

def check_hands(path: Path):
    """Checks for hand visibility gaps > 3 seconds."""
    if not MEDIAPIPE_AVAILABLE:
        return ["MediaPipe not installed. Skipping hand detection."]
    
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    frame_step = int(fps * 0.5) # Sample every 0.5s
    max_gap_frames = 0
    current_gap = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for i in range(0, total_frames, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret: break
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_hands.process(rgb)
        
        if results.multi_hand_landmarks:
            if current_gap > max_gap_frames: max_gap_frames = current_gap
            current_gap = 0
        else:
            current_gap += frame_step
    
    cap.release()
    if current_gap > max_gap_frames: max_gap_frames = current_gap
    
    gap_sec = max_gap_frames / fps
    if gap_sec > 3.0:
        return [f"Hand visibility gap too long: {gap_sec:.1f}s (Max: 3.0s)"]
    return []

def validate_folder(folder_path):
    root = Path(folder_path)
    data_files = list(root.rglob("*.mp4")) + list(root.rglob("*.mcap"))
    
    report = {
        "files": [],
        "total_duration": 0,
        "valid_duration": 0,
        "diversity": {"tasks": {}, "operators": set(), "envs": set()}
    }

    print(f"\n🔍 Starting Validation: {root.resolve()}")
    print("-" * 60)

    for df in data_files:
        file_errors = []
        info = {"name": df.name, "type": df.suffix[1:].upper()}
        
        # 1. Metadata Check
        meta_path = df.parent / f"{df.name}.metadata.json"
        if not meta_path.exists():
            # Try fallback
            meta_path = df.parent / "metadata.json"
        
        if not meta_path.exists():
            file_errors.append("Missing .metadata.json file")
            meta_data = {}
        else:
            with open(meta_path, "r") as f:
                meta_data = json.load(f)
            for key in REQUIRED_METADATA_KEYS:
                if not meta_data.get(key):
                    file_errors.append(f"Metadata missing key: {key}")

        # 2. Technical Check (for MP4)
        duration = 0
        if df.suffix.lower() == ".mp4":
            v_info, v_errs = check_video(df)
            file_errors.extend(v_errs)
            if v_info:
                duration = v_info["duration"]
                # 3. Quality Check (Hands)
                h_errs = check_hands(df)
                file_errors.extend(h_errs)
        
        # 4. MCAP Check
        if df.suffix.lower() == ".mcap":
            with open(df, "rb") as f:
                header = f.read(8)
                if header != b"\x89MCAP\r\n":
                    file_errors.append("Invalid MCAP header (file might be corrupt)")

        # Update diversity stats
        if meta_data:
            tid = meta_data.get("task_id", "unknown")
            eid = meta_data.get("environment_id", "unknown")
            oid = meta_data.get("operator_id", "unknown")
            pair = (tid, eid)
            report["diversity"]["tasks"][pair] = report["diversity"]["tasks"].get(pair, 0) + duration
            report["diversity"]["operators"].add(oid)
            report["diversity"]["envs"].add(eid)

        report["total_duration"] += duration
        if not file_errors:
            report["valid_duration"] += duration

        status = "✅ PASSED" if not file_errors else "❌ FAILED"
        print(f"[{status}] {df.name}")
        for e in file_errors:
            print(f"      - {e}")
        
        info["errors"] = file_errors
        report["files"].append(info)

    # 5. Diversity Limit Check
    diversity_errors = []
    for pair, seconds in report["diversity"]["tasks"].items():
        hours = seconds / 3600
        if hours > MAX_PAIR_HOURS:
            diversity_errors.append(f"Diversity Limit: Task/Env {pair} has {hours:.2f} hours (Max: 5.0)")

    # --- Final Insight Report ---
    print("\n" + "="*60)
    print("  ROBOTICS DATA INSIGHT REPORT")
    print("="*60)
    print(f"  Available Data : {format_seconds(report['total_duration'])}")
    print(f"  Valid Data     : {format_seconds(report['valid_duration'])}")
    print(f"  Unique Tasks   : {len(report['diversity']['tasks'])}")
    print(f"  Unique Ops     : {len(report['diversity']['operators'])}")
    print("-" * 60)
    if diversity_errors:
        print("  🚨 DIVERSITY ISSUES:")
        for de in diversity_errors:
            print(f"    - {de}")
    else:
        print("  ✅ Diversity requirements met.")
    print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Path to data folder")
    args = parser.parse_args()
    validate_folder(args.folder)
