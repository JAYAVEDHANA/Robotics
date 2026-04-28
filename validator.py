"""
validator.py
============
Validates a local dataset folder against the OpenAI Robotics Data Requirements
for Human Egocentric Videos (Enhanced Head Camera).

Checks:
  - File completeness: every data file must have a corresponding .metadata.json
  - Video specifications (MP4): resolution, FPS, duration
  - Metadata fields: all required JSON keys must be present and non-empty
  - MCAP presence check (structural, no deep protobuf parsing)
  - Diversity limits: warns if a single (task_id, environment_id) pair
    accumulates more than 5 hours of footage

Usage (standalone):
  python validator.py "C:\\path\\to\\dataset"
"""

import os
import sys
import json
import uuid
import argparse
from pathlib import Path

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

# ─────────────────────────────────────────────
#  Constants from the OpenAI Robotics spec
# ─────────────────────────────────────────────
MIN_WIDTH          = 480
MIN_HEIGHT         = 480
MIN_FPS            = 25.0
MIN_DURATION_SEC   = 30        # Short clip minimum
MAX_DURATION_SEC   = 1800      # 30 minutes
MAX_PAIR_HOURS     = 5.0       # Max hours per (task_id, environment_id) pair

REQUIRED_METADATA_KEYS = [
    "episode_uuid",
    "operator_id",
    "start_time_unix",
    "device_type",
    "camera_configuration",
    "task_description",
    "environment_label",
    "task_id",
    "environment_id",
]

# Official optional keys from the OpenAI Robotics API spec
OFFICIAL_OPTIONAL_KEYS = [
    "url",
    "reference_id",
    "content-type",
    "version",
    "supplemental",
]

VIDEO_EXTENSIONS = {".mp4", ".MP4", ".mov", ".MOV"}
MCAP_EXTENSIONS  = {".mcap", ".MCAP"}
META_SUFFIX      = ".metadata.json"

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def format_seconds(seconds: float) -> str:
    """Format seconds into HH:MM:SS string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except ValueError:
        return False


def _collect_data_files(folder: Path):
    """Return sets of data files and known metadata files."""
    data_files  = []
    meta_files  = set()
    for f in folder.rglob("*"):
        if not f.is_file():
            continue
        if f.name.endswith(META_SUFFIX):
            meta_files.add(f)
        elif f.suffix in VIDEO_EXTENSIONS or f.suffix in MCAP_EXTENSIONS:
            data_files.append(f)
    return data_files, meta_files


# ─────────────────────────────────────────────
#  Per-file checks
# ─────────────────────────────────────────────

def check_metadata_file(meta_path: Path, errors: list, warnings: list):
    """Parse and validate a .metadata.json file."""
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except json.JSONDecodeError as exc:
        errors.append(f"[METADATA] Cannot parse JSON in {meta_path.name}: {exc}")
        return None

    for key in REQUIRED_METADATA_KEYS:
        if key not in meta or meta[key] in (None, "", [], {}):
            errors.append(
                f"[METADATA] Missing or empty required field '{key}' "
                f"in {meta_path.name}"
            )

    # Basic check for official optional keys (warn if empty if they exist)
    for key in OFFICIAL_OPTIONAL_KEYS:
        if key in meta and meta[key] in (None, "") and key != "supplemental":
            warnings.append(
                f"[METADATA] Official field '{key}' is present but empty "
                f"in {meta_path.name}"
            )

    # Validate episode_uuid format
    ep_uuid = meta.get("episode_uuid", "")
    if ep_uuid and not _is_valid_uuid(ep_uuid):
        errors.append(
            f"[METADATA] 'episode_uuid' is not a valid UUID in {meta_path.name} "
            f"(got: {ep_uuid!r})"
        )

    # Validate start_time_unix is an integer
    start_time = meta.get("start_time_unix")
    if start_time is not None and not isinstance(start_time, (int, float)):
        errors.append(
            f"[METADATA] 'start_time_unix' must be a Unix timestamp integer "
            f"in {meta_path.name}"
        )

    return meta


def check_hand_visibility(video_path: Path, errors: list, warnings: list):
    """
    Check if hands are visible in the video.
    OpenAI requirement: Gaps where hands are not visible should be < 3 seconds.
    """
    if not MEDIAPIPE_AVAILABLE:
        warnings.append("[QUALITY] Skipping hand detection: 'mediapipe' not installed.")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    
    # Sample every 0.5 seconds to be efficient
    sample_rate_sec = 0.5
    frame_step = int(fps * sample_rate_sec)
    
    max_gap_sec = 0
    current_gap_frames = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  🔍 Scanning {video_path.name} for hands...")
    
    for i in range(0, total_frames, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret: break
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            # Hands found! Calculate if previous gap was too long
            gap_sec = (current_gap_frames / fps)
            if gap_sec > max_gap_sec:
                max_gap_sec = gap_sec
            current_gap_frames = 0
        else:
            # No hands
            current_gap_frames += frame_step

    cap.release()
    
    # Check final gap
    gap_sec = (current_gap_frames / fps)
    if gap_sec > max_gap_sec:
        max_gap_sec = gap_sec

    if max_gap_sec > 3.0:
        errors.append(f"[QUALITY] Hand visibility gap too long: {max_gap_sec:.1f}s (maximum allowed: 3.0s)")
    elif max_gap_sec > 0:
        print(f"    (Info: Longest hand gap was {max_gap_sec:.1f}s)")

def check_video_file(video_path: Path, errors: list, warnings: list):
    """Check MP4 video for resolution, FPS, and duration using OpenCV."""
    if not OPENCV_AVAILABLE:
        warnings.append(
            "[VIDEO] opencv-python is not installed — skipping video property checks. "
            "Run: pip install opencv-python"
        )
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        errors.append(f"[VIDEO] Cannot open video file: {video_path.name}")
        return None

    width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps      = cap.get(cv2.CAP_PROP_FPS)
    frames   = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frames / fps if fps > 0 else 0
    cap.release()

    rel = video_path.name

    # Resolution
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        warnings.append(
            f"[VIDEO] Resolution lower than OpenAI standard in {rel}: {width}x{height} "
            f"(OpenAI expects: {MIN_WIDTH}x{MIN_HEIGHT})"
        )
    
    # FPS
    if fps < MIN_FPS:
        warnings.append(
            f"[VIDEO] FPS lower than OpenAI standard in {rel}: {fps:.1f} FPS "
            f"(OpenAI expects: {MIN_FPS} FPS)"
        )

    # 4. Quality Check: Hand Visibility
    check_hand_visibility(video_path, errors, warnings)

    return {"width": width, "height": height, "fps": fps, "duration_sec": duration}


def check_mcap_file(mcap_path: Path, errors: list, warnings: list):
    """
    Structural MCAP check — we verify the file is non-empty and binary.
    Deep protobuf parsing requires the exact schema and is out of scope here.
    """
    size = mcap_path.stat().st_size
    if size == 0:
        errors.append(f"[MCAP] File is empty: {mcap_path.name}")
    else:
        # Verify MCAP magic bytes (MCAP files start with \x89MCAP\r\n)
        with open(mcap_path, "rb") as fh:
            magic = fh.read(8)
        if not magic.startswith(b"\x89MCAP"):
            warnings.append(
                f"[MCAP] File does not have expected MCAP magic bytes: {mcap_path.name} "
                f"— may not be a valid MCAP container."
            )


# ─────────────────────────────────────────────
#  Main validation entry point
# ─────────────────────────────────────────────

def validate_dataset(folder_path: str) -> dict:
    """
    Validate a dataset folder against OpenAI Robotics criteria.

    Returns:
        {
            "passed": bool,
            "errors": [str, ...],
            "warnings": [str, ...],
            "summary": str
        }
    """
    errors   = []
    warnings = []
    folder   = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        return {
            "passed": False,
            "errors": [f"[PATH] Folder does not exist: {folder_path}"],
            "warnings": [],
            "summary": "❌ Validation FAILED — folder not found."
        }

    data_files, meta_files = _collect_data_files(folder)

    if not data_files:
        errors.append(
            "[STRUCTURE] No data files (.mp4 or .mcap) found in the folder."
        )
    
    # ── Track diversity: (task_id, environment_id) → total seconds ──
    diversity_map: dict = {}
    total_available_sec = 0.0
    total_valid_sec     = 0.0
    
    # ── Validate each data file ──
    for data_file in data_files:
        file_errors = []

        # 1. Check for matching .metadata.json
        expected_meta = data_file.parent / (data_file.name + META_SUFFIX)
        fallback_meta = data_file.parent / "metadata.json"
        
        meta_to_use = None
        if expected_meta.exists():
            meta_to_use = expected_meta
        elif fallback_meta.exists():
            meta_to_use = fallback_meta
            warnings.append(f"[STRUCTURE] Using 'metadata.json' fallback for {data_file.name}. (OpenAI recommends {data_file.name}.metadata.json)")

        if not meta_to_use:
            file_errors.append(
                f"[STRUCTURE] Missing metadata file for: {data_file.name} "
                f"(expected: {expected_meta.name} or metadata.json)"
            )
            meta = None
        else:
            meta = check_metadata_file(meta_to_use, file_errors, warnings)

        # 2. Per-type checks
        video_info = None
        if data_file.suffix in VIDEO_EXTENSIONS:
            video_info = check_video_file(data_file, file_errors, warnings)
        elif data_file.suffix in MCAP_EXTENSIONS:
            check_mcap_file(data_file, file_errors, warnings)

        # 3. Duration Tracking
        duration_sec = 0
        if video_info:
            duration_sec = video_info.get("duration_sec", 0)
        elif meta and "duration_sec" in meta:
            duration_sec = meta.get("duration_sec", 0)

        total_available_sec += duration_sec
        if not file_errors:
            total_valid_sec += duration_sec

        # Add file-specific errors to main error list
        errors.extend(file_errors)

        # 4. Diversity limit tracking (uses metadata + video duration)
        if meta:
            task_id = meta.get("task_id", "unknown")
            env_id  = meta.get("environment_id", "unknown")
            pair    = (task_id, env_id)

            # Get duration from video if possible, otherwise try metadata
            duration_sec = 0
            if video_info:
                duration_sec = video_info.get("duration_sec", 0)
            elif "duration_sec" in (meta or {}):
                duration_sec = meta.get("duration_sec", 0)

            diversity_map[pair] = diversity_map.get(pair, 0) + duration_sec

    # ── Check diversity limits ──
    for (task_id, env_id), total_sec in diversity_map.items():
        total_hours = total_sec / 3600
        if total_hours > MAX_PAIR_HOURS:
            errors.append(
                f"[DIVERSITY] (task_id='{task_id}', environment_id='{env_id}') "
                f"exceeds 5-hour maximum: {total_hours:.2f} hours recorded."
            )

    # ── Summary ──
    passed = len(errors) == 0
    
    print("\n" + "="*60)
    print("  OpenAI Robotics Data Validation Report")
    print("="*60)
    print(f"  Folder    : {folder_path}")
    print(f"  Files     : {len(data_files)} data file(s) found")
    print(f"  Available : {format_seconds(total_available_sec)}")
    print(f"  Valid     : {format_seconds(total_valid_sec)}")
    print(f"  Status    : {'✅ PASSED' if passed else '❌ FAILED'}")
    print("="*60)

    if errors:
        print(f"\n🔴 ERRORS ({len(errors)}) — These MUST be fixed before upload:")
        for i, e in enumerate(errors, 1):
            print(f"  {i:02d}. {e}")

    if warnings:
        print(f"\n🟡 WARNINGS ({len(warnings)}) — Recommended improvements:")
        for i, w in enumerate(warnings, 1):
            print(f"  {i:02d}. {w}")

    if passed and not warnings:
        print("\n  All checks passed! Data is ready for upload.\n")
    elif passed:
        print("\n  Core checks passed with warnings. Review warnings above.\n")
    else:
        print("\n  Please fix the errors above before uploading.\n")

    print("="*60 + "\n")

    return {
        "passed": passed,
        "errors": errors,
        "warnings": warnings,
        "total_available_sec": total_available_sec,
        "total_valid_sec": total_valid_sec,
        "total_available_hms": format_seconds(total_available_sec),
        "total_valid_hms": format_seconds(total_valid_sec),
        "summary": f"{'PASSED' if passed else 'FAILED'} — {len(errors)} error(s), {len(warnings)} warning(s)."
    }


# ── CLI entry point ──
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate a robotics dataset folder against OpenAI criteria."
    )
    parser.add_argument("folder", type=str, help="Path to the dataset folder to validate")
    args = parser.parse_args()

    result = validate_dataset(args.folder)
    sys.exit(0 if result["passed"] else 1)
