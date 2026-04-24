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

# ─────────────────────────────────────────────
#  Constants from the OpenAI Robotics spec
# ─────────────────────────────────────────────
MIN_WIDTH          = 1920
MIN_HEIGHT         = 1080
MIN_FPS            = 30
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

VIDEO_EXTENSIONS = {".mp4", ".MP4"}
MCAP_EXTENSIONS  = {".mcap", ".MCAP"}
META_SUFFIX      = ".metadata.json"

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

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
        errors.append(
            f"[VIDEO] Resolution too low in {rel}: {width}x{height} "
            f"(minimum: {MIN_WIDTH}x{MIN_HEIGHT})"
        )

    # FPS
    if fps < MIN_FPS:
        errors.append(
            f"[VIDEO] FPS too low in {rel}: {fps:.1f} FPS "
            f"(minimum: {MIN_FPS} FPS)"
        )

    # Duration
    if duration < MIN_DURATION_SEC:
        errors.append(
            f"[VIDEO] Duration too short in {rel}: {duration:.1f}s "
            f"(minimum: {MIN_DURATION_SEC}s)"
        )
    if duration > MAX_DURATION_SEC:
        errors.append(
            f"[VIDEO] Duration too long in {rel}: {duration:.1f}s "
            f"(maximum: {MAX_DURATION_SEC}s / 30 minutes)"
        )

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
    
    # ── Validate each data file ──
    for data_file in data_files:
        # 1. Check for matching .metadata.json
        expected_meta = data_file.parent / (data_file.name + META_SUFFIX)
        if not expected_meta.exists():
            errors.append(
                f"[STRUCTURE] Missing metadata file for: {data_file.name} "
                f"(expected: {expected_meta.name})"
            )
            meta = None
        else:
            meta = check_metadata_file(expected_meta, errors, warnings)

        # 2. Per-type checks
        video_info = None
        if data_file.suffix in VIDEO_EXTENSIONS:
            video_info = check_video_file(data_file, errors, warnings)
        elif data_file.suffix in MCAP_EXTENSIONS:
            check_mcap_file(data_file, errors, warnings)

        # 3. Diversity limit tracking (uses metadata + video duration)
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
    print(f"  Folder : {folder_path}")
    print(f"  Files  : {len(data_files)} data file(s) found")
    print(f"  Status : {'✅ PASSED' if passed else '❌ FAILED'}")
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
