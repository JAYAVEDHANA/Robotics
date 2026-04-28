# OpenAI Robotics Data Validation Criteria

This document outlines the current validation rules applied by `validator.py` before data is uploaded to OpenAI.

## 1. Video Specifications (MP4)
All video files must meet the following minimum requirements:

*   **Format**: MP4 (H.264/H.265).
*   **Resolution**: Minimum 1080p (1920x1080).
*   **Frame Rate**: Minimum 30 FPS.
*   **Metadata**: Every video must have a `.metadata.json` file.

## 2. Metadata Requirements
Every data file (`.mp4` or `.mcap`) must have a corresponding `.metadata.json` file.

### Required JSON Fields:
- `episode_uuid`: A unique identifier (must be a valid UUID format).
- `operator_id`: Identifier for the person/system recording the data.
- `start_time_unix`: Unix timestamp of the recording start.
- `device_type`: e.g., `head_camera`.
- `camera_configuration`: e.g., `single_rgb`.
- `task_description`: Human-readable description of the task being performed.
- `environment_label`: e.g., `lab`, `kitchen`, `office`.
- `task_id`: Unique ID for the specific task.
- `environment_id`: Unique ID for the physical environment.

## 3. Dataset Diversity & Limits
To ensure a high-quality training set, OpenAI enforces diversity limits:
- **Max Hours per Pair**: A single `(task_id, environment_id)` combination cannot exceed **5 hours** of total footage.
- **Diversity Error**: The validator will block the upload if this limit is exceeded to prevent model bias.

## 4. MCAP Data
- **Structural Integrity**: MCAP files are checked for "magic bytes" (`\x89MCAP\r\n`) to ensure they are valid containers.
- **File Size**: Files must be non-empty.

## 5. Reporting & Statistics
The validation report provides a summary of the dataset's health:
- **Available Duration**: Total time of all data found (`HH:MM:SS`).
- **Valid Duration**: Total time of data that passed **all** criteria above (`HH:MM:SS`).
- **Status**: `✅ PASSED` only if zero errors are found.

---
> [!TIP]
> If you are missing metadata files, you can use the `--auto-metadata` flag in `openai_ingestion.py` to generate them automatically with default values.
