# OpenAI Robotics Data Ingestion Pipeline

This repository contains tools for robotics suppliers to share training data with OpenAI using private Ingestion APIs.

## Features

- **Automated Workflow**: Create containers, upload data to Azure, and submit for processing in one command.
- **Data Validation**: Built-in quality checks for video resolution, FPS, duration, and metadata completeness.
- **Auto-Metadata**: Automatically generate required `.metadata.json` files for your data clips.
- **NAS Support**: Easily point the script to your local NAS server for large-scale data ingestion.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install requests azure-storage-blob opencv-python
   ```

2. **Set OpenAI API Key**:
   ```powershell
   $env:OPENAI_API_KEY = "sk-..."
   ```

3. **Get Access**:
   Ensure your OpenAI Organization ID is allowlisted by the OpenAI Security team.

## Usage

### 1. Validate Data (Local)
Check if your folder meets OpenAI requirements without uploading:
```bash
python openai_ingestion.py validate "C:\path\to\data"
```

### 2. Upload Data (Local)
Automatically generate metadata and upload a folder:
```bash
python openai_ingestion.py upload "C:\path\to\data" --auto-metadata
```

### 3. Upload from NAS
```bash
python openai_ingestion.py upload --nas --auto-metadata
```

### 4. Check Submission Status
```bash
python openai_ingestion.py status
```

## Repository Structure

- `openai_ingestion.py`: Main entry point for the ingestion workflow.
- `validator.py`: Logic for checking data quality and compliance.
- `.metadata.json`: Example metadata structure (generated automatically per file).
