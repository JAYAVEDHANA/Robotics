import os
import sys
import json
import uuid
import argparse
import datetime
import requests
from pathlib import Path

# Import local validator
try:
    from validator import validate_dataset
    VALIDATOR_AVAILABLE = True
except ImportError:
    VALIDATOR_AVAILABLE = False
    print("⚠️  Warning: validator.py not found. Skipping validation.")

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────

OPENAI_API_BASE      = "https://api.openai.com/v1/training_data"
CONTAINERS_ENDPOINT  = f"{OPENAI_API_BASE}/containers"
SUBMISSIONS_ENDPOINT = f"{OPENAI_API_BASE}/submissions"

# NAS Server Path — update this when NAS access is granted
NAS_SERVER_PATH = r"\\NAS_SERVER\robotics\training_data"   # PLACEHOLDER

VIDEO_EXTENSIONS = {".mp4", ".MP4"}
MCAP_EXTENSIONS  = {".mcap", ".MCAP"}
META_SUFFIX      = ".metadata.json"

# ─────────────────────────────────────────────
#  API Helpers
# ─────────────────────────────────────────────

def get_headers():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set.\n"
            "  Run: $env:OPENAI_API_KEY = \"sk-your-key-here\""
        )
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

# ─────────────────────────────────────────────
#  Auto Metadata Generation
# ─────────────────────────────────────────────

def generate_metadata_files(folder_path: str, operator_id: str = "XP_ROBOTS_OPERATOR") -> int:
    """
    Auto-generate .metadata.json for every data file that is missing one.
    Returns number of files created.
    """
    folder = Path(folder_path)
    created = 0
    all_exts = VIDEO_EXTENSIONS | MCAP_EXTENSIONS

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in all_exts:
            continue
        meta_path = file_path.parent / (file_path.name + META_SUFFIX)
        if meta_path.exists():
            continue   # already has metadata

        task_id    = file_path.stem.lower().replace(" ", "_").replace("-", "_")
        start_time = int(file_path.stat().st_mtime)

        metadata = {
            "episode_uuid":        str(uuid.uuid4()),
            "operator_id":         operator_id,
            "start_time_unix":     start_time,
            "device_type":         "head_camera",
            "camera_configuration":"single_rgb",
            "task_description":    f"Robotics training episode: {file_path.stem}",
            "environment_label":   "lab",
            "task_id":             task_id,
            "environment_id":      "env_001",
            "source_file":         file_path.name,
            "auto_generated":      True,
            "generated_at":        datetime.datetime.utcnow().isoformat() + "Z"
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"  📄 Generated: {meta_path.name}")
        created += 1

    return created

# ─────────────────────────────────────────────
#  OpenAI API Functions
# ─────────────────────────────────────────────

def create_container(purpose: str = "training") -> dict:
    """Step 1 — Create a container via OpenAI API."""
    print(f"\n📦 Creating container (purpose={purpose})...")
    resp = requests.post(CONTAINERS_ENDPOINT, headers=get_headers(), json={"purpose": purpose})
    if resp.status_code != 200:
        raise Exception(f"Create container failed: {resp.status_code} — {resp.text}")
    data = resp.json()
    print(f"  ✅ Container ID : {data['id']}")
    print(f"  ✅ Expires At   : {data.get('expires_at', 'N/A')}")
    return data


def upload_to_azure(folder_path: str, container_url: str):
    """Step 2 — Upload all files to Azure Blob Storage using the SAS URL."""
    from azure.storage.blob import ContainerClient

    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"Folder not found: {folder_path}")

    container_client = ContainerClient.from_container_url(container_url)
    all_exts = VIDEO_EXTENSIONS | MCAP_EXTENSIONS

    files = [f for f in folder.rglob("*") if f.is_file() and f.suffix in all_exts]
    if not files:
        print("⚠️  No data files found to upload.")
        return

    print(f"\n⬆️  Uploading {len(files)} file(s) to Azure...\n")

    for file_path in files:
        rel = file_path.relative_to(folder).as_posix()

        # Upload data file
        print(f"  ⬆️  {rel}")
        with open(file_path, "rb") as fh:
            container_client.get_blob_client(rel).upload_blob(fh, overwrite=True)

        # Upload metadata file
        meta_local = file_path.parent / (file_path.name + META_SUFFIX)
        meta_blob  = rel + META_SUFFIX
        if meta_local.exists():
            print(f"  📄  {meta_blob}")
            with open(meta_local, "rb") as fh:
                container_client.get_blob_client(meta_blob).upload_blob(fh, overwrite=True)
        else:
            fallback = json.dumps({"source_file": file_path.name, "auto_generated": True}).encode()
            container_client.get_blob_client(meta_blob).upload_blob(fallback, overwrite=True)

    print("\n  ✅ Upload complete.")


def submit_container(container_id: str) -> dict:
    """Step 3 — Submit container to OpenAI for processing."""
    print(f"\n🚀 Submitting container: {container_id}...")
    resp = requests.post(
        SUBMISSIONS_ENDPOINT,
        headers=get_headers(),
        json={"container_id": container_id}
    )
    if resp.status_code != 200:
        raise Exception(f"Submit failed: {resp.status_code} — {resp.text}")
    print("  ✅ Container submitted. OpenAI is now processing your data.")
    return resp.json()


def list_submissions() -> dict:
    """Step 4 — List past submissions and status."""
    print("📋 Fetching submissions...\n")
    resp = requests.get(SUBMISSIONS_ENDPOINT, headers=get_headers())
    if resp.status_code != 200:
        raise Exception(f"Failed to fetch submissions: {resp.status_code} — {resp.text}")

    data = resp.json()
    subs = data.get("data", [])
    if not subs:
        print("  No submissions found.")
    for s in subs:
        print(f"  • ID      : {s.get('id')}")
        print(f"    Status  : {s.get('status')}")
        print(f"    Purpose : {s.get('purpose')}")
        print(f"    Created : {s.get('created_at')}")
        print()
    return data

# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def resolve_folder(args) -> str:
    """Return the data folder path (local or NAS)."""
    if getattr(args, "nas", False):
        print(f"📡 Using NAS server path: {NAS_SERVER_PATH}")
        return NAS_SERVER_PATH
    folder = getattr(args, "folder", None)
    if not folder:
        print(f"📡 No path given — defaulting to NAS: {NAS_SERVER_PATH}")
        return NAS_SERVER_PATH
    return folder


def main():
    parser = argparse.ArgumentParser(
        description="OpenAI Robotics Data Ingestion Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=\"\"\"
Examples:
  # Validate only (local folder)
  python openai_ingestion.py validate C:\\Users\\jaian\\Downloads\\ML_Traning

  # Upload with auto-generated metadata
  python openai_ingestion.py upload C:\\Users\\jaian\\Downloads\\ML_Traning --auto-metadata

  # Upload from NAS server (when access is available)
  python openai_ingestion.py upload --nas --purpose training

  # Check submission status
  python openai_ingestion.py status
        \"\"\"
    )
    sub = parser.add_subparsers(dest="command")

    # validate
    v = sub.add_parser("validate", help="Validate a data folder (no upload)")
    v.add_argument("folder", nargs="?", type=str, help="Path to data folder")
    v.add_argument("--nas", action="store_true", help="Use NAS server path")

    # upload
    u = sub.add_parser("upload", help="Validate, upload and submit data")
    u.add_argument("folder", nargs="?", type=str, help="Path to data folder")
    u.add_argument("--nas",             action="store_true",  help="Use NAS server path")
    u.add_argument("--purpose",         default="training",   choices=["training", "ingestion"])
    u.add_argument("--skip-validation", action="store_true",  help="Skip validation (not recommended)")
    u.add_argument("--auto-metadata",   action="store_true",  help="Auto-generate missing metadata files")
    u.add_argument("--operator-id",     default="XP_ROBOTS_OPERATOR", help="Operator ID for metadata")

    # status
    sub.add_parser("status", help="List submissions and their status")

    args = parser.parse_args()

    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY is not set.")
        print("   Run: $env:OPENAI_API_KEY = \"sk-your-key-here\"")
        sys.exit(1)

    # ── validate ──
    if args.command == "validate":
        if not VALIDATOR_AVAILABLE:
            print("❌ validator.py not found.")
            sys.exit(1)
        folder = resolve_folder(args)
        result = validate_dataset(folder)
        sys.exit(0 if result["passed"] else 1)

    # ── upload ──
    elif args.command == "upload":
        try:
            folder = resolve_folder(args)

            # Auto-generate metadata
            if getattr(args, "auto_metadata", False):
                print("🔧 Auto-generating missing metadata files...")
                count = generate_metadata_files(folder, operator_id=args.operator_id)
                print(f"  ✅ {count} metadata file(s) generated.\n" if count else "  ✅ All files already have metadata.\n")

            # Validate
            if VALIDATOR_AVAILABLE and not getattr(args, "skip_validation", False):
                print("🔍 Running data quality validation...")
                result = validate_dataset(folder)
                if not result["passed"]:
                    print("\n❌ Upload CANCELLED — validation failed.")
                    print("   💡 Tip: Use --auto-metadata to auto-generate missing metadata.")
                    sys.exit(1)
                print("✅ Validation passed.\n")
            elif not VALIDATOR_AVAILABLE:
                print("⚠️  Skipping validation (validator.py not found).")

            # Create → Upload → Submit
            container = create_container(purpose=args.purpose)
            upload_to_azure(folder, container["url"])
            submit_container(container["id"])

            print("\n🎉 Done! Data has been submitted to OpenAI for processing.")

        except Exception as e:
            print(f"\n❌ Error: {e}")
            sys.exit(1)

    # ── status ──
    elif args.command == "status":
        try:
            list_submissions()
        except Exception as e:
            print(f"❌ {e}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
