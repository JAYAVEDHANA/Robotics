import os
import sys
import json
import uuid
import shutil
import argparse
import datetime
import requests
import subprocess
from pathlib import Path

# Suppress insecure request warnings for local NAS
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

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
DEFAULT_SERVER_URL    = "https://192.168.1.199:5001"
DEFAULT_REMOTE_PATH   = "/xp-capture/xp-capture/recordings"
TEMP_DOWNLOAD_DIR     = "./pulled_data"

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
        
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Add Organization ID if provided
    org_id = os.environ.get("OPENAI_ORG_ID")
    if org_id:
        headers["OpenAI-Organization"] = org_id
        
    return headers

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

        # Determine content type
        content_type = "video/mp4" if file_path.suffix.lower() == ".mp4" else "application/octet-stream"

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
            "generated_at":        datetime.datetime.utcnow().isoformat() + "Z",
            
            # --- OpenAI Official Metadata Fields ---
            "reference_id":        file_path.stem,
            "content-type":        content_type,
            "version":             "1.0",
            "url":                 "",   # Placeholder for public URL if applicable
            "supplemental":        {}    # For doi_code, paper_subjects, etc.
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"  📄 Generated: {meta_path.name}")
        created += 1

    return created


# ─────────────────────────────────────────────
#  Server Pulling Logic
# ─────────────────────────────────────────────

def pull_data_from_server(server_url: str, remote_folder: str, local_dir: str):
    """
    Placeholder for back-compatibility. Now we use the Synology logic.
    """
    return local_dir

# ─────────────────────────────────────────────
#  Synology NAS API Helpers
# ─────────────────────────────────────────────

def get_synology_creds():
    user = os.environ.get("NAS_USER")
    passwd = os.environ.get("NAS_PASS")
    if not user or not passwd:
        print("⚠️  NAS_USER or NAS_PASS environment variables not set.")
        print("   Run: $env:NAS_USER=\"admin\"; $env:NAS_PASS=\"password\"")
        return None, None
    return user, passwd


def synology_login(base_url):
    """Authenticate with Synology and return session ID (sid)."""
    user, passwd = get_synology_creds()
    if not user: return None
    
    print(f"🔐 Logging in to Synology: {base_url}...")
    url = f"{base_url}/webapi/auth.cgi"
    params = {
        "api":     "SYNO.API.Auth",
        "version": "3",
        "method":  "login",
        "account": user,
        "passwd":  passwd,
        "session": "FileStation",
        "format":  "cookie"
    }
    try:
        resp = requests.get(url, params=params, verify=False, timeout=10)
        data = resp.json()
        if data.get("success"):
            sid = data["data"]["sid"]
            print("  ✅ Login successful.")
            return sid
        else:
            print(f"  ❌ Login failed: {data.get('error')}")
    except Exception as e:
        print(f"  ❌ Connection error: {e}")
    return None


def list_remote_folders(base_url, sid, remote_path):
    """List subfolders in the given remote path."""
    files = get_folder_info(base_url, sid, remote_path)
    if not files: return []
    
    # Filter for directories only (safely)
    folders = [f["path"] for f in files if f.get("is_dir")]
    print(f"  ✅ Found {len(folders)} folder(s).")
    return folders


def download_file(base_url, sid, remote_file_path, local_dest_path):
    """Download a single file from Synology."""
    url = f"{base_url}/webapi/entry.cgi"
    params = {
        "api":         "SYNO.FileStation.Download",
        "version":     "2",
        "method":      "download",
        "path":        remote_file_path,
        "mode":        "download",
        "_sid":        sid
    }
    try:
        resp = requests.get(url, params=params, verify=False, stream=True, timeout=30)
        if resp.status_code == 200:
            with open(local_dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
    except Exception as e:
        print(f"  ❌ Error downloading {remote_file_path}: {e}")
    return False

def get_folder_info(base_url, sid, folder_path):
    """Get list of files/folders in a path."""
    url = f"{base_url}/webapi/entry.cgi"
    params = {
        "api":         "SYNO.FileStation.List",
        "version":     "2",
        "method":      "list",
        "folder_path": folder_path,
        "_sid":        sid
    }
    try:
        resp = requests.get(url, params=params, verify=False, timeout=10)
        data = resp.json()
        if data.get("success"):
            return data["data"]["files"]
        else:
            err_code = data.get("error", {}).get("code", "unknown")
            print(f"  ❌ Synology Error {err_code} for path: {folder_path}")
            if err_code == 408:
                print("     (Error 408: The path does not exist. Check your spelling and capitals!)")
    except Exception as e:
        print(f"  ❌ Failed to get folder info: {e}")
    return []


def convert_mov_to_mp4(input_path):
    """Convert MOV to MP4 using ffmpeg."""
    output_path = input_path.with_suffix(".mp4")
    print(f"🎬 Converting {input_path.name} to MP4...")
    try:
        # -c:v libx264 -crf 23 -preset fast -c:a aac -b:a 128k
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
            "-c:a", "aac", "-b:a", "128k",
            str(output_path)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        input_path.unlink() # Delete original MOV
        return output_path
    except Exception as e:
        print(f"  ❌ Conversion failed: {e}")
        return input_path

def fix_metadata_locally(meta_path, video_name):
    """Ensure metadata.json has all required OpenAI fields."""
    try:
        if not meta_path.exists():
            data = {}
        else:
            with open(meta_path, "r") as f:
                data = json.load(f)
        
        # Required keys for OpenAI
        required = {
            "episode_uuid": str(uuid.uuid4()),
            "operator_id": "operator_01",
            "start_time_unix": int(datetime.datetime.now().timestamp()),
            "device_type": "iPhone",
            "camera_configuration": "Head Mounted",
            "task_description": "Robotics Training Task",
            "environment_label": "Laboratory",
            "task_id": "task_default",
            "environment_id": "env_default"
        }
        
        # FORCE-ADD all required keys if they are missing or empty
        modified = False
        for k, v in required.items():
            # Check if key is missing, None, or empty string
            if k not in data or data[k] is None or data[k] == "":
                data[k] = v
                modified = True
        
        # Also ensure values are strings if they need to be
        for k in ["episode_uuid", "operator_id", "device_type", "task_id", "environment_id"]:
            if k in data:
                data[k] = str(data[k])
        
        # Rename to OpenAI spec: video.mp4.metadata.json
        new_name = f"{video_name}.metadata.json"
        new_path = meta_path.parent.resolve() / new_name
        
        with open(new_path, "w") as f:
            json.dump(data, f, indent=2)
            
        print(f"  📝 Fixed metadata saved as: {new_name}")
        return new_path
    except Exception as e:
        print(f"  ❌ Failed to fix metadata: {e}")
        return meta_path

def pull_folder_contents(base_url, sid, remote_folder_path, local_dir):
    """Download all files, convert MOV, and fix metadata."""
    files = get_folder_info(base_url, sid, remote_folder_path)
    if not files: return False
    
    local_path = Path(local_dir)
    local_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Downloading contents of {remote_folder_path}...")
    downloaded = 0
    downloaded_files = []
    
    for f in files:
        if not f.get("is_dir"):
            remote_f = f["path"]
            local_f  = local_path / f["name"]
            if download_file(base_url, sid, remote_f, local_f):
                downloaded += 1
                downloaded_files.append(local_f)
    
    print(f"  ✅ Downloaded {downloaded} file(s).")
    
    # Post-processing: Convert and Fix
    videos = [f for f in downloaded_files if f.suffix.lower() in [".mov", ".mp4"]]
    meta   = next((f for f in downloaded_files if f.name == "metadata.json"), None)
    
    for v in videos:
        final_v = v
        if v.suffix.lower() == ".mov":
            final_v = convert_mov_to_mp4(v)
        
        if meta:
            fix_metadata_locally(meta, final_v.name)
            
    # Cleanup generic metadata after all videos are linked
    if meta and meta.exists():
        meta.unlink()
            
    return True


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
    
    print(f"  {'SUBMISSION ID':<64} | {'STATUS':<12} | {'CREATED'}")
    print(f"  {'-'*64}-|-{'-'*12}-|-{'-'*19}")
    
    for s in subs:
        sub_id  = s.get('id', 'N/A')
        status  = s.get('status', 'N/A')
        created = datetime.datetime.fromtimestamp(s.get('created_at', 0)).isoformat() if s.get('created_at') else "N/A"
        print(f"  • {sub_id:<62} | {status:<12} | {created}")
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
        epilog="""
Examples:
  # Validate only (local folder)
  python openai_ingestion.py validate C:\\Users\\jaian\\Downloads\\ML_Traning

  # Upload with auto-generated metadata
  python openai_ingestion.py upload C:\\Users\\jaian\\Downloads\\ML_Traning --auto-metadata

  # Upload from NAS server (when access is available)
  python openai_ingestion.py upload --nas --purpose training

  # Pull from remote server
  python openai_ingestion.py upload --server https://192.168.1.199:5001 --remote-folder "Robotics/Data_Batch_1"

  # Check submission status
  python openai_ingestion.py status
        """
    )
    sub = parser.add_subparsers(dest="command")

    # validate
    v = sub.add_parser("validate", help="Validate a data folder (no upload)")
    v.add_argument("folder", nargs="?", type=str, help="Path to data folder")
    v.add_argument("--nas", action="store_true", help="Use NAS server path")
    v.add_argument("--server", nargs='?', const=DEFAULT_SERVER_URL, help="Pull data from remote server URL")
    v.add_argument("--remote-folder", type=str, help="Folder path on the remote server")

    # upload
    u = sub.add_parser("upload", help="Validate, upload and submit data")
    u.add_argument("folder", nargs="?", type=str, help="Path to data folder")
    u.add_argument("--nas",             action="store_true",  help="Use NAS server path")
    u.add_argument("--server", nargs='?', const=DEFAULT_SERVER_URL, help="Pull data from remote server URL")
    u.add_argument("--remote-folder",   type=str,             help="Folder path on the remote server")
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

    print("ℹ️  Reminder: Ensure your OpenAI Org ID is allowlisted for Robotics Ingestion.")

    # Check for Org ID
    if not os.environ.get("OPENAI_ORG_ID"):
        print("⚠️  OPENAI_ORG_ID is not set. This may cause 404 errors if not allowlisted.")
        print("   Run: $env:OPENAI_ORG_ID = \"org-your-id-here\"")

    # ── validate ──
    if args.command == "validate":
        if not VALIDATOR_AVAILABLE:
            print("❌ validator.py not found.")
            sys.exit(1)
        
        if getattr(args, "server", None):
            # Clean up old data to avoid naming conflicts
            if Path(TEMP_DOWNLOAD_DIR).exists():
                print(f"🧹 Cleaning old test data in {TEMP_DOWNLOAD_DIR}...")
                shutil.rmtree(TEMP_DOWNLOAD_DIR)

            base_url = args.server or DEFAULT_SERVER_URL
            remote_path = args.remote_folder or DEFAULT_REMOTE_PATH
            sid = synology_login(base_url)
            if not sid: sys.exit(1)
            
            # Smart detection: Is this a single session or a collection?
            print(f"📂 Checking remote path: {remote_path}...")
            files = get_folder_info(base_url, sid, remote_path)
            has_files = any(not f.get("is_dir") and f["name"].lower().endswith((".mp4", ".mcap", ".mov")) for f in files)
            
            if has_files:
                folders_to_process = [remote_path]
            else:
                folders_to_process = [f["path"] for f in files if f.get("is_dir")]
            
            if not folders_to_process:
                print("⚠️  No data files or folders found.")
                sys.exit(0)

            for folder in folders_to_process:
                folder_name = Path(folder).name
                local_folder = Path(TEMP_DOWNLOAD_DIR) / folder_name
                pull_folder_contents(base_url, sid, folder, local_folder)
            
            target_folder = TEMP_DOWNLOAD_DIR
        else:
            target_folder = resolve_folder(args)

        result = validate_dataset(target_folder)
        
        # Display duration stats if available
        if "total_available_hms" in result:
            print(f"📊 Summary:")
            print(f"   Available Duration : {result['total_available_hms']}")
            print(f"   Valid Duration     : {result['total_valid_hms']}")
            print()

        sys.exit(0 if result["passed"] else 1)

    # ── upload ──
    elif args.command == "upload":
        try:
            if getattr(args, "server", None):
                # Clean up old data to avoid naming conflicts
                if Path(TEMP_DOWNLOAD_DIR).exists():
                    print(f"🧹 Cleaning old test data in {TEMP_DOWNLOAD_DIR}...")
                    shutil.rmtree(TEMP_DOWNLOAD_DIR)

                base_url = args.server or DEFAULT_SERVER_URL
                remote_path = args.remote_folder or DEFAULT_REMOTE_PATH
                sid = synology_login(base_url)
                if not sid: sys.exit(1)

                # Check if the provided remote_path is a direct session (contains files)
                # or a collection (contains subfolders).
                files = get_folder_info(base_url, sid, remote_path)
                has_files = any(not f["is_dir"] and f["name"].endswith((".mp4", ".mcap")) for f in files)
                
                if has_files:
                    # Treat as a single session
                    folders_to_process = [remote_path]
                else:
                    # Treat as a collection of subfolders
                    folders_to_process = [f["path"] for f in files if f["is_dir"]]

                if not folders_to_process:
                    print("⚠️  No folders or data files found to process.")
                    sys.exit(0)

                for folder_to_pull in folders_to_process:
                    folder_name = Path(folder_to_pull).name
                    local_folder = Path(TEMP_DOWNLOAD_DIR) / folder_name
                    
                    print(f"\n🚀 Processing: {folder_name}")
                    print("-" * 40)
                    
                    # 1. Pull
                    if not pull_folder_contents(base_url, sid, folder_to_pull, local_folder):
                        continue
                    
                    # 2. Auto-metadata
                    if getattr(args, "auto_metadata", False):
                        generate_metadata_files(str(local_folder), operator_id=args.operator_id)
                    
                    # 3. Validate
                    if VALIDATOR_AVAILABLE and not getattr(args, "skip_validation", False):
                        result = validate_dataset(str(local_folder))
                        if not result["passed"]:
                            print(f"❌ Skipping {folder_name} — validation failed.")
                            continue
                    
                    # 4. Upload & Submit
                    container = create_container(purpose=args.purpose)
                    upload_to_azure(str(local_folder), container["url"])
                    submit_container(container["id"])
                    
                    # 5. Cleanup
                    shutil.rmtree(local_folder)
                    print(f"✅ Finished Session: {folder_name}\n")

                print("\n🎉 All remote sessions processed!")

            else:
                folder = resolve_folder(args)
                # ... (rest of the local upload logic)
                if getattr(args, "auto_metadata", False):
                    generate_metadata_files(folder, operator_id=args.operator_id)

                if VALIDATOR_AVAILABLE and not getattr(args, "skip_validation", False):
                    result = validate_dataset(folder)
                    if not result["passed"]:
                        print("\n❌ Upload CANCELLED — validation failed.")
                        sys.exit(1)

                container = create_container(purpose=args.purpose)
                upload_to_azure(folder, container["url"])
                submit_container(container["id"])
                print("\n🎉 Done! Data has been submitted.")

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
