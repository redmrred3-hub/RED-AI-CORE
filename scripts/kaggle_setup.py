from pathlib import Path
import subprocess

WORKSPACE = Path("/kaggle/working/RED_AI_CORE")
THIRD_PARTY = WORKSPACE / "third_party"
HUNYUAN_DIR = THIRD_PARTY / "Hunyuan3D-2.1"
REPO_URL = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"

def main():
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    if not HUNYUAN_DIR.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(HUNYUAN_DIR)])
    else:
        print(f"Using existing Hunyuan source: {HUNYUAN_DIR}")
    print("Official Hunyuan source prepared.")
    print("Model weights were not downloaded or loaded.")

if __name__ == "__main__":
    main()
