from pathlib import Path
import subprocess

WORKSPACE = Path("/kaggle/working/RED_AI_CORE")
THIRD_PARTY = WORKSPACE / "third_party"
HUNYUAN_DIR = THIRD_PARTY / "Hunyuan3D-2.1"
REPO_URL = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
KNOWN_COMPATIBLE_COMMIT = "82920d6"

def run(command, cwd=None):
    print("$", " ".join(map(str, command)))
    subprocess.check_call(command, cwd=cwd)

def main():
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    if not HUNYUAN_DIR.exists():
        HUNYUAN_DIR.mkdir(parents=True, exist_ok=True)
        run(["git", "init"], cwd=HUNYUAN_DIR)
        run(["git", "remote", "add", "origin", REPO_URL], cwd=HUNYUAN_DIR)
        run(["git", "fetch", "--depth", "1", "origin", KNOWN_COMPATIBLE_COMMIT], cwd=HUNYUAN_DIR)
        run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=HUNYUAN_DIR)
    else:
        print(f"Using existing Hunyuan source: {HUNYUAN_DIR}")
    print("Hunyuan source preparation finished.")
    print("Model weights were not downloaded or loaded.")
    print("Next: python -m red_ai.diagnostics")
    print("Then: python browser/app.py")

if __name__ == "__main__":
    main()
