import os
import sys
import subprocess

if __name__ == "__main__":
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_gui.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app_path, "--server.port", "8501"]
    print("Launching HybridEMDETR GUI...")
    print(f"Command: {' '.join(cmd)}")
    subprocess.run(cmd)
