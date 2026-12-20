import subprocess
import sys

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "src/streamlitFnd.py"],
        check=True,
    )
