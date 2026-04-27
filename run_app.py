import subprocess
import sys
import time

def run():
    print("Starting FastAPI Backend...")
    # Use the python executable from the virtual environment if available
    backend_cmd = [sys.executable, "-m", "uvicorn", "backend:app", "--host", "127.0.0.1", "--port", "8080"]
    backend_process = subprocess.Popen(backend_cmd)

    print("Waiting for backend to initialize...")
    time.sleep(3)

    print("Starting Streamlit Frontend...")
    frontend_cmd = [sys.executable, "-m", "streamlit", "run", "frontend.py"]
    frontend_process = subprocess.Popen(frontend_cmd)

    try:
        backend_process.wait()
        frontend_process.wait()
    except KeyboardInterrupt:
        print("\nShutting down servers...")
        backend_process.terminate()
        frontend_process.terminate()
        backend_process.wait()
        frontend_process.wait()
        print("Servers shut down successfully.")

if __name__ == "__main__":
    run()
