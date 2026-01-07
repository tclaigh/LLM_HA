import os
import sys
import subprocess

PORT = 8000

def start_server():
    print(f"[*] Starting new Uvicorn server on port {PORT}...")
    
    # Construct the command
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--reload", "--host", "0.0.0.0", "--port", str(PORT)]
    
    try:
        # Run subprocess
        # Using specific cwd to ensure imports work
        app_dir = os.path.join(os.getcwd(), "voice_to_json_app")
        print(f"[*] Working directory: {app_dir}")
        subprocess.run(cmd, cwd=app_dir)
        
    except KeyboardInterrupt:
        print("\n[*] Server stopped by user.")
    except Exception as e:
        print(f"\n[!] Error: {e}")

if __name__ == "__main__":
    print("=== Simple Server Launcher ===")
    start_server()
