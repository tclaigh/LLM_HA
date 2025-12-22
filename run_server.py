import os
import sys
import time
import socket
import psutil
import subprocess

PORT = 8000

def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

def kill_process_on_port(port):
    """
    Finds and kills any process listening on the specified port (Windows).
    """
    print(f"[*] Checking for processes on port {port}...")
    
    # Iterate over all running processes
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            # Check connections for this process
            for conn in proc.connections(kind='inet'):
                if conn.laddr.port == port:
                    print(f"    [!] Found process {proc.info['name']} (PID: {proc.info['pid']}) occupying port {port}. Killing it...")
                    proc.kill()
                    return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    
    return False

def start_server():
    print(f"[*] Starting new Uvicorn server on port {PORT}...")
    
    # Construct the command
    cmd = [sys.executable, "-m", "uvicorn", "main:app", "--reload", "--host", "0.0.0.0", "--port", str(PORT)]
    
    try:
        # Run subprocess
        # Using specific cwd to ensure imports work
        app_dir = os.path.join(os.getcwd(), "voice_to_json_app")
        subprocess.run(cmd, cwd=app_dir)
        
    except KeyboardInterrupt:
        print("\n[*] Server stopped by user.")

if __name__ == "__main__":
    print("=== Robust Server Launcher ===")
    
    # 1. Clean up port
    if is_port_in_use(PORT):
        print(f"[!] Port {PORT} is busy.")
        killed = kill_process_on_port(PORT)
        if killed:
            print("[+] Port released.")
            time.sleep(2) # Wait for OS to release port handle
        else:
            print("[?] Could not identify/kill the process (Might need Admin privileges).")
    else:
        print("[+] Port {PORT} is free.")

    # 2. Start Server
    start_server()
