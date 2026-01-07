import sys
import os
from pathlib import Path

# Simulate the path setup in main.py
BASE_DIR = Path("voice_to_json_app").resolve()
PROJECT_ROOT = Path(".").resolve()
sys.path.append(str(PROJECT_ROOT))

print(f"Added to sys.path: {PROJECT_ROOT}")

try:
    import dspy_trainset
    print("Successfully imported dspy_trainset!")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Other Error: {e}")
    import traceback
    traceback.print_exc()
