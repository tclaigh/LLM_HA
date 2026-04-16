from pathlib import Path

TRAINSET_PATH = Path(__file__).resolve().parent / "dspy_trainset.py"

# Restore original 28 examples
with open(TRAINSET_PATH, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Keep only first 532 lines (up to and including line 531, which is index 531)
# Line 532 (index 531) should be the closing ]
lines_to_keep = lines[:532]

# Write back
with open(TRAINSET_PATH, 'w', encoding='utf-8') as f:
    f.writelines(lines_to_keep)

print("Restored to original 28 examples")
