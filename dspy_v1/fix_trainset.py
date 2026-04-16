from pathlib import Path

TRAINSET_PATH = Path(__file__).resolve().parent / "dspy_trainset.py"

# Fix trainset BOM and truncate
with open(TRAINSET_PATH, 'r', encoding='utf-8-sig') as f:
    lines = f.readlines()

# Keep only first 1087 lines (up to and including ']')
lines_to_keep = lines[:1087]

# Write back without BOM
with open(TRAINSET_PATH, 'w', encoding='utf-8') as f:
    f.writelines(lines_to_keep)

print("Fixed trainset.py")
