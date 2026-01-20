# Fix trainset BOM and truncate
with open('dspy_trainset.py', 'r', encoding='utf-8-sig') as f:
    lines = f.readlines()

# Keep only first 1087 lines (up to and including ']')
lines_to_keep = lines[:1087]

# Write back without BOM
with open('dspy_trainset.py', 'w', encoding='utf-8') as f:
    f.writelines(lines_to_keep)

print("Fixed trainset.py")
