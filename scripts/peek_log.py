import sys
with open(sys.argv[1]) as f:
    lines = f.readlines()
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
end = int(sys.argv[3]) if len(sys.argv) > 3 else len(lines)
for i, line in enumerate(lines[start:end], start):
    line = line.rstrip()
    if 'Processed' in line or 'Rendering' in line:
        continue  # skip progress bars
    if line:
        print(f"{i}: {line[:200]}")
