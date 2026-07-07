import json

labels = [
    'A', 'B', 'C', 'Ch', 'D', 'Dz', 'Dzh',
    'E', 'F', 'G', 'Gj', 'H', 'I', 'J',
    'K', 'Kj', 'L', 'Lj', 'M', 'N', 'Nj',
    'O', 'P', 'R', 'S', 'Sh', 'T', 'U',
    'V', 'Z', 'Zh'
]

with open("labels.json", "w") as f:
    json.dump(labels, f)

print("labels.json created")