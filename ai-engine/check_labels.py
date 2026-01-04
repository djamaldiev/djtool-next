import json
import collections
import os

path = os.path.expanduser("data/tracks.json")

with open(path, "r", encoding="utf-8") as f:
    tracks = json.load(f)

counter = collections.Counter(
    t.get("subgenre", "") for t in tracks if t.get("subgenre")
)

print("Nombre de labels :", len(counter))
print("-" * 30)

for label, count in counter.most_common():
    print(f"{label:20s} {count}")
