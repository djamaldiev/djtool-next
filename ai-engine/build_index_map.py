import os, json, csv

TRACKS_JSON = os.path.expanduser("~/Desktop/djtool_local/tracks.json")
CSV_1461 = os.path.expanduser("~/Desktop/djtool_local/tracks_with_filename_clean.csv")
OUT_MAP = os.path.join(os.path.dirname(__file__), "data", "idx_map.json")

def norm(s):
    return str(s or "").strip().lower()

def main():
    # ✅ CSV (FR) -> index
    key_to_idx = {}
    with open(CSV_1461, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            key = (
                norm(row.get("artiste")),
                norm(row.get("titre")),
                norm(row.get("bpm")),
                norm(row.get("sousgenre")),
            )
            if key not in key_to_idx:
                key_to_idx[key] = i

    # ✅ tracks.json (EN)
    with open(TRACKS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    tracks = data if isinstance(data, list) else data.get("tracks", [])
    if not isinstance(tracks, list):
        tracks = []

    idx_map = []
    missing = 0

    for t in tracks:
        key = (
            norm(t.get("artist")),
            norm(t.get("title")),
            norm(t.get("bpm")),
            norm(t.get("subgenre")),
        )
        idx = key_to_idx.get(key)
        if idx is None:
            idx_map.append(None)
            missing += 1
        else:
            idx_map.append(idx)

    os.makedirs(os.path.dirname(OUT_MAP), exist_ok=True)
    with open(OUT_MAP, "w", encoding="utf-8") as f:
        json.dump({"idx_map": idx_map, "missing": missing}, f, ensure_ascii=False, indent=2)

    print("✅ idx_map length:", len(idx_map))
    print("⚠️ missing matches:", missing)
    print("✅ Saved:", OUT_MAP)

if __name__ == "__main__":
    main()
