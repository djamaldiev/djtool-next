import os, json
import numpy as np

ALL_PATH = os.path.join(os.path.dirname(__file__), "embeddings_all.npy")
MAP_PATH = os.path.join(os.path.dirname(__file__), "data", "idx_map.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "embeddings.npy")

def main():
    E = np.load(ALL_PATH)
    with open(MAP_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    idx_map = m["idx_map"]

    out = []
    missing = 0
    for idx in idx_map:
        if idx is None:
            out.append(np.zeros((E.shape[1],), dtype=np.float32))
            missing += 1
        else:
            out.append(E[int(idx)])

    out = np.stack(out, axis=0).astype(np.float32)
    np.save(OUT_PATH, out)

    print("✅ embeddings.npy shape:", out.shape)
    print("⚠️ filled missing with zeros:", missing)
    print("✅ Saved:", OUT_PATH)

if __name__ == "__main__":
    main()
