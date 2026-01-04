#!/usr/bin/env python3
import json, os, re
from collections import defaultdict, Counter

BASE = os.path.expanduser("~/Desktop/djtool-next/ai-engine")
TRACKS_PATH = os.path.join(BASE, "data", "tracks.json")
OUT_TRACKS = os.path.join(BASE, "data", "tracks.json")  # on remplace directement
OUT_CLASSES = os.path.join(BASE, "models", "classes.json")

def slug(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("&", "and")
    s = re.sub(r"[\s\-_]+", "", s)      # enlève espaces / - / _
    s = re.sub(r"[^a-z0-9]+", "", s)    # garde alphanum
    return s

# ✅ Mets ici tes alias connus (tu peux en ajouter)
ALIASES = {
    "minimaltechno": "minimaltechno",
    "minimal": "minimaltechno",
    "industrial": "industrialtechno",
    "industrialtechno": "industriel",
    "detroit": "detroittechno",
    "detroittechno": "detroittechno",
    "ukbreak": "ukbreak",
    "ukbreaks": "ukbreak",
    "break": "ukbreak",
    "breaks": "ukbreak",
    "acid": "acidtechno",
    "acidtechno": "acidtechno",
    "melodic": "melodic",
    "dub": "dubtechno",
    "housefunck": "housefunk"
    "ebm": "ebmdark"
}

def canon(label: str) -> str:
    key = slug(label)
    return ALIASES.get(key, key)

def main():
    if not os.path.exists(TRACKS_PATH):
        raise SystemExit(f"tracks.json introuvable: {TRACKS_PATH}")

    raw = json.load(open(TRACKS_PATH, "r", encoding="utf-8"))
    tracks = raw if isinstance(raw, list) else raw.get("tracks", [])
    if not isinstance(tracks, list):
        raise SystemExit("tracks.json: format invalide")

    # 1) regroupe les variantes
    groups = defaultdict(list)
    for t in tracks:
        if not isinstance(t, dict): 
            continue
        sg = str(t.get("subgenre") or "").strip()
        if not sg:
            continue
        groups[canon(sg)].append(sg)

    # 2) affiche un rapport
    print("\n--- VARIANTS GROUPED ---")
    for k, variants in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0])):
        c = Counter(variants)
        if len(c) > 1:
            print(f"{k}: {dict(c)}")

    # 3) normalise tracks
    for t in tracks:
        sg = str(t.get("subgenre") or "").strip()
        if sg:
            t["subgenre"] = canon(sg)

    # 4) rebuild classes
    classes = sorted({t.get("subgenre") for t in tracks if isinstance(t, dict) and t.get("subgenre")})
    print("\nclasses (après normalisation) =", len(classes))
    print(classes)

    os.makedirs(os.path.dirname(OUT_CLASSES), exist_ok=True)
    json.dump({"classes": classes}, open(OUT_CLASSES, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(tracks, open(OUT_TRACKS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n✅ tracks.json normalisé + ✅ models/classes.json régénéré")

if __name__ == "__main__":
    main()