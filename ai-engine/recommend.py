from __future__ import annotations
from typing import Any, Dict, List, Optional
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

TRACKS_PATH = os.path.join(DATA_DIR, "tracks.json")
EMB_PATH = os.path.join(DATA_DIR, "embeddings.npy")

_CACHE_TRACKS: Optional[List[Dict[str, Any]]] = None
_CACHE_EMB: Optional[np.ndarray] = None
_CACHE_EMB_N: Optional[np.ndarray] = None


def _load_tracks() -> List[Dict[str, Any]]:
    global _CACHE_TRACKS
    if _CACHE_TRACKS is not None:
        return _CACHE_TRACKS

    if not os.path.exists(TRACKS_PATH):
        _CACHE_TRACKS = []
        return _CACHE_TRACKS

    with open(TRACKS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tracks = raw if isinstance(raw, list) else raw.get("tracks", [])
    if not isinstance(tracks, list):
        tracks = []

    cleaned: List[Dict[str, Any]] = []
    for t in tracks:
        if not isinstance(t, dict):
            continue
        cleaned.append(
            {
                "id": t.get("id"),
                "artist": t.get("artist") or "",
                "title": t.get("title") or "",
                "bpm": t.get("bpm") or "",
                "subgenre": t.get("subgenre") or "",
                "audio_url": t.get("audio_url") or "",
            }
        )

    _CACHE_TRACKS = cleaned
    return _CACHE_TRACKS


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / n


def _load_embeddings() -> np.ndarray:
    global _CACHE_EMB, _CACHE_EMB_N
    if _CACHE_EMB is not None and _CACHE_EMB_N is not None:
        return _CACHE_EMB

    if not os.path.exists(EMB_PATH):
        _CACHE_EMB = None
        _CACHE_EMB_N = None
        return np.zeros((0, 0), dtype=np.float32)

    emb = np.load(EMB_PATH)
    if emb.ndim != 2:
        raise RuntimeError(f"embeddings.npy must be 2D (N,D), got shape={emb.shape}")

    _CACHE_EMB = emb.astype(np.float32)
    _CACHE_EMB_N = _normalize_rows(_CACHE_EMB)
    return _CACHE_EMB


def _get_emb_norm() -> np.ndarray:
    _load_embeddings()
    return _CACHE_EMB_N if _CACHE_EMB_N is not None else np.zeros((0, 0), dtype=np.float32)


def _find_index_from_audio_url(tracks: List[Dict[str, Any]], audio_url: str) -> Optional[int]:
    """
    Trouve l'index (dans tracks/embeddings) à partir d'une URL.
    On compare le dernier segment (filename) pour être robuste.
    """
    if not audio_url:
        return None
    fn = audio_url.split("/")[-1].strip()
    if not fn:
        return None

    for i, t in enumerate(tracks):
        au = str(t.get("audio_url") or "")
        if not au:
            continue
        if au.split("/")[-1].strip() == fn:
            return i
    return None


def recommend(
    predicted_subgenre: str,
    embedding=None,
    k: int = 12,
    seed_audio_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Recommandation:
    - si embedding est fourni (liste), on fait cosine similarity vs embeddings.npy
    - sinon, si seed_audio_url fourni, on récupère l'embedding correspondant
    - sinon fallback: top subgenre (sans random pur), avec score=0

    Retour: [{artist,title,bpm,subgenre,audio_url,score}]
    """
    tracks = _load_tracks()
    if not tracks:
        return []

    embN = _get_emb_norm()
    if embN.size == 0:
        # Pas d'embeddings => fallback
        pred = (predicted_subgenre or "").strip().lower()
        playable = [t for t in tracks if t.get("audio_url")]
        same = [t for t in playable if str(t.get("subgenre") or "").strip().lower() == pred]
        pool = same if same else playable
        out = pool[:k]
        return [
            {
                "artist": t["artist"],
                "title": t["title"],
                "bpm": t["bpm"],
                "subgenre": t["subgenre"],
                "audio_url": t["audio_url"],
                "score": 0.0,
            }
            for t in out
        ]

    if len(tracks) != embN.shape[0]:
        raise RuntimeError(f"Mismatch tracks={len(tracks)} vs embeddings={embN.shape[0]}")

    # 1) Query embedding
    q = None

    # embedding vient de /recognize (track embedding de librairie)
    if isinstance(embedding, list) and len(embedding) > 0:
        q = np.array(embedding, dtype=np.float32)
        qn = q / (np.linalg.norm(q) + 1e-12)
        q = qn

    # sinon on peut chercher l'embedding via seed_audio_url
    seed_idx = None
    if q is None and seed_audio_url:
        seed_idx = _find_index_from_audio_url(tracks, seed_audio_url)
        if seed_idx is not None:
            q = embN[seed_idx]

    # si toujours rien => fallback subgenre
    if q is None:
        pred = (predicted_subgenre or "").strip().lower()
        playable = [t for t in tracks if t.get("audio_url")]
        same = [t for t in playable if str(t.get("subgenre") or "").strip().lower() == pred]
        pool = same if same else playable
        out = pool[:k]
        return [
            {
                "artist": t["artist"],
                "title": t["title"],
                "bpm": t["bpm"],
                "subgenre": t["subgenre"],
                "audio_url": t["audio_url"],
                "score": 0.0,
            }
            for t in out
        ]

    # 2) Similarités cosines
    sims = embN @ q  # (N,)

    # exclude seed si on le connait
    if seed_idx is not None:
        sims[seed_idx] = -1.0

    # 3) On ne recommande que des tracks jouables
    playable_idx = [i for i, t in enumerate(tracks) if t.get("audio_url")]
    if not playable_idx:
        return []

    sims_playable = sims[playable_idx]

    k = max(1, min(int(k), len(playable_idx)))
    top_local = np.argpartition(-sims_playable, kth=k - 1)[:k]
    top_local = top_local[np.argsort(-sims_playable[top_local])]

    out: List[Dict[str, Any]] = []
    for li in top_local:
        i = playable_idx[int(li)]
        t = tracks[i]
        out.append(
            {
                "artist": t["artist"],
                "title": t["title"],
                "bpm": t["bpm"],
                "subgenre": t["subgenre"],
                "audio_url": t["audio_url"],
                "score": float(sims[i]),
            }
        )

    return out