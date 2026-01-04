# ai-engine/inference.py
from __future__ import annotations

import os
import json
import math
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Audio + model
import librosa
import tensorflow as tf


BASE_DIR = os.path.dirname(__file__)

# --- Files (ajuste uniquement si ton dossier diffère) ---
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

TRACKS_PATH = os.path.join(DATA_DIR, "tracks.json")
EMB_PATH = os.path.join(DATA_DIR, "embeddings.npy")
IDX_MAP_PATH = os.path.join(DATA_DIR, "idx_map.json")

MODEL_PATH = os.path.join(MODELS_DIR, "genre_cnn_v2.keras")

# --- Feature extraction params (match ton Xv.npy: (128, 431, 1)) ---
SR = 22050
N_MELS = 128
N_FFT = 2048
HOP = 512
TARGET_FRAMES = 431  # temps
EPS = 1e-8

# --- Cache ---
_CACHE_TRACKS: Optional[List[Dict[str, Any]]] = None
_CACHE_EMB: Optional[np.ndarray] = None
_CACHE_IDX_MAP: Optional[List[Optional[int]]] = None

# map: track_id -> index in tracks
_ID_TO_TRACKIDX: Optional[Dict[str, int]] = None
# map: audio_url -> index in tracks (if unique)
_URL_TO_TRACKIDX: Optional[Dict[str, int]] = None

# model cache
_MODEL: Optional[tf.keras.Model] = None
_FEAT_MODEL: Optional[tf.keras.Model] = None


# ----------------------------
# Utilities
# ----------------------------
def _safe_lower(s: Any) -> str:
    return str(s or "").strip().lower()

def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _load_tracks() -> List[Dict[str, Any]]:
    global _CACHE_TRACKS, _ID_TO_TRACKIDX, _URL_TO_TRACKIDX
    if _CACHE_TRACKS is not None:
        return _CACHE_TRACKS

    if not os.path.exists(TRACKS_PATH):
        _CACHE_TRACKS = []
        _ID_TO_TRACKIDX = {}
        _URL_TO_TRACKIDX = {}
        return _CACHE_TRACKS

    raw = _load_json(TRACKS_PATH)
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
                "artist": t.get("artist"),
                "title": t.get("title"),
                "bpm": t.get("bpm"),
                "subgenre": t.get("subgenre"),
                "audio_url": t.get("audio_url"),
            }
        )

    _CACHE_TRACKS = cleaned

    # build maps
    _ID_TO_TRACKIDX = {}
    _URL_TO_TRACKIDX = {}
    for i, t in enumerate(cleaned):
        tid = str(t.get("id") or "").strip()
        if tid:
            _ID_TO_TRACKIDX[tid] = i

        url = str(t.get("audio_url") or "").strip()
        # on mappe l'url si non vide
        if url and url not in _URL_TO_TRACKIDX:
            _URL_TO_TRACKIDX[url] = i

    return _CACHE_TRACKS

def _load_embeddings() -> np.ndarray:
    global _CACHE_EMB
    if _CACHE_EMB is not None:
        return _CACHE_EMB

    if not os.path.exists(EMB_PATH):
        _CACHE_EMB = np.zeros((0, 256), dtype=np.float32)
        return _CACHE_EMB

    emb = np.load(EMB_PATH)
    if emb.ndim != 2:
        emb = emb.reshape(emb.shape[0], -1)
    _CACHE_EMB = emb.astype(np.float32)
    return _CACHE_EMB

def _load_idx_map() -> List[Optional[int]]:
    global _CACHE_IDX_MAP
    if _CACHE_IDX_MAP is not None:
        return _CACHE_IDX_MAP

    if not os.path.exists(IDX_MAP_PATH):
        _CACHE_IDX_MAP = []
        return _CACHE_IDX_MAP

    raw = _load_json(IDX_MAP_PATH)
    idx_map = raw.get("idx_map", []) if isinstance(raw, dict) else []
    # idx_map: list of either int or None, length = len(tracks)
    out: List[Optional[int]] = []
    for x in idx_map:
        if x is None:
            out.append(None)
        else:
            try:
                out.append(int(x))
            except Exception:
                out.append(None)
    _CACHE_IDX_MAP = out
    return _CACHE_IDX_MAP


def _cosine_sim_matrix(vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """cosine similarity between vec (D,) and mat (N,D) => (N,)"""
    if mat.size == 0:
        return np.zeros((0,), dtype=np.float32)

    v = vec.astype(np.float32)
    M = mat.astype(np.float32)

    v_norm = np.linalg.norm(v) + EPS
    M_norm = np.linalg.norm(M, axis=1) + EPS
    sims = (M @ v) / (M_norm * v_norm)
    return sims


def _knn_predict(
    query_emb: np.ndarray,
    k: int = 15,
) -> Tuple[str, float, List[Dict[str, Any]]]:
    """
    KNN sur embeddings.npy (index-space).
    Retourne: predicted_subgenre, confidence, top5_debug
    """
    tracks = _load_tracks()
    emb = _load_embeddings()
    idx_map = _load_idx_map()

    if emb.shape[0] == 0 or len(tracks) == 0:
        return "unknown", 0.0, []

    # cosine sim
    sims = _cosine_sim_matrix(query_emb, emb)

    # top k indices in embedding space
    k = max(1, min(int(k), sims.shape[0]))
    top_idx = np.argsort(-sims)[:k]

    # convert embedding index -> track index via idx_map
    # idx_map is track_idx -> emb_idx, so we need reverse map
    # build reverse once here
    rev: Dict[int, int] = {}
    for track_i, emb_i in enumerate(idx_map):
        if emb_i is None:
            continue
        if 0 <= emb_i < emb.shape[0]:
            rev[int(emb_i)] = int(track_i)

    votes: Dict[str, float] = {}
    top5: List[Dict[str, Any]] = []

    for rank, e_i in enumerate(top_idx):
        sim = float(sims[int(e_i)])
        track_i = rev.get(int(e_i), None)
        if track_i is None or track_i >= len(tracks):
            continue
        sg = _safe_lower(tracks[track_i].get("subgenre"))
        if not sg:
            continue
        # vote pondéré par sim
        votes[sg] = votes.get(sg, 0.0) + sim

        if len(top5) < 5:
            tid = tracks[track_i].get("id")
            top5.append({"id": tid, "subgenre": sg, "sim": sim})

    if not votes:
        return "unknown", 0.0, top5

    # predicted = max vote
    pred = max(votes.items(), key=lambda kv: kv[1])[0]

    # confidence = (vote_pred / sum_votes) clamp 0..1
    total = sum(votes.values()) + EPS
    conf = float(votes[pred] / total)
    conf = max(0.0, min(1.0, conf))

    return pred, conf, top5


# ----------------------------
# Model / embedding from audio
# ----------------------------
def _load_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    global _MODEL, _FEAT_MODEL

    if _MODEL is not None and _FEAT_MODEL is not None:
        return _MODEL, _FEAT_MODEL

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)

    # feature layer: try penultimate; fallback to last conv-ish
    layer = None
    if len(model.layers) >= 2:
        layer = model.layers[-2]
    else:
        layer = model.layers[-1]

    feat_model = tf.keras.Model(inputs=model.input, outputs=layer.output)

    _MODEL = model
    _FEAT_MODEL = feat_model
    return model, feat_model


def _audio_to_x(path: str) -> np.ndarray:
    """
    Convert audio file -> model input shape (1, 128, 431, 1)
    """
    y, sr = librosa.load(path, sr=SR, mono=True)

    # mel spectrogram
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS,
        power=2.0,
    )

    # log scale
    S = np.log(S + EPS).astype(np.float32)  # (128, T)

    # pad / truncate time dimension to TARGET_FRAMES
    T = S.shape[1]
    if T < TARGET_FRAMES:
        pad = TARGET_FRAMES - T
        S = np.pad(S, ((0, 0), (0, pad)), mode="constant")
    elif T > TARGET_FRAMES:
        S = S[:, :TARGET_FRAMES]

    # add channel and batch
    X = S[:, :, None]  # (128, 431, 1)
    X = X[None, ...]   # (1, 128, 431, 1)
    return X.astype(np.float32)


def _extract_embedding_from_audio(path: str) -> np.ndarray:
    """
    Returns embedding vector (D,)
    """
    _, feat_model = _load_model()
    X = _audio_to_x(path)

    feat = feat_model.predict(X, verbose=0)

    feat = np.array(feat)
    # flatten consistent
    if feat.ndim == 4:
        # (1,H,W,C) -> (C,)
        feat = feat.mean(axis=(1, 2))[0]
    elif feat.ndim == 3:
        # (1,T,C) -> (C,)
        feat = feat.mean(axis=1)[0]
    elif feat.ndim == 2:
        # (1,C) -> (C,)
        feat = feat[0]
    else:
        feat = feat.reshape(feat.shape[0], -1)[0]

    feat = feat.astype(np.float32)
    return feat


# ----------------------------
# Public API (used by main.py)
# ----------------------------
def recognize_from_filename(filename: str, k: int = 15) -> Dict[str, Any]:
    """
    filename peut être:
    - "000001.mp3" (track id)
    - "acidtechno1.mp3" (basename)
    - une URL audio_url complète
    """
    tracks = _load_tracks()
    idx_map = _load_idx_map()
    emb = _load_embeddings()

    if not tracks or emb.shape[0] == 0:
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": "missing tracks or embeddings",
            "debug": {"filename": filename},
        }

    name = str(filename or "").strip()

    # 1) if it's an exact audio_url
    track_idx = None
    if _URL_TO_TRACKIDX and name in _URL_TO_TRACKIDX:
        track_idx = _URL_TO_TRACKIDX[name]

    # 2) if it's a track id like 000001.mp3
    if track_idx is None and _ID_TO_TRACKIDX:
        # sometimes we receive "acidtechno1.mp3": try to match id by search in audio_url
        if name in _ID_TO_TRACKIDX:
            track_idx = _ID_TO_TRACKIDX[name]
        else:
            # match by url containing basename
            base = os.path.basename(name)
            if base and _URL_TO_TRACKIDX:
                # find first track where audio_url endswith base
                for url, ti in _URL_TO_TRACKIDX.items():
                    if url.endswith("/" + base) or url.endswith(base):
                        track_idx = ti
                        break

    if track_idx is None:
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": "track not found in tracks.json",
            "debug": {"filename": filename},
        }

    # map track index -> embedding index
    if track_idx >= len(idx_map):
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": "idx_map out of range",
            "debug": {"filename": filename, "track_idx": track_idx},
        }

    e_idx = idx_map[track_idx]
    if e_idx is None or not (0 <= int(e_idx) < emb.shape[0]):
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": "no embedding for this track",
            "debug": {"filename": filename, "track_idx": track_idx, "emb_idx": e_idx},
        }

    query = emb[int(e_idx)]
    pred, conf, top5 = _knn_predict(query, k=k)

    return {
        "predicted_subgenre": pred,
        "confidence": float(conf),
        "embedding": query.astype(float).tolist(),
        "debug": {
            "filename": filename,
            "track_idx": track_idx,
            "emb_idx": int(e_idx),
            "k": int(k),
            "top5": top5,
        },
    }


def recognize_from_audio_file(path: str, name_hint: Optional[str] = None, k: int = 15, **kwargs) -> Dict[str, Any]:
    """
    Analyse vraie d'un fichier uploadé:
    - extrait embedding via modèle keras
    - KNN sur embeddings.npy
    """
    try:
        if not os.path.exists(path):
            return {
                "predicted_subgenre": "unknown",
                "confidence": 0.0,
                "embedding": None,
                "error": f"file not found: {path}",
                "debug": {"name_hint": name_hint},
            }

        emb = _extract_embedding_from_audio(path)
        pred, conf, top5 = _knn_predict(emb, k=k)

        return {
            "predicted_subgenre": pred,
            "confidence": float(conf),
            "embedding": emb.astype(float).tolist(),
            "debug": {
                "name_hint": name_hint,
                "k": int(k),
                "top5": top5,
            },
        }

    except Exception as e:
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": f"upload failed: {e}",
            "debug": {"name_hint": name_hint},
        }


def recognize_from_audio_b64(audio_b64: str, name_hint: Optional[str] = None, k: int = 15) -> Dict[str, Any]:
    """
    Optionnel (si tu veux envoyer du base64 depuis Next).
    """
    try:
        import base64

        raw = base64.b64decode(audio_b64)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(raw)
            tmp.flush()
            return recognize_from_audio_file(tmp.name, name_hint=name_hint, k=k)

    except Exception as e:
        return {
            "predicted_subgenre": "unknown",
            "confidence": 0.0,
            "embedding": None,
            "error": f"b64 failed: {e}",
            "debug": {"name_hint": name_hint},
        }