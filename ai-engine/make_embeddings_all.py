import numpy as np
import tensorflow as tf
import os

BASE = "/Users/lafavorite/Desktop/djtool_local"
X_PATH = os.path.join(BASE, "Xv.npy")
MODEL_PATH = os.path.join(BASE, "genre_cnn_v2.keras")
OUT_PATH = "embeddings_all.npy"

print("Loading X from:", X_PATH)
X = np.load(X_PATH)
print("✅ X shape:", X.shape)

print("Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✅ model loaded:", type(model))

# ✅ Important: "build" le modèle en le faisant passer une fois
print("Building model by calling it once...")
_ = model(X[:1], training=False)
print("✅ model built")

# ✅ Choix de la couche: on prend l’avant-dernière
layer = model.layers[-2]
print("Using layer:", layer.name, "output rank maybe unknown until call")

# ✅ Crée un modèle features: input = input du modèle, output = sortie de la couche
feat_model = tf.keras.Model(inputs=model.inputs, outputs=layer.output)

print("Extracting embeddings…")
feat = feat_model.predict(X, batch_size=8, verbose=1)

# ✅ Si sortie 4D -> pooling spatial -> (N, C)
if feat.ndim == 4:
    feat = feat.mean(axis=(1, 2))

# ✅ Flatten safety
feat = feat.reshape(feat.shape[0], -1).astype(np.float32)

np.save(OUT_PATH, feat)
print("✅ saved", OUT_PATH, "shape=", feat.shape)
