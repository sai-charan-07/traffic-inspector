"""OPTIONAL - the paper's CNN + BiGRU + Attention classifier (binary: normal vs attack).
NOT TESTED in the build environment (it had no TensorFlow). Run it on Google Colab (free) or any
machine with `pip install tensorflow`. It is NOT used by app.py; it is for learning/experiments.
Not implemented: ALO hyper-parameter tuning (paper step 4). Hyper-parameters here are sensible defaults.

Usage:  python train_deep_colab.py --data ../data/KDDTrain_.txt --epochs 20
"""
import argparse, json, os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from ids_core import load_kdd, Preprocessor

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=20)
a = ap.parse_args()

X, y = load_kdd(a.data)
yb = (y != "normal").astype(int).values
Xtr, Xte, ytr, yte = train_test_split(X, yb, test_size=0.2, stratify=yb, random_state=42)
pre = Preprocessor().fit(Xtr)
sel = json.load(open(os.path.join("model", "selected_features.json")))      # MVO result from train.py
idx = sorted(i for c in sel for i in pre.groups_[c])
Etr, Ete = pre.transform(Xtr)[:, idx][..., None], pre.transform(Xte)[:, idx][..., None]  # (n, features, 1)


@keras.saving.register_keras_serializable()
class Attention(layers.Layer):
    """Learns a weight per time-step (softmax) and returns the weighted sum - the 'AM' in the paper."""
    def build(self, shape):
        self.score = layers.Dense(1, activation="tanh")
    def call(self, h):
        w = tf.nn.softmax(self.score(h), axis=1)
        return tf.reduce_sum(w * h, axis=1)


inp = keras.Input(shape=(Etr.shape[1], 1))
x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)   # CNN: local patterns
x = layers.MaxPooling1D(2)(x)
x = layers.Bidirectional(layers.GRU(64, return_sequences=True))(x)  # BiGRU: both directions
x = Attention()(x)                                                  # attention: focus on key features
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inp, out)
model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
model.fit(Etr, ytr, validation_split=0.1, epochs=a.epochs, batch_size=256,
          callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
print(classification_report(yte, (model.predict(Ete) > 0.5).astype(int), target_names=["normal", "attack"]))
model.save(os.path.join("model", "ids_cnn_bigru_am.keras"))
