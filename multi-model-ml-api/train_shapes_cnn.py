import glob, os, sys
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

DATA = sys.argv[1]
OUT = sys.argv[2]
CLASSES = ["circles", "squares", "triangles"]  # same order as the original model / API
SEED = 42
tf.keras.utils.set_random_seed(SEED)

def load(path):
    # identical to vaja7/app/utils.py decode_slika
    img = Image.open(path)
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    img = img.convert("RGB").convert("L").resize((100, 100))
    return np.array(img, dtype=np.float32) / 255.0

X, y = [], []
for i, c in enumerate(CLASSES):
    for p in sorted(glob.glob(os.path.join(DATA, c, "*"))):
        X.append(load(p)); y.append(i)
X = np.array(X)[..., None]; y = np.array(y)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=SEED)
print("train/val/test:", len(X_tr), len(X_va), len(X_te))

aug = tf.keras.Sequential([
    layers.RandomRotation(0.15, fill_mode="constant", fill_value=1.0),
    layers.RandomTranslation(0.1, 0.1, fill_mode="constant", fill_value=1.0),
    layers.RandomZoom(0.15, fill_mode="constant", fill_value=1.0),
    layers.RandomFlip("horizontal"),
])

model = models.Sequential([
    layers.Input((100, 100, 1)),
    aug,
    layers.Conv2D(16, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(3, activation="softmax"),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=150, batch_size=16, verbose=2,
          callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)])

pred = model.predict(X_te, verbose=0).argmax(1)
print("TEST accuracy:", (pred == y_te).mean())
print(classification_report(y_te, pred, target_names=CLASSES, digits=3))
print(confusion_matrix(y_te, pred))
model.save(OUT)
print("saved", OUT, os.path.getsize(OUT), "bytes")
