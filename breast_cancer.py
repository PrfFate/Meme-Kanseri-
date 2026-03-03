import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import warnings
warnings.filterwarnings("ignore")

tf.random.set_seed(42)
np.random.seed(42)

# veriyi oku
data = pd.read_csv("data.csv")

# id sütunu işe yaramaz, sil. Unnamed adında boş sütun varsa onu da sil
drop_cols = [c for c in data.columns if "id" in c.lower() or "Unnamed" in c]
data.drop(columns=drop_cols, inplace=True)

# M = 1 (kötü huylu), B = 0 (iyi huylu)
data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

print("Veri Genel Bakış")
print(f"Boyut: {data.shape}")
print(f"Eksik değer: {data.isnull().sum().sum()}")
print(f"\nSınıf Dağılımı:\n{data['diagnosis'].value_counts().rename({0:'Benign', 1:'Malignant'})}")

# özellikler ve hedef değişkeni ayır
X = data.drop("diagnosis", axis=1).values
y = data["diagnosis"].values

# train-test ayrımı, stratify ile sınıf oranlarını koru
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# sinir ağı için mutlaka ölçekleme gerekli
# fit sadece train'e, test'e sadece transform uygulanır
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# model mimarisi
def build_model(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = build_model(X_train.shape[1])
model.summary()

# earlystopping: val_loss iyileşmezse dur, en iyi ağırlıkları geri al
# reducelronplateau: öğrenme takılınca hızı düşür
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=25,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    )
]

# eğit
history = model.fit(
    X_train, y_train,
    epochs=300,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# tahmin
y_pred_proba = model.predict(X_test).flatten()
y_pred       = (y_pred_proba >= 0.5).astype(int)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_pred_proba)

print("\n" + "="*55)
print("  METRIK SONUCLARI")
print("="*55)
print(f"  Accuracy  (Dogruluk)   : {acc:.4f}")
print(f"  Precision (Kesinlik)   : {prec:.4f}")
print(f"  Recall    (Duyarlilik) : {rec:.4f}")
print(f"  F1-Score               : {f1:.4f}")
print(f"  AUC-ROC                : {auc:.4f}")
print("="*55)

print("\nDetayli Siniflandirma Raporu:")
print(classification_report(y_test, y_pred, target_names=["Benign (Iyi)", "Malignant (Kotu)"]))

# threshold analizi
# kanser gibi kritik problemlerde recall daha onemli
# threshold dusurulunce daha cok hasta "malignant" isaretlenir -> recall artar
print("\n" + "="*55)
print("  THRESHOLD ANALIZI (Recall vs Precision)")
print("="*55)
print(f"{'Threshold':<12} {'Recall':<12} {'Precision':<12} {'F1':<10}")
print("-"*46)
for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    y_p = (y_pred_proba >= thr).astype(int)
    r   = recall_score(y_test, y_p)
    p   = precision_score(y_test, y_p)
    f   = f1_score(y_test, y_p)
    print(f"{thr:<12} {r:.4f}       {p:.4f}       {f:.4f}")
print("="*55)
print("Not: Medikal uygulamalarda dusuk threshold -> yuksek Recall tercih edilir.")

# gorsellestirme
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Meme Kanseri MLP Siniflandirma Sonuclari", fontsize=16)

axes[0, 0].plot(history.history["loss"],     label="Egitim Loss",    color="steelblue")
axes[0, 0].plot(history.history["val_loss"], label="Validasyon Loss", color="tomato")
axes[0, 0].set_title("Loss Egrisi")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Binary Crossentropy")
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

axes[0, 1].plot(history.history["accuracy"],     label="Egitim Accuracy",    color="steelblue")
axes[0, 1].plot(history.history["val_accuracy"], label="Validasyon Accuracy", color="tomato")
axes[0, 1].set_title("Accuracy Egrisi")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Accuracy")
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=axes[1, 0],
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)
axes[1, 0].set_title("Confusion Matrix")
axes[1, 0].set_ylabel("Gercek Deger")
axes[1, 0].set_xlabel("Tahmin Edilen")

fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
axes[1, 1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Egrisi (AUC = {auc:.4f})")
axes[1, 1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Rastgele Siniflandirici")
axes[1, 1].set_title("ROC Egrisi")
axes[1, 1].set_xlabel("False Positive Rate")
axes[1, 1].set_ylabel("True Positive Rate (Duyarlilik)")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("breast_cancer_results.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nGorseller 'breast_cancer_results.png' olarak kaydedildi.")
