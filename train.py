import os
import json
import pickle
import random
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    MaxPooling1D,
    LSTM,
    GlobalMaxPooling1D,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & SIÊU THAM SỐ
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "processed_data"))
DATA_PATH = os.path.join(DATA_DIR, "clean_sequences.pkl")
VOCAB_PATH = os.path.join(DATA_DIR, "api_vocab.json")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(BASE_DIR, "models"))

# Kịch bản 1 (cơ sở): MAX_SEQ_LEN=2000, KERNEL_SIZE=3, POOL_SIZE=2
# Cấu hình 2.1 (tối ưu): MAX_SEQ_LEN=4000, KERNEL_SIZE=3, POOL_SIZE=2
# Cấu hình 2.2: MAX_SEQ_LEN=2000, KERNEL_SIZE=3, POOL_SIZE=4
# Cấu hình 2.3: MAX_SEQ_LEN=2000, KERNEL_SIZE=5, POOL_SIZE=2
MAX_SEQ_LEN = 4000
EMBEDDING_DIM = 64
CONV_FILTERS = 64
KERNEL_SIZE = 3
POOL_SIZE = 2
LSTM_UNITS = 64
DENSE_UNITS = 64
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 40
RANDOM_SEED = 42

CLASS_NAMES = [
    "normal",
    "ransomware",
    "miner",
    "DDoS Trojan",
    "Worm",
    "infective virus",
    "backdoor",
    "Trojan",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ==============================================================================
# 2. NẠP DỮ LIỆU SẠCH, CHIA TẬP (70/15/15) VÀ ĐỆM CHUỖI (PADDING)
# ==============================================================================
def load_and_prepare_data(pkl_path, vocab_path):
    with open(vocab_path, "r", encoding="utf-8") as f:
        api_vocab = json.load(f)
    vocab_size = len(api_vocab)

    print(f"[*] Đang nạp dữ liệu sạch từ: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X_raw = data["X"]
    y_raw = np.array(data["y"], dtype=np.int32)

    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y_raw, test_size=0.30, random_state=RANDOM_SEED, stratify=y_raw
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )

    X_train = pad_sequences(
        X_train_raw, maxlen=MAX_SEQ_LEN, dtype="int32", padding="post", truncating="post", value=0
    )
    X_val = pad_sequences(
        X_val_raw, maxlen=MAX_SEQ_LEN, dtype="int32", padding="post", truncating="post", value=0
    )
    X_test = pad_sequences(
        X_test_raw, maxlen=MAX_SEQ_LEN, dtype="int32", padding="post", truncating="post", value=0
    )

    print(f"[+] Kích thước từ điển (VOCAB_SIZE): {vocab_size}")
    print(f"[+] Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), vocab_size, class_weights


# ==============================================================================
# 3. XÂY DỰNG KIẾN TRÚC MÔ HÌNH LAI 1D-CNN + LSTM
# ==============================================================================
def build_hybrid_cnn_lstm(vocab_size, embedding_dim, max_len, num_classes=8):
    model = Sequential([
        Input(shape=(max_len,), dtype="int32", name="api_sequence_input"),
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=False,
            name="api_embedding",
        ),
        Dropout(0.2, name="dropout"),

        Conv1D(
            filters=CONV_FILTERS,
            kernel_size=KERNEL_SIZE,
            activation="relu",
            padding="same",
            name=f"conv1d_ngram{KERNEL_SIZE}",
        ),
        BatchNormalization(name="batch_normalization"),
        MaxPooling1D(pool_size=POOL_SIZE, name="maxpool_1d"),

        LSTM(
            units=LSTM_UNITS,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.0,
            name="lstm_layer",
        ),
        GlobalMaxPooling1D(name="global_max_pool"),

        Dense(DENSE_UNITS, activation="relu", name="dense_hidden"),
        Dropout(0.5, name="dropout_1"),
        Dense(num_classes, activation="softmax", name="output_softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ==============================================================================
# 4. CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==============================================================================
def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), vocab_size, class_weights = (
        load_and_prepare_data(DATA_PATH, VOCAB_PATH)
    )

    model = build_hybrid_cnn_lstm(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        max_len=MAX_SEQ_LEN,
        num_classes=len(CLASS_NAMES),
    )
    model.summary()

    if KERNEL_SIZE == 3 and POOL_SIZE == 2:
        suffix = f"len{MAX_SEQ_LEN}"
    else:
        suffix = f"len{MAX_SEQ_LEN}_k{KERNEL_SIZE}_p{POOL_SIZE}"
    best_model_path = os.path.join(OUTPUT_DIR, f"best_cnn_lstm_{suffix}.keras")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=best_model_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    print(
        f"\n[*] Bắt đầu huấn luyện: MAX_SEQ_LEN={MAX_SEQ_LEN}, "
        f"KERNEL_SIZE={KERNEL_SIZE}, POOL_SIZE={POOL_SIZE}..."
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    history_path = os.path.join(OUTPUT_DIR, f"history_{suffix}.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f,
            indent=2,
        )

    print("\n[*] Đánh giá mô hình trên tập Test:")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[+] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%\n")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("=== BÁO CÁO PHÂN LOẠI CHI TIẾT (CLASSIFICATION REPORT) ===")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("=== MA TRẬN NHẦM LẪN (CONFUSION MATRIX) ===")
    print(confusion_matrix(y_test, y_pred))

    print(f"\n[+] Hoàn tất! Model lưu tại: '{best_model_path}'")
    print(f"[+] Lịch sử huấn luyện lưu tại: '{history_path}'")


if __name__ == "__main__":
    main()