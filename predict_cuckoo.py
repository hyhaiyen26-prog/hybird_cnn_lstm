import os
import json
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(BASE_DIR, "processed_data", "api_vocab.json")
INPUT_JSON = os.path.join(BASE_DIR, "raw_cuckoo_apis.json")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_cnn_lstm_len4000.keras")

PAD_ID = 0
UNK_ID = 1
MAX_SEQ_LEN = 4000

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


def deduplicate_max_k(api_list, max_repeat=2):
    """Giữ lại tối đa max_repeat lần xuất hiện liên tiếp của cùng một hàm API."""
    result = []
    prev = None
    count = 0
    for api in api_list:
        if api == prev:
            count += 1
            if count <= max_repeat:
                result.append(api)
        else:
            prev = api
            count = 1
            result.append(api)
    return result


def encode_and_pad(api_list, vocab, max_len=MAX_SEQ_LEN):
    dedup = deduplicate_max_k(api_list, max_repeat=2)
    encoded = [vocab.get(api, UNK_ID) for api in dedup]
    unk_count = sum(1 for token in encoded if token == UNK_ID)

    if len(encoded) >= max_len:
        seq = encoded[:max_len]
    else:
        seq = encoded + [PAD_ID] * (max_len - len(encoded))

    return np.array(seq, dtype=np.int32), len(dedup), unk_count


def main():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        api_vocab = json.load(f)

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        cuckoo_samples = json.load(f)

    if not cuckoo_samples:
        print("[!] Tệp dữ liệu đầu vào rỗng.")
        return

    encoded_rows = []
    print("=" * 84)
    print(
        f"{'Task ID':<8} | {'Tên tệp mẫu':<22} | {'API thô':>8} | "
        f"{'Sau khử lặp':>11} | {'Tỷ lệ <UNK>':>11} | Kích thước"
    )
    print("-" * 84)

    for sample in cuckoo_samples:
        apis = sample.get("apis", [])
        seq, dedup_len, unk_count = encode_and_pad(apis, api_vocab, MAX_SEQ_LEN)
        unk_rate = (unk_count / dedup_len * 100.0) if dedup_len > 0 else 0.0
        encoded_rows.append(seq)
        print(
            f"#{sample.get('task_id', '?'):<7} | {sample.get('filename', 'unknown'):<22} | "
            f"{len(apis):>8} | {dedup_len:>11} | {unk_rate:>10.2f}% | (1, {MAX_SEQ_LEN})"
        )

    print("=" * 84)
    X_cuckoo = np.stack(encoded_rows)
    print(f"[+] Hoàn tất tiền xử lý! Ma trận đầu vào X_cuckoo có kích thước: {X_cuckoo.shape}\n")

    best_model = tf.keras.models.load_model(MODEL_PATH)
    probs = best_model.predict(X_cuckoo, verbose=0)
    preds = np.argmax(probs, axis=1)

    print("=" * 84)
    print(
        f"{'Task ID':<8} | {'Tên tệp mẫu':<22} | {'Nhãn thực tế':<14} | "
        f"{'Nhãn dự đoán':<19} | Độ tin cậy"
    )
    print("-" * 84)

    for i, sample in enumerate(cuckoo_samples):
        pred_id = int(preds[i])
        conf = float(probs[i, pred_id]) * 100.0
        pred_label = f"{pred_id}: {CLASS_NAMES[pred_id]}"
        true_label = sample.get("true_label", "unknown")
        print(
            f"#{sample.get('task_id', '?'):<7} | {sample.get('filename', 'unknown'):<22} | "
            f"{true_label:<14} | {pred_label:<19} | {conf:>6.2f}%"
        )

    print("=" * 84)


if __name__ == "__main__":
    main()