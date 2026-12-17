import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSES_DIR = os.environ.get(
    "CUCKOO_ANALYSES_DIR", os.path.expanduser("~/.cuckoo/storage/analyses")
)
OUTPUT_FILE = os.path.join(BASE_DIR, "raw_cuckoo_apis.json")

# Ánh xạ mã tác vụ Cuckoo -> (tên tệp, nhãn thực tế)
TASKS = {
    3: ("7z2606-x64.exe", "normal"),
    4: ("backdoor_sample.exe", "backdoor"),
    5: ("miner_sample.exe", "miner"),
    6: ("putty.exe", "normal"),
    7: ("ransomware_sample.exe", "ransomware"),
    8: ("trojan_sample.exe", "Trojan"),
}


def extract_api_sequence(report_path):
    with open(report_path, "r", encoding="utf-8", errors="ignore") as f:
        report = json.load(f)

    api_seq = []
    processes = report.get("behavior", {}).get("processes", [])
    for proc in processes:
        for call in proc.get("calls", []):
            api_name = call.get("api")
            if api_name:
                api_seq.append(api_name)
    return api_seq


def main():
    results = []
    print("=" * 72)
    print(f"{'Task ID':<9} | {'Tên tệp mẫu':<24} | {'Nhãn thực tế':<14} | Số API trích xuất")
    print("-" * 72)

    for task_id, (filename, label) in TASKS.items():
        report_path = os.path.join(ANALYSES_DIR, str(task_id), "reports", "report.json")
        if not os.path.exists(report_path):
            print(f"#{task_id:<8} | {filename:<24} | {label:<14} | Không tìm thấy tệp")
            continue

        apis = extract_api_sequence(report_path)
        print(f"#{task_id:<8} | {filename:<24} | {label:<14} | {len(apis)} lời gọi")
        results.append({
            "task_id": task_id,
            "filename": filename,
            "true_label": label,
            "apis": apis,
        })

    print("=" * 72)
    if not results:
        print("[!] Không trích xuất được mẫu nào. Kiểm tra lại ANALYSES_DIR và TASKS.")
        return

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"[+] Hoàn tất trích xuất! Dữ liệu chuỗi API thô lưu tại: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()