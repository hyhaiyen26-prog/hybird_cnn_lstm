\# Phân loại dòng mã độc dựa trên chuỗi API Calls (1D-CNN + LSTM)



Mã nguồn thực nghiệm cho chuyên đề Kỹ nghệ An toàn mạng: \*\*"Nghiên cứu ứng dụng mô hình học sâu trong phân loại dòng mã độc dựa trên chuỗi API Calls"\*\*.



> \*\*Lưu ý:\*\* Kho lưu trữ này chỉ phục vụ mục đích học tập và nghiên cứu an toàn thông tin; \*\*không chứa bất kỳ mẫu mã độc thực thi (`.exe`) hay dữ liệu gốc / báo cáo thô (`report.json`) nào\*\*.



\## 1. Dữ liệu và bài toán



\- \*\*Nguồn dữ liệu:\*\* Alibaba Cloud Security Malicious Program Detection (\[Tianchi](https://tianchi.aliyun.com/competition/entrance/231694/information)) — 13.887 tệp thực thi, hơn 89,8 triệu lượt gọi Windows API (\~2,7 GiB).

\- \*\*8 lớp phân loại:\*\* `0: normal`, `1: ransomware`, `2: miner`, `3: DDoS Trojan`, `4: Worm`, `5: infective virus`, `6: backdoor`, `7: Trojan`.

\- \*\*Từ điển API:\*\* 297 token (`<PAD> = 0`, `<UNK> = 1`, 295 hàm API từ `2` đến `296`).

\- \*\*Chia tập phân tầng:\*\* 70% Train (9.720) / 15% Validation (2.083) / 15% Test (2.084), `RANDOM\_SEED = 42`.



\## 2. Cài đặt



Khuyến nghị Python 3.10+ (hoặc Google Colab bật T4 GPU khi huấn luyện):



```bash

pip install -r requirements.txt

```



\## 3. Thứ tự chạy



1\. \*\*Tiền xử lý dữ liệu (`processing.py`)\*\*

&#x20;  Đặt tệp `security\_train.csv` vào `security\_train/security\_train.csv`, sau đó chạy:

&#x20;  ```bash

&#x20;  python processing.py

&#x20;  ```

&#x20;  Tạo ra `processed\_data/clean\_sequences.pkl` và `processed\_data/api\_vocab.json`.

&#x20;  \*(Lưu ý: mã nguồn giả định các dòng có cùng `file\_id` trong CSV gốc nằm liền kề nhau và dựng từ điển trên toàn bộ `security\_train.csv` trước khi chia tập.)\*



2\. \*\*Huấn luyện và đánh giá (`train.py`)\*\*

&#x20;  Chỉnh `MAX\_SEQ\_LEN`, `KERNEL\_SIZE`, `POOL\_SIZE` ở đầu tệp để tái lập từng cấu hình thực nghiệm, sau đó chạy:

&#x20;  ```bash

&#x20;  python train.py

&#x20;  ```

&#x20;  Nếu để dữ liệu trên Google Drive (khi chạy Colab), truyền thêm biến môi trường `DATA\_DIR` và `OUTPUT\_DIR`.



3\. \*\*Trích xuất chuỗi API từ Cuckoo Sandbox (`extract\_cuckoo\_api.py`)\*\*

&#x20;  Chạy trên máy chủ Ubuntu sau khi Cuckoo Sandbox phân tích xong các mẫu kiểm thử:

&#x20;  ```bash

&#x20;  python3 extract\_cuckoo\_api.py

&#x20;  ```

&#x20;  Xuất tệp `raw\_cuckoo\_apis.json` (đổi đường dẫn thư mục phân tích qua biến `CUCKOO\_ANALYSES\_DIR` nếu cần).



4\. \*\*Tiền xử lý và suy luận mẫu mới (`predict\_cuckoo.py`)\*\*

&#x20;  Đặt `raw\_cuckoo\_apis.json` cùng thư mục với mã nguồn và mô hình `models/best\_cnn\_lstm\_len4000.keras`, sau đó chạy:

&#x20;  ```bash

&#x20;  python predict\_cuckoo.py

&#x20;  ```



\## 4. Kết quả thực nghiệm trên tập kiểm thử Alibaba Cloud



| Cấu hình | Test Loss | Test Accuracy | Macro-F1 | Weighted-F1 |

| :--- | :---: | :---: | :---: | :---: |

| Cơ sở: `T=2000, k=3, p=2` | 0,5369 | 83,73% | 0,6836 | 0,8435 |

| \*\*Cấu hình 2.1: `T=4000, k=3, p=2`\*\* | \*\*0,4860\*\* | \*\*85,60%\*\* | \*\*0,7088\*\* | \*\*0,8589\*\* |

| Cấu hình 2.2: `T=2000, k=3, p=4` | 0,5838 | 83,06% | 0,6660 | 0,8371 |

| Cấu hình 2.3: `T=2000, k=5, p=2` | 0,5269 | 84,98% | 0,7011 | 0,8548 |

