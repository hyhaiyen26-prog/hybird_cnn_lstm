import os
import json
import pickle
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(BASE_DIR, 'security_train', 'security_train.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'processed_data')
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 2_000_000  
USE_COLS = ['file_id', 'tid', 'label', 'api', 'index']

sample_df = pd.read_csv(TRAIN_CSV, nrows=5)
print("Các cột thực tế trong CSV:", list(sample_df.columns))
assert set(USE_COLS).issubset(sample_df.columns), f"Thiếu cột bắt buộc! Cần có: {USE_COLS}"

api_to_id = {'<PAD>': 0, '<UNK>': 1}
next_id = 2

file_seqs = {}
file_labels = {}
carryover = pd.DataFrame(columns=USE_COLS)  

def process_complete_files(df_ready):
    """Sắp xếp chuẩn (file_id, tid, index), khử lặp tối đa 2 lần và mã hóa cho các file đã trọn vẹn."""
    global next_id
    df_ready = df_ready.sort_values(['file_id', 'tid', 'index'])
    
    for fid, group in df_ready.groupby('file_id', sort=False):
        file_labels[fid] = int(group['label'].iat[0])
        seq = []
        
        for api in group['api']:
            if api not in api_to_id:
                api_to_id[api] = next_id
                next_id += 1
                
            api_id = api_to_id[api]
            
            if len(seq) >= 2 and seq[-1] == api_id and seq[-2] == api_id:
                continue
                
            seq.append(api_id)
            
        file_seqs[fid] = seq

print("Bắt đầu đọc security_train.csv (an toàn ranh giới chunk)...")

for i, chunk in enumerate(pd.read_csv(TRAIN_CSV, chunksize=CHUNK_SIZE, usecols=USE_COLS)):
    if not carryover.empty:
        chunk = pd.concat([carryover, chunk], ignore_index=True)
        
    last_fid = chunk['file_id'].iloc[-1]
    mask_last = (chunk['file_id'] == last_fid)
    
    carryover = chunk[mask_last].copy()
    complete_chunk = chunk[~mask_last]
    
    if not complete_chunk.empty:
        process_complete_files(complete_chunk)
        
    print(f"-> Đã đọc xong {(i + 1) * CHUNK_SIZE:,} dòng | Số file hoàn tất: {len(file_seqs):,}")

if not carryover.empty:
    process_complete_files(carryover)
    del carryover

all_fids = list(file_seqs.keys())
X_raw = [file_seqs[fid] for fid in all_fids]
y_raw = [file_labels[fid] for fid in all_fids]

pkl_path = os.path.join(OUTPUT_DIR, 'clean_sequences.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump({'X': X_raw, 'y': y_raw}, f)

vocab_path = os.path.join(OUTPUT_DIR, 'api_vocab.json')
with open(vocab_path, 'w', encoding='utf-8') as f:
    json.dump(api_to_id, f, indent=2)

lengths = sorted(len(s) for s in X_raw)
n = len(lengths)
print("\n" + "=" * 68)
print(f"HOÀN TẤT 100%! Tổng số mẫu thu được: {n:,} (chuẩn 13,887 file)")
print(f"Kích thước từ điển API (VOCAB_SIZE): {len(api_to_id):,}")
print(f"Độ dài chuỗi sau khử lặp -> Min: {lengths[0]} | Trung vị (50%): {lengths[n//2]} | 90%: {lengths[int(n*0.9)]} | Max: {lengths[-1]}")
print("=" * 68)