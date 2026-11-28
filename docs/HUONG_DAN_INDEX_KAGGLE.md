# Hướng dẫn: tạo index một lần, dùng lại trên Kaggle

## Ý tưởng

```
[Làm 1 lần]   corpus.jsonl ──(AI rút facts)──> *_openie.jsonl ──(tính vector + dựng đồ thị)──> thư mục index ──> file .zip
[Mỗi lần train] notebook training ──(open_prebuilt)──> mở thư mục index, dùng ngay, không index lại
```

Hiện tại chỉ làm cho **PubMedQA** (1.000 bài trong `RAG_2_CORPUS/pubmedqa/corpus.jsonl`). Kết quả là thư mục `index_pubmedqa`.

## Thư mục index chứa gì

| File / thư mục | Là gì |
|---|---|
| `index_config.json` | Cấu hình dùng lúc tạo index. Lúc mở lại, code đọc file này nên cấu hình luôn khớp |
| `openie.jsonl` | Facts AI đã rút ra cho từng bài (giữ lại để xem hoặc dựng lại index) |
| `index_stats.json` | Thống kê: số bài, số facts, số nút và cạnh của đồ thị, tỉ lệ bài rỗng |
| `retrieval_eval_*.json` | Kết quả bước kiểm tra tìm kiếm (nếu đã chạy) |
| `precomputed_..._bge-small.../` | Dữ liệu chính: vector (file `.parquet`), đồ thị (`graph.pickle`), facts (`openie_state.json`) |

## Những gì đã thêm vào repo

| File | Việc |
|---|---|
| `scripts/index_corpus.py` | Script chính, 5 lệnh: `extract`, `inspect`, `build`, `evaluate`, `package` |
| `notebooks/build_index_kaggle.ipynb` | Notebook Kaggle chạy toàn bộ quy trình |
| `src/routerag/prebuilt.py` | `open_prebuilt(...)`: mở index đã tạo |
| `src/routerag/information_extraction/openie_hf_batched.py` | Bộ rút facts nhanh hơn: 1 lượt AI cho mỗi bài, chạy theo lô, prompt y sinh, sửa JSON lỗi, tự thử lại khi rỗng |
| `src/routerag/information_extraction/openie_precomputed.py` | Chế độ `openie_mode="precomputed"`: đọc facts có sẵn, không nạp model rút facts |

Các thay đổi nhỏ trong code cũ: `config_utils.py` có thêm chế độ `precomputed`; `RouteRAG.py` không nạp model rút facts ở chế độ đó, và chỉ import `trl` khi train (không còn import ngay lúc khởi động).

## Các bước trên Kaggle

### Chuẩn bị (1 lần)

1. **Code phải có trên GitHub**, vì notebook `git clone` repo. Notebook mặc định clone nhánh `claude/clever-hamilton-upg3i8`.
2. **Đưa corpus lên Kaggle**: *Datasets → New Dataset*, upload file zip `RAG_2_CORPUS` (Kaggle tự giải nén).
3. Mở `notebooks/build_index_kaggle.ipynb` trên Kaggle (*File → Import Notebook*), bật **GPU T4 x2** và **Internet**, rồi *Add Input* dataset corpus.

### Chạy

Chạy lần lượt:

| Bước | Ô | Thời gian | Cần xem gì |
|---|---|---|---|
| 1. Chạy thử 50 bài | `extract --limit 50` + `inspect` | vài phút (gồm cả tải model) | Tốc độ `docs/min`, `empty_percent`, vài ví dụ facts |
| 2. Rút facts toàn bộ | `extract` | **chậm nhất**: tuỳ tốc độ ở bước 1 | Dòng cuối phải là `Done. All N documents extracted` |
| 3. Tạo index | `build` | vài phút | `Index ready` |
| 4. Kiểm tra | `evaluate` | vài phút | `recall@3` của 3 cách tìm |
| 5. Đóng gói | `package` | < 1 phút | File `index_pubmedqa.zip` trong Output |

**Ước lượng thời gian bước 2**: khoảng `1000 ÷ (tổng docs/min của các GPU)` phút. Mình chưa đo được trên GPU thật, nên hãy dựa vào bước 1.

**Bị ngắt giữa chừng?** Chạy lại đúng ô đó, nó làm tiếp phần còn lại. Nếu cả phiên Kaggle hết giờ thì `/kaggle/working` bị xoá. Lúc đó hãy tải các file `*_openie.jsonl*` về trước, đưa lên thành dataset, rồi điền `RESUME_FROM` ở ô cài đặt.

### Lấy file index ra

- **Tải về máy**: panel *Output* bên phải, chọn `index_pubmedqa.zip`. Sau đó upload zip này thành một dataset mới.
- **Hoặc không cần tải**: *Save Version → Save & Run All*. Khi chạy xong, vào tab *Output* của version đó và chọn *New Dataset*.

## Dùng index trong notebook training

Trong notebook training, *Add Input* dataset index, rồi thay đoạn tạo `RouteRAG(...)` và `rag.index(documents_train)` bằng:

```python
import sys
sys.path.insert(0, "/kaggle/working/RouteRAG_ReImplement/src")  # không cần nếu đã pip install repo

from routerag.prebuilt import open_prebuilt
rag = open_prebuilt(
    "/kaggle/input/<ten-dataset-index>",   # thư mục dataset; code tự tìm index bên trong
    model, tokenizer,
    embedding_device="cuda:1",            # model embedding ở GPU thứ 2, như notebook cũ
)
```

Các hàm `rag.answer(...)` và `rag.rollout_func(...)` dùng như cũ. Lần đầu mở, index được copy sang `/kaggle/working` (vì `/kaggle/input` chỉ đọc); những lần sau dùng lại bản copy.

### Nên sửa thêm trong notebook training

- **Chia tập**: train bằng `pubmedqa/qa_train_dev_500.jsonl`, chỉ đánh giá cuối bằng `pubmedqa/qa_test_500.jsonl`. Notebook cũ lấy 50 câu đầu để train và 50 câu kế để test, và ô đánh giá đang đọc `train[...]` thay vì `test[...]`.
- **Nhãn**: file QA của gói dùng trường `exact_answer` (yes/no/maybe). Hàm reward cần cột `final_decision`, nên đổi tên khi tạo dataset:

```python
import json
from datasets import Dataset
rows = [json.loads(l) for l in open(f"{CORPUS_ROOT}/pubmedqa/qa_train_dev_500.jsonl")]
train = Dataset.from_list([
    {"prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["question"]}],
     "question": r["question"], "final_decision": r["exact_answer"]}
    for r in rows
])
```

## Nếu kết quả chưa tốt

| Hiện tượng | Thử |
|---|---|
| `empty_percent` cao (> 10%) | Xem phần `RAW OUTPUT` trong `inspect`. Nếu output bị cắt thì tăng `--max-new-tokens 1024`. Nếu output vô nghĩa thì đổi model tốt hơn: `--model Qwen/Qwen2.5-7B-Instruct --load-in-4bit` (chậm hơn) |
| Nhiều `truncated` | `--max-new-tokens 1024` hoặc giảm `--max-triples 15` |
| Báo `CUDA out of memory` | Script tự giảm batch. Có thể đặt sẵn `--batch-size 8` |
| Quá chậm | Tăng `--batch-size 32` (T4 16GB thường chịu được với model 3B), giảm `--max-triples` |
| `graph` có recall thấp hơn `passage` | Facts chưa đủ tốt. Cải thiện bước rút facts trước khi train |

**Đổi model hoặc tham số rút facts thì phải dùng file `--out` mới.** Script từ chối trộn kết quả từ các cấu hình khác nhau.

## Lỗi thường gặp

| Lỗi | Nguyên nhân và cách xử lý |
|---|---|
| `Không thấy thư mục RAG_2_CORPUS` | Chưa *Add Input* dataset corpus |
| `N of M documents have no extraction` (ở bước build) | Bước 2 chưa chạy xong. Chạy lại bước 2 đến khi thấy `Done` |
| `... is not empty. Pass --overwrite` | Thư mục index đã có. Notebook đã kèm `--overwrite` |
| `StateConsistencyError: Index schema/config mismatch` | Index bị mở với cấu hình khác. Luôn mở bằng `open_prebuilt`, đừng tự tạo `RouteRAG(...)` với config tay |
| `No index_config.json found` | Đường dẫn dataset index sai, hoặc zip upload chưa được giải nén |
| Báo không tải được `BAAI/bge-small-en-v1.5` | Notebook training cần bật Internet để tải model embedding khi mở index |

## Kiểm tra đã làm (không có GPU)

Trong môi trường phát triển không có GPU và không tải được model thật, nên mình kiểm tra bằng một model AI tí hon ngẫu nhiên và một model embedding tí hon, chạy toàn bộ: rút facts, chạy tiếp sau khi ngắt, chia 2 tiến trình, tạo index, nén, giải nén sang đường dẫn khác, mở ở chế độ chỉ đọc, `search`, `answer`, `evaluate`. Phần đọc JSON có test riêng ở `tests/test_openie_hf_batched_parse.py`.

**Chưa kiểm tra được**: tốc độ và chất lượng facts với model thật trên GPU Kaggle. Bước 1 (chạy thử 50 bài) là để kiểm tra việc đó.
