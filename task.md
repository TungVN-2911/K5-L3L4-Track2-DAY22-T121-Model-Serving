# LAB 22 · Chia việc nhóm

**Tùng**: máy chính (Windows 11, RAM 16 GB, RTX 3050 Laptop 4 GB VRAM) · đo task 3 và 4
**Huy**: máy 2 · đo task 1 và 2, viết phần lớn REPORT

Khuyến nghị cuối bài ghép tốc độ quant (task 3) với knee (task 4), nên hai task này **phải chạy trên cùng một máy** (máy Tùng).
Task 1 và 2 cho cùng kết luận trên máy nào cũng được, nên Huy đo song song trên máy mình.

---

## 0 · Tối hôm trước (bắt buộc xong trước 11:00)

### Cả hai

- [ ] Chốt **model** cả nhóm dùng (chung một model cho cả hai máy):
  - Qwen3‑8B (`--tier 16gb`): model của đề. Base logits cho KLD do GV phát. Trên máy Tùng (4 GB VRAM), Q4_K_M (5 GB) chỉ đưa được một phần lên GPU, Q8_0 (8,7 GB) gần như chạy hết bằng CPU, **có thể không kịp 35′ của task 3**.
  - Qwen3‑1.7B (`--tier 8gb`): vừa hết trong 4 GB VRAM, nhanh. **GV không phát base logits cho 1.7B**: phải tự tải bản BF16 1.7B rồi dùng `--base-model`, hoặc hỏi TA.
  - Cách chốt: Tùng chạy thử `llama-bench` với 8B Q4_K_M. Nếu tg128 quá chậm thì chọn 1.7B và ghi lý do trong REPORT (không bị trừ điểm).
- [ ] Ghi **ngưỡng gate** vào `submission/gate.json` (3 ngưỡng + một câu `why`). Commit lên repo.
- [ ] Ghi **SLO** (mặc định TTFT p95 ≤ 2 s, ITL ≤ 100 ms) và **dự đoán** cho task 2 và task 4 vào `submission/REPORT.md`. Commit.
- [ ] Hỏi TA: nhóm có được đo các task trên hai máy khác nhau không.

### Tùng

- [ ] Sửa lỗi Windows trong `servekit/server.py`: `send_signal(SIGINT)` không chạy trên Windows, llama-server không tắt, lần mở server tiếp theo báo "Port 8792 đang có server khác chạy". Task 3 và task 4 mở server nhiều lần nên **không chạy được nếu chưa sửa**.
- [ ] Tải llama.cpp bản build sẵn cho Windows **có CUDA** (github.com/ggml-org/llama.cpp/releases), thêm thư mục vào PATH (biến `LLAMA_BIN_DIR` chưa tìm được file `.exe`).
- [ ] `python tools/get_models.py --tier <tier đã chốt>`
- [ ] Lấy file base logits `.kld` của GV (nếu dùng 8B).
- [ ] `python -m pytest -q tests` → 41 passed.
- [ ] Cắm sạc, tắt app nặng (trình duyệt nhiều tab, Docker, Ollama) trước khi đo.

### Huy

- [ ] Cài llama.cpp, tải **cùng model** đã chốt.
- [ ] `python -m pytest -q tests` và `python steps/1_kv.py` (không cần model, thấy bảng KV là xong).
- [ ] Nếu máy Huy là Windows: lấy bản sửa lỗi tắt server của Tùng trước (task 1 với hai cache type và task 2 với ba biến thể cũng mở server nhiều lần).

---

## 1 · Trong buổi (11:00–12:45)

| Giờ | Tùng · máy chính | Huy · máy 2 |
|---|---|---|
| 11:00 | **Task 3** · quant + gate (~35′) | **Task 1** · KV (~20′) |
| 11:20 | (task 3 vẫn chạy) | **Task 2** · thứ tự prompt (~25′) |
| 11:40 | **Task 4** · sweep `-np 1 2 4` (~25′) | |
| 11:45 | | Commit kết quả, viết mục 1 và 2 của REPORT |
| 12:05 | Commit kết quả. Còn giờ: `-np 8` | Pull số của Tùng, điền bảng mục 3 và 4 |
| 12:15 | **Cả hai**: viết Khuyến nghị và Giới hạn, chạy `python verify.py` | |
| 12:45 | **Nộp** | |

### Tùng

- [ ] **Task 3**:
  `python steps/3_quant.py --models models/<Q4_K_M>.gguf models/<Q8_0>.gguf --kld-base <file.kld>`
  (hoặc `--base-model <BF16>.gguf` nếu tự tính base logits).
  `gate.json` phải đã điền **trước** khi chạy: script ghi lại lúc file được sửa vào `quant.json`.
- [ ] **Task 4**: `python steps/4_sweep.py --model models/<Q4_K_M hoặc bản qua gate>.gguf`
  Không chạy gì khác trên máy trong lúc đo.
- [ ] Commit `results/quant.json`, `results/quant.svg`, `results/sweep.json`, `results/sweep.svg`.
- [ ] Gửi Huy: knee từng `-np`, ITL p50, bản nào qua/trượt gate, tg t/s ± stddev.

### Huy

- [ ] **Task 1**:
  `python steps/1_kv.py --model models/<model>.gguf --config data/configs/<Qwen3-…>.json --cache-types f16 q8_0`
  Kiểm tra lệch ≤ 2 %.
- [ ] **Task 2**: `python steps/2_prompt_order.py --model models/<Q4_K_M>.gguf`
  Script báo trước nếu không kịp 25′. Không kịp thì `--turns 10` và ghi rõ trong REPORT (nhưng `verify.py` cần ≥ 20 lượt mỗi biến thể).
  Tuỳ chọn: `--trim-demo`.
- [ ] Commit `results/kv.json`, `results/prompt_order.json`, `results/prompt_order.svg`.
- [ ] Viết REPORT mục 1 (KV) và 2 (thứ tự prompt): đọc `cache_n` / `prompt_n`, so với dự đoán đã ghi.
- [ ] Khi có số của Tùng: điền bảng mục 3 (quant) và 4 (knee).
- [ ] Còn giờ: chạy `llama-bench -m <Q4_K_M> -p 512 -n 128 -r 3` trên máy Huy, so với số của Tùng, đưa vào mục Giới hạn (rubric mục "Tái lập").

### Cả hai · 12:15–12:45

- [ ] Viết **Khuyến nghị**: engine + quant + `-np`, knee dưới SLO, bản đó qua gate hay không. Không khuyến nghị bản trượt gate mà không nói rõ.
- [ ] Viết **Giới hạn**: hai máy khác nhau (ghi máy nào đo task nào), model nhỏ hơn đề (nếu có), 20 request mỗi mức, 30 task tiếng Việt, máy nóng dần…
- [ ] Đầu REPORT ghi đủ: tên hai người, **cả hai máy** (chip, RAM, GPU), engine + phiên bản, model, ngày đo.
- [ ] `python verify.py` → 0 FAIL. Mọi số trong REPORT phải lấy từ `results/` (số lệch bị trừ nặng).
- [ ] Nộp lúc 12:45.

---

## 2 · Gộp kết quả qua git

Mỗi người ghi file khác nhau nên không xung đột:

| Người | File |
|---|---|
| Tùng | `submission/gate.json`, `results/quant.*`, `results/sweep.*` |
| Huy | `results/kv.json`, `results/prompt_order.*`, `submission/REPORT.md` |

`results/logs/` và file model không commit (đã có trong `.gitignore`).
Mỗi file `results/*.json` tự ghi lại máy đo (trường `machine`), nên TA đối chiếu được máy nào đo task nào.

---

## 3 · Việc còn lại cho Huy · sửa REPORT

Tùng đã kiểm tra REPORT: mọi số khớp `results/`, `python verify.py` → 26 PASS · 0 FAIL.
Tùng đã đo lại riêng `-np 4` (đường cũ chỉ có 2 mức rate, `verify.py` báo FAIL) và sửa hàng `-np 4` + đoạn giải thích trong mục 4.
Còn ba chỗ Huy sửa câu chữ (không cần đo lại):

- [ ] **Giới hạn · knee 3.662 của `-np 1`:** ở mức này server chỉ xong `2.62` req/s (72 % tốc độ đến). Script vẫn tính là "ổn định" vì có trừ hao thời gian xử lý nốt các request còn lại, nhưng 20 request quá ít để thấy hàng chờ dài ra. Thêm một câu: năng lực bền vững khoảng `2.6` req/s (goodput max), không phải `3.66`. Rubric chấm "knee có được đọc đúng".
- [ ] **Mục 3 · câu "BF16 chậm hơn do cận ngưỡng 4 GB VRAM":** chưa có số đo nào chứng minh, đổi thành giả thuyết (ví dụ "có thể do…, chưa kiểm chứng").
- [ ] **Giới hạn · thêm hai ý:**
  - Base logits KLD do nhóm **tự tính** từ `Qwen3-1.7B-BF16.gguf` (GV chỉ phát base logits cho 8B), 8 chunk × 512 token.
  - Trên máy Tùng (Windows), starter script được sửa cục bộ ở cách **tắt** llama-server (`terminate()` thay cho `SIGINT`, vì Windows không hỗ trợ). Cờ server và cách đo không đổi.

Sửa xong chạy lại `python verify.py` (cần 0 FAIL) rồi commit.
