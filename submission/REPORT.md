# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Ngọc Tùng (2A202604106), Nguyễn Bá Quang Huy (2A202603526) · Máy: Huy (Task 1 & 2): AMD Ryzen 5 5600H, 16 GB RAM, RTX 3050 Laptop 4 GB VRAM (Windows 11); Tùng (Task 3 & 4): Intel Core thế hệ 11 (`Intel64 Family 6 Model 141 Stepping 1`), 16 GB RAM, RTX 3050 Laptop 4 GB VRAM (Windows 11) · Engine + phiên bản: llama.cpp b13070 (Huy, CUDA 12.4) / b12977 (Tùng, llama-server & llama-bench)
Model: Qwen3-1.7B (--tier 8gb, chọn thay cho Qwen3-8B để vừa 4 GB VRAM) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama.cpp` (`llama-server`) với **`Qwen3-1.7B-Q4_K_M`**, `-np 1`, bố cục prompt A (system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Bản `Q4_K_M` **qua toàn bộ gate** (mean KLD `0.0201` ≤ `0.05`, trùng token đầu `90.34 %` ≥ `90 %`, điểm tiếng Việt `21/30` = `70.0 %`, không tụt điểm nào so với `BF16`) và đạt tốc độ decode `123.58` t/s (nhanh hơn `Q8_0` 41 % và nhanh hơn `BF16` 2,49 lần). Dưới SLO `TTFT p95 ≤ 2 s · ITL ≤ 100 ms`, `-np 1` đạt knee **3.662** req/s (p95 TTFT `1.732` s, ITL p50 `10.3` ms) với goodput cao nhất **2.620** req/s; `-np 2` cho cùng knee `3.662` req/s nhưng goodput tối đa thấp hơn (`2.457` req/s) và ITL tăng lên `18.0` ms, còn `-np 4` vỡ SLO ngay từ mức tải thấp nhất.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.662 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA): `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element` (với `f16` là `2` byte/phần tử, `q8_0` là `34/32` byte/phần tử). Kết quả tính cho 5 config trong `data/configs/` (ở `-c 4096`, `f16`):
- `Qwen3-0.6B` và `Qwen3-1.7B` (`28 × 8 × 128`): **114.688** B/token (**448,0** MiB)
- `Qwen3-4B` và `Qwen3-8B` (`36 × 8 × 128`): **147.456** B/token (**576,0** MiB)
- `Qwen3-14B` (`40 × 8 × 128`): **163.840** B/token (**640,0** MiB)

Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-np 1`): với `f16` tính **448,00** MiB, server báo **448,0** MiB (lệch **0,00 %**); với `q8_0` (`-fa on`) tính **238,00** MiB, server báo **238,0** MiB (lệch **0,00 %**). Lệch 0 % vì Qwen3 dùng full attention (GQA) chuẩn, không có sliding window hay hybrid/MLA nên công thức khớp hoàn toàn với bộ nhớ server cấp phát.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Khi đặt giờ lên đầu prompt (B), token đầu tiên thay đổi ở mỗi lượt nên prefix cache bị vô hiệu ngay từ đầu chuỗi, khiến B phải prefill lại gần như toàn bộ ~3.032 token (TTFT chậm hơn A nhiều lần). Chúng tôi dự đoán `--cache-reuse 256` có thể chỉ cứu được một phần hoặc không cứu được B nếu cơ chế tái sử dụng KV không khớp qua được token đổi ở đầu prompt.

**Kết quả đo (20 lượt, `-np 1`, `Qwen3-1.7B-Q4_K_M`):**
- `A·reuse 0`: TTFT trung vị **26** ms (`prompt_n` trung vị **42,5**, `cache_n` trung vị **2990**).
- `B·reuse 0`: TTFT trung vị **1361** ms (`prompt_n` trung vị **3018,5**, `cache_n` trung vị **14**).
- `B·reuse 256`: TTFT trung vị **1130** ms (`prompt_n` trung vị **3018,5**, `cache_n` trung vị **14**).
- Thí nghiệm tuỳ chọn `--trim-demo` (bỏ ghi chú ở đầu thay vì đổi token): ở `reuse 0`, lượt mới mất **859** ms (`prompt_n` **3000**, `cache_n` **3**); ở `reuse 256`, lượt mới giảm còn **147** ms (`prompt_n` **1**, `cache_n` **3002**).

Kết quả khớp dự đoán: đặt giờ lên đầu (B) làm mất prefix cache ngay từ đầu chuỗi (`cache_n` tụt từ 2.990 xuống 14, TTFT trung vị chậm hơn A ~52 lần), và `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là 14, `prompt_n` vẫn 3.018,5) vì `llama-server` chỉ dịch cache để bỏ qua token thừa nằm trong cache (như `--trim-demo`), không bỏ qua token bị đổi ở đầu prompt mới.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản tham chiếu — giữ phân phối sát bản 16-bit để bảo toàn cú pháp JSON gọi tool và hạn chế suy giảm trên tác vụ tiếng Việt.

Đo trên máy Tùng (`llama-bench` lặp 5 lần, KLD trên 8 chunk × 512 token so với `Qwen3-1.7B-BF16.kld`, và 30 task LogiX tiếng Việt):

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | 123.58 ± 0.15 | 5094.95 ± 83.37 | 0.0201 | 90.34 | 21 (70.0 %) | qua |
| `Qwen3-1.7B-Q8_0` | 1.71 | 87.65 ± 0.24 | 5186.47 ± 507.06 | 0.0013 | 97.50 | 22 (73.33 %) | qua |
| `Qwen3-1.7B-BF16` | 3.21 | 49.60 ± 0.02 | 3839.41 ± 17.13 | 0.0000 | 100.00 | 21 (70.0 %) | qua |

Quant tăng tốc mạnh ở pha **decode** (`49.60 → 87.65 → 123.58` t/s) vì mỗi bước decode bị giới hạn bởi băng thông đọc toàn bộ trọng số từ VRAM/RAM nên trọng số nhẹ hơn giúp đọc nhanh hơn. Ở pha **prefill**, `Q4_K_M` và `Q8_0` gần như không chênh (`5094.95` vs `5186.47` t/s, nằm trong độ lệch chuẩn) vì prefill bị giới hạn bởi phép tính ma trận; riêng `BF16` (`3.21` GiB) chậm hơn (`3839.41` t/s) — có thể do dung lượng trọng số cộng buffer tính toán tiệm cận ngưỡng 4 GB VRAM nên tăng chi phí bộ nhớ/offload (giả thuyết, chưa kiểm chứng riêng). `Q8_0` nhỉnh hơn `BF16` 1 câu tiếng Việt (`22/30` vs `21/30`): trên tập 30 câu, chênh ±1 câu nằm trong mức nhiễu mẫu. Cả ba bản đều qua gate; chọn `Q4_K_M` vì qua cửa 1 & 3 đồng thời nhanh hơn `Q8_0` 41 % ở decode.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO đã ghi trước khi đo:** TTFT p95 ≤ 2 s · ITL ≤ 100 ms.

**Dự đoán trước khi đo:** Khi tăng số slot từ `-np 1` lên `-np 2` và `-np 4`, knee có thể tăng lên ở `-np 2` (hoặc `-np 4`) nhờ xử lý đồng thời các request đến gần nhau thay vì để request sau chờ trọn thời gian prefill+decode của request trước. Tuy nhiên, trên laptop bị giới hạn băng thông nhớ và sức tính, thêm nhiều slot sẽ làm mỗi bước decode chậm dần (ITL tăng), nên vượt quá mức tối ưu (`-np 4` trở lên) knee có thể đi ngang hoặc giảm.

Đo open-loop Poisson (`20` request mỗi mức rate, cùng seed `22`, `n_predict = 32`, `ignore_eos = True`, `prefix = shared`), offered rates `[1.465, 2.197, 2.929, 3.662, 4.394, 5.858, …]` req/s trên `Qwen3-1.7B-Q4_K_M`:

| `-np` | `-c` | 1.465/s (p95) | 2.197/s (p95) | 2.929/s (p95) | 3.662/s (p95) | 4.394/s (p95) | Knee (req/s) | Goodput max | ITL p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 0.625 s | 0.748 s | 1.068 s | **1.732 s** | 2.274 s (hàng chờ dài ra) | **3.662** | **2.620** | 10.2–10.3 |
| 2 | 8192 | 0.500 s | 0.819 s | 0.977 s | **1.829 s** | 2.584 s (hàng chờ dài ra) | **3.662** | 2.457 | 12.3–18.0 |
| 4 | 16384 | 3.665 s | 9.361 s (hàng chờ dài ra) | 13.391 s (hàng chờ dài ra) | 13.214 s (hàng chờ dài ra) | – | **None** | 0.411 | 87.1–108.2 |

Kết quả **trái một phần so với dự đoán**: `-np 2` không vượt được `-np 1` về knee (cùng đạt `3.662` req/s), mà chỉ đổi lấy goodput tối đa thấp hơn (`2.457` vs `2.620` req/s) và ITL p50 tăng từ `10.3` ms lên `18.0` ms tại knee. Còn `-np 4` vỡ SLO ngay ở mức tải thấp nhất `1.465` req/s (`p95 TTFT = 3.665` s, ITL p50 nhảy vọt lên `87.1–108.2` ms, vượt cả SLO ITL 100 ms từ mức `2.197` req/s); server chỉ xong `0.86–1.03` req/s ở mọi mức. Lần chạy đầu, `steps/4_sweep.py` tự dừng sớm sau 2 mức rate vì p95 TTFT vượt ngưỡng dừng `2.5 × SLO = 5.0` s, nên chúng tôi đo lại riêng `-np 4` ở 4 mức rate đầu (cùng model, cùng cờ server, cùng warm-up, cùng seed `22`, `20` request mỗi mức, không dừng sớm) và thay đường `-np 4` trong `results/sweep.json` (trường `note` ghi lại việc này); lần đo đầu cho kết quả tương tự (`p95 = 3.430` s ở `1.465` req/s). Giả thuyết về nguyên nhân (chưa kiểm chứng): log `-v` cho thấy ở `-c 16384` cả 29 layer vẫn nằm trên GPU, KV cache `f16` là `1792` MiB, cộng model (`1.03` GiB) và buffer tính toán là khoảng `2.85` GiB, sát mức ~3,3 GB VRAM còn trống của RTX 3050 4 GB; log server ở `-np 4` có `20` lần graph realloc mỗi request (ở `-np 1` là `0`), và mỗi slot chỉ decode được `6–14` t/s. Vì vậy `-np 1` là điểm tối ưu dưới SLO.

![Knee](../results/sweep.svg)

## Giới hạn

- Model dùng là `Qwen3-1.7B` (`--tier 8gb`), nhỏ hơn `Qwen3-8B` của đề để vừa 4 GB VRAM trên RTX 3050 Laptop; với `8B` thời gian phục vụ sẽ lâu hơn nhiều và knee thấp hơn tương ứng.
- Đo trên hai máy khác nhau (cùng dùng RTX 3050 Laptop 4 GB VRAM nhưng khác CPU và bản `llama.cpp`): máy Huy (`AMD Ryzen 5 5600H`, `llama.cpp b13070`) đo Task 1 & 2, còn máy Tùng (`Intel64 Family 6 Model 141 Stepping 1`, `llama.cpp b12977`) đo Task 3 & 4. Đối chiếu `llama-bench` với `Qwen3-1.7B-Q4_K_M`: máy Huy (`-r 3`) đạt `pp512` **4510.60 ± 121.14** t/s, `tg128` **115.58 ± 1.59** t/s; máy Tùng (`-r 5`) đạt `pp512` **5094.95 ± 83.37** t/s, `tg128` **123.58 ± 0.15** t/s (máy Tùng nhanh hơn ~6,9 % ở decode và ~13 % ở prefill, nên nếu chạy sweep trên máy Huy knee có thể thấp hơn nhẹ).
- Cỡ mẫu và điều kiện đo: chỉ `20` request mỗi mức rate trong Task 4 (p95 là giá trị lớn thứ 19/20 nên dễ nhiễu), `prefix = shared` đã warm-up sẵn (nếu prefix thay đổi mỗi request như `--prefix unique`, knee sẽ giảm mạnh). Đặc biệt tại mức knee `3.662` req/s của `-np 1`, server chỉ xử lý xong `2.62` req/s (~72 % tốc độ đến); script vẫn đánh dấu là "ổn định" do có khoảng trừ hao thời gian xử lý nốt các request còn lại, nhưng 20 request là quá ít để hàng chờ kịp phình lớn — vì vậy năng lực phục vụ bền vững thực tế chỉ khoảng `2.6` req/s (bằng goodput max), không phải `3.66` req/s.
- Dữ liệu KLD và đánh giá: vì GV chỉ phát base logits cho `8B`, nhóm **tự tính** base logits KLD từ `Qwen3-1.7B-BF16.gguf` trên `8` chunk × `512` token; tập đánh giá tiếng Việt chỉ gồm `30` câu, và Cửa 2 (long-context needle) chưa đo.
- Công cụ đo trên Windows: trên máy Tùng (và Huy), starter script (`servekit/server.py`) được sửa cục bộ ở cách **tắt** `llama-server` (`proc.terminate()` thay cho `SIGINT` vì Windows không hỗ trợ `SIGINT`), còn toàn bộ cờ khởi chạy server và cách đo giữ nguyên không đổi.
