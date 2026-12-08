# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Tùng, Huy · Máy: Huy (Task 1 & 2): AMD Ryzen 5 5600H, 16 GB RAM, RTX 3050 Laptop 4 GB VRAM (Windows 11); Tùng (Task 3 & 4): [điền chip, RAM, GPU nếu có] · Engine + phiên bản: llama.cpp b13070 (CUDA 12.4)
Model: Qwen3-1.7B (--tier 8gb, chọn thay cho Qwen3-8B để vừa 4 GB VRAM) · Ngày đo: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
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

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO đã ghi trước khi đo:** TTFT p95 ≤ 2 s · ITL ≤ 100 ms.

**Dự đoán trước khi đo:** Khi tăng số slot từ `-np 1` lên `-np 2` và `-np 4`, knee có thể tăng lên ở `-np 2` (hoặc `-np 4`) nhờ xử lý đồng thời các request đến gần nhau thay vì để request sau chờ trọn thời gian prefill+decode của request trước. Tuy nhiên, trên laptop bị giới hạn băng thông nhớ và sức tính, thêm nhiều slot sẽ làm mỗi bước decode chậm dần (ITL tăng), nên vượt quá mức tối ưu (`-np 4` trở lên) knee có thể đi ngang hoặc giảm.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

- Model dùng là `Qwen3-1.7B` (`--tier 8gb`), nhỏ hơn `Qwen3-8B` của đề để vừa 4 GB VRAM trên RTX 3050 Laptop.
- Đo trên hai máy khác nhau: máy Huy (AMD Ryzen 5 5600H, 16 GB RAM, RTX 3050 Laptop 4 GB VRAM, Windows 11, `llama.cpp b13070` CUDA 12.4) đo Task 1 & 2, với `llama-bench -p 512 -n 128 -r 3` đạt `pp512` **4510,60 ± 121,14** t/s và `tg128` **115,58 ± 1,59** t/s.
- [điền thêm giới hạn sau khi Tùng hoàn tất Task 3 & 4: đối chiếu máy Tùng, 20 request mỗi mức rate, tập văn bản KLD 8 chunk × 512 token, 30 task tiếng Việt, cửa 2 chưa đo…]
