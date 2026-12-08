# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [điền tên, 1–3 người] · Máy: [điền chip, RAM, GPU nếu có] · Engine + phiên bản: [điền, ví dụ llama.cpp b12977]
Model: [điền, ví dụ Qwen3-8B] · Ngày đo: [điền]

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

[điền: bytes/token của ba config, công thức đã dùng, và so sánh với số llama-server báo ở cùng -c. Lệch bao nhiêu, vì sao.]

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Khi đặt giờ lên đầu prompt (B), token đầu tiên thay đổi ở mỗi lượt nên prefix cache bị vô hiệu ngay từ đầu chuỗi, khiến B phải prefill lại gần như toàn bộ ~3.032 token (TTFT chậm hơn A nhiều lần). Chúng tôi dự đoán `--cache-reuse 256` có thể chỉ cứu được một phần hoặc không cứu được B nếu cơ chế tái sử dụng KV không khớp qua được token đổi ở đầu prompt.

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Kết quả có khác dự đoán không, vì sao?]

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

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
