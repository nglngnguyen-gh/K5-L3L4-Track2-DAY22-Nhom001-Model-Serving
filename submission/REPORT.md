# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nhóm 001 – Nguyễn Lương Nguyên (1 người) · Máy: Intel Core i5-10210U (4 nhân/8 luồng), 15,8 GB RAM, không có GPU rời, Windows 11 · Engine + phiên bản: llama.cpp b12977 (build CPU x64)
Model: Qwen3-0.6B (tier `smoke`, nhỏ hơn model 8B của đề vì máy chỉ có CPU) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng **llama.cpp b12977 (CPU), Qwen3-0.6B-Q8_0, `-np 4`**. Q8_0 qua gate (cửa 1 và cửa 3); Qwen3-0.6B-Q4_K_M nhanh hơn nhưng trượt cả hai cửa nên không được chọn. `-np 4` là mức duy nhất có knee dưới SLO đã nới: 0,03 request/s, với TTFT p95 5,61 s, ITL trung vị 121 ms và goodput 0,024 request/s.

Đây là cấu hình tốt nhất trong các cấu hình đã đo, **không phải cấu hình sẵn sàng chạy thật**: không mức tải nào đạt SLO mặc định của đề (TTFT p95 ≤ 2 s), knee chỉ khoảng 1 request mỗi 33 giây, và số đo dao động mạnh (xem mục 4 và Giới hạn).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0.gguf (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.03 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 10 s · ITL ≤ 300 ms | |

## 1 · KV calculator

Công thức: `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × byte mỗi phần tử` (f16 = 2 byte; q8_0 = 34/32 byte).

| Config | Layers | KV heads | Head dim | Bytes/token (f16) | MiB ở 4.096 token |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với llama-server (Qwen3-0.6B Q4_K_M, `-c 4096 -np 1`, đọc dòng `llama_kv_cache: size` với `-v`):

| Kiểu KV | Tính | Server | Lệch |
|---|---|---|---|
| f16 | 448,00 MiB | 448,00 MiB | 0,00 % |
| q8_0 | 238,00 MiB | 238,00 MiB | 0,00 % |

Không có độ lệch cần giải thích. Trong năm config này chỉ số layer làm KV thay đổi, nên 0.6B và 1.7B tốn KV bằng nhau. KV q8_0 bằng 53 % f16 chứ không phải 50 %, vì mỗi khối 32 phần tử có thêm 2 byte scale.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 08/12/2026 16:41, trước khi đo):** B chậm hơn A gần 100 lần về TTFT. `--cache-reuse 256` không cứu được B, vì vòng reuse không bỏ qua được token mới của prompt. (Chúng tôi chưa tự đọc README, nhưng trước khi dự đoán đã được trợ lý AI giải thích cơ chế prefix cache và cho biết kết luận của README về reuse, nên phần reuse không phải dự đoán độc lập.)

**Kết quả** (Qwen3-0.6B Q4_K_M, `-np 1`, 20 lượt mỗi biến thể, không tính một lượt khởi động):

| Biến thể | TTFT trung vị | Thấp nhất – cao nhất | `prompt_n` trung vị | `cache_n` trung vị |
|---|---|---|---|---|
| A · reuse 0 | 3,83 s | 2,96 – 4,52 s | 42,5 | 2.990 |
| B · reuse 0 | 35,86 s | 35,03 – 42,76 s | 3.018,5 | 14 |
| B · reuse 256 | 36,02 s | 35,55 – 47,31 s | 3.018,5 | 14 |

- **Khác dự đoán về độ lớn:** B chậm hơn A khoảng 9,4 lần, không phải gần 100 lần. B phải tính lại số token gấp khoảng 71 lần A, nhưng tốc độ xử lý prompt không cố định: B đạt khoảng 84 token/s, A chỉ khoảng 11,5 token/s (`prompt_n ÷ TTFT`). Có thể lô vài chục token tận dụng CPU kém hơn; chúng tôi chưa kiểm chứng nguyên nhân này.
- **Đúng dự đoán về reuse:** `--cache-reuse 256` không cứu được B. `cache_n` vẫn là 14 và TTFT trung vị chỉ chênh 0,5 %, trong mức dao động giữa các lượt.
- **Kết luận:** đặt khối cố định (system, luật, tool) ở đầu, giờ và câu hỏi ở cuối.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05 · trùng token đầu ≥ 90 % · điểm tiếng Việt giảm ≤ 5 điểm so với bản lớn nhất được đo (Q8_0). Lấy theo ví dụ trong README; với 30 task, 5 điểm nghĩa là chỉ chấp nhận sai thêm tối đa 1 câu. File được sửa lần cuối lúc 16:47, trước khi chạy task 3.

| Bản | GiB | Decode tg128 (t/s) | Prefill pp512 (t/s) | Mean KLD | Trùng token đầu | Tỉ lệ PPL | Tiếng Việt | Gate |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 0,37 | 34,8 ± 2,2 | 144,6 ± 4,8 | 0,0592 | 85,4 % | 1,046 | 17/30 (56,7 %) | **TRƯỢT** |
| Q8_0 | 0,60 | 26,0 ± 0,7 | 68,4 ± 4,4 | 0,0013 | 97,6 % | 1,001 | 22/30 (73,3 %) | **QUA** |

Tốc độ đo bằng `llama-bench`, 5 lần lặp, mean ± độ lệch chuẩn. KLD so với base logits tự tính từ bản BF16, `-c 512`, 8 chunk cho cả hai bản.

- **Q4_K_M trượt cả hai cửa đã đo.** Cửa 1: KLD 0,0592 > 0,05 và trùng token đầu 85,4 % < 90 %. Cửa 3: giảm 16,7 điểm (5 câu) so với Q8_0, vượt mức 5 điểm. Q4_K_M sai cả 3 câu luật COD và 2 trong 3 câu biển số; Q8_0 đúng hết hai nhóm này.
- **Trên máy này Q4_K_M nhanh hơn ở cả hai pha:** decode nhanh hơn khoảng 1,3 lần, prefill khoảng 2,1 lần. Điều này khác nhận định của README rằng quant không tăng tốc prefill. Chúng tôi chưa kiểm chứng nguyên nhân.
- **Q8_0 qua gate không có nghĩa là đủ tốt để dùng thật:** vẫn sai 8/30 câu, gồm cả 3 câu về quá tải. Cửa 3 chỉ so với bản lớn nhất trong hai bản được đo, tức là chính Q8_0, nên Q8_0 luôn qua cửa này.
- Cửa 2 (context dài) không đo.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO (ghi lúc 08/12/2026 17:18, trước khi đo task 4):** TTFT p95 ≤ 10 s, ITL ≤ 300 ms. Đây là mức đã nới so với mặc định của đề (2 s và 100 ms), chọn sau khi thấy số của task 2: bố cục A có cache, không xếp hàng, vẫn có TTFT trung vị 3,83 s.

Tải open-loop Poisson, cùng seed 22 cho mọi mức, 20 request mỗi mức, 32 token đầu ra (`ignore_eos`), prefix chung, `-c = 4096 × np`, có warm-up mọi slot. Model Qwen3-0.6B-Q8_0.

| `-np` | Rate (req/s) | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | Goodput (req/s) | TTFT p95 ≤ 10 s |
|---|---|---|---|---|---|---|---|
| 1 | 0,03 | 5,84 s | 16,91 s | 141 ms | 236 ms | 0,027 | không |
| 1 | 0,045 | 3,77 s | 17,44 s | 146 ms | 194 ms | 0,033 | không |
| 1 | 0,0625 | 9,61 s | 22,98 s | 193 ms | 231 ms | 0,030 | không |
| 1 | 0,09 | 16,61 s | 39,99 s | 139 ms | 234 ms | 0,026 | không |
| 2 | 0,03 | 4,84 s | 13,51 s | 181 ms | 522 ms | 0,016 | không |
| 2 | 0,045 | 5,90 s | 22,15 s | 322 ms | 537 ms | 0,013 | không |
| 2 | 0,0625 | 3,57 s | 12,11 s | 178 ms | 483 ms | 0,043 | không |
| 2 | 0,09 | 3,75 s | 12,29 s | 193 ms | 306 ms | 0,066 | không |
| 4 | 0,03 | 3,63 s | 5,61 s | 121 ms | 459 ms | 0,024 | **có** |
| 4 | 0,045 | 5,62 s | 16,58 s | 445 ms | 651 ms | 0,016 | không |
| 4 | 0,0625 | 0,73 s | 3,89 s | 171 ms | 289 ms | 0,059 | có |
| 4 | 0,09 | 0,78 s | 6,34 s | 226 ms | 504 ms | 0,061 | có |

- **Knee:** `-np 1` và `-np 2` không có knee, vì mức thấp nhất đã vượt SLO. `-np 4` có knee 0,03 request/s.
- **Vì sao không lấy 0,09 cho `-np 4`:** hai mức 0,0625 và 0,09 đạt TTFT, nhưng mức 0,045 ở giữa lại trượt (16,58 s). Knee được đọc từ dưới lên và dừng ở lần trượt đầu tiên, nên chúng tôi giữ 0,03. Tải cao hơn mà nhanh hơn là dấu hiệu máy dao động, không phải tính chất của tải; knee thật có thể cao hơn, nhưng một lượt đo này không đủ để khẳng định.
- **Giá của việc thêm slot:** ở cả bốn mức tải, ITL p95 của `-np 1` là 194–236 ms, còn `-np 2` là 306–537 ms và `-np 4` là 289–651 ms. Thêm slot giảm thời gian chờ chữ đầu nhưng làm nhịp sinh chữ kém đều hơn khi nhiều request chạy cùng lúc.
- **ITL so với SLO:** tại knee của `-np 4`, ITL trung vị 121 ms đạt mức 300 ms nhưng ITL p95 là 459 ms thì không. Tính cả TTFT lẫn ITL theo từng request, 80 % request tại knee đạt SLO. Script chỉ dùng TTFT p95 để xác định knee.
- **Lượt đo đầu bị bỏ:** lượt đầu dùng rate tự chọn (từ 0,062 request/s) và dừng sớm, mỗi `-np` chỉ đo được một mức: TTFT p95 là 35,69 s (`-np 1`), 26,11 s (`-np 2`) và 13,14 s (`-np 4`). Chúng tôi đo lại với rate thấp hơn, tắt dừng sớm (`--stop-factor 100`), thoát Zalo, và giữ nguyên SLO.

Lệnh: `steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --slo-ttft 10 --slo-itl 0.3 --timeout 120 --rates 0.03 0.045 0.0625 0.09 --stop-factor 100`

![Knee](../results/sweep.svg)

## Giới hạn

- **Tốc độ máy dao động mạnh.** Trong lượt đầu của task 4, cùng loại request với `-np 1` mất từ 6,7 s đến 15,4 s. Ở lượt chính, đường `-np 4` không tăng đều theo tải. Nguyên nhân có thể là CPU giảm xung vì nóng hoặc app chạy nền; chúng tôi chưa xác định được.
- **App chạy nền.** Edge và Zalo đang mở ngay trước khi đo task 2. Trước lượt đo lại task 4, có lúc Zalo dùng gần 3 nhân CPU trong vài giây. TTFT của task 2 và token/s của task 3 vì vậy có thể bị lệch. `cache_n`, KLD và KV không phụ thuộc tốc độ máy.
- **Task 4 chỉ có một lượt chính, 20 request mỗi mức.** p95 của 20 giá trị là giá trị lớn thứ hai, nên rất nhạy với một hai request chậm. Các mức `-np` được đo lần lượt, không xen kẽ, nên khác biệt giữa chúng có thể lẫn với thay đổi của máy theo thời gian.
- **SLO đã nới** (10 s và 300 ms thay vì 2 s và 100 ms), chọn sau khi thấy số của task 2. Không so trực tiếp knee này với nhóm dùng SLO mặc định.
- **Model nhỏ hơn đề** (0.6B thay vì 8B). Kết luận về chất lượng của Q4_K_M không suy ra được cho 8B.
- **Tập kiểm tra nhỏ.** KLD chỉ dùng 8 chunk × 512 token; phần tiếng Việt chỉ có 30 câu, mỗi câu đáng 3,3 điểm. Không đo cửa 2 (context dài).
- **Ngưỡng gate lấy theo ví dụ trong README**, không suy ra từ yêu cầu nghiệp vụ.
- **Đã sửa starter:** `servekit/server.py` dùng `terminate()` thay cho `SIGINT` khi tắt server trên Windows. Thay đổi này không ảnh hưởng phép đo.
