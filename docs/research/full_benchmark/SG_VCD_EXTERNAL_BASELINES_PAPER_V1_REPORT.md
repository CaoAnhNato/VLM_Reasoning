# BÁO CÁO THỰC NGHIỆM CHUẨN HÓA CÁC PHƯƠNG PHÁP ĐỐI CHỨNG NGOÀI (`standardized_external_400img_1222qa_paper_v1`)

- **Ngày lập báo cáo:** `2026-12-05`
- **Nhánh Git lưu trữ:** `Trieu` (`https://github.com/CaoAnhNato/VLM_Reasoning.git`)
- **Thư mục kết quả nguồn:** `SG-VCD_T4_Results/external_baselines_t4/standardized_external_400img_1222qa_paper_v1/`
- **Phạm vi dữ liệu:** Toàn bộ **`400` ảnh / `1.222` câu hỏi QA** (`answer_bboxes_400_verified.json`, `SHA-256: 06215835169a43bd7b75f095f18b32dfa743d9186c6e90c54fc350040e8013b5`)
- **Loại trừ theo yêu cầu:** **Không chạy AGLA**

---

## 1. Giao Thức Thực Nghiệm & Thang Đo Chuẩn Hóa

Tất cả 5 phương pháp thực thi được chạy trong môi trường **Google Colab Tesla T4 (`FP16`)** với cùng điều kiện đầu vào và bộ chấm điểm chuẩn:

| Thành phần | Giá trị cố định |
|---|---|
| **Backbone 1B (4 phương pháp)** | `5CD-AI/Vintern-1B-v3_5` (revision `ec2e328c74b76d17e8ba6abbc1a4308d0a07962b`) |
| **Backbone 3B (đối chứng quy mô)** | `5CD-AI/Vintern-3B-beta` (Zero-Shot Greedy) |
| **Phần cứng / Stack** | Google Colab `Tesla T4`, `FP16`, `transformers==5.22.1` |
| **Tiền xử lý ảnh** | `input_size = 448`, `max_dynamic_patch = 6`, `thumbnail_when_multi_tile = true`, `256` tokens/tile |
| **Prompt & Sinh văn bản** | `prompt_template_id = ocr_short_vi_v2`, `decode = greedy`, `max_new_tokens = 48`, `seed = 42` |
| **Thang đo đánh giá (`_score_one`)** | **Thuần thang đo chuẩn gốc trên Original GT** (chuẩn hóa Unicode NFC, chữ thường, bỏ dấu câu): `Exact Match (EM)`, `SQuAD Token-F1`, `Substring Match (g in p)`, `ANLS (τ = 0.5)` — **không áp dụng luật nới lỏng** |

> **Lưu ý tách phiên chạy:** Do giới hạn thời lượng Colab T4, 5 phương pháp được chia chạy độc lập qua 3 notebook (`Part 1`: `AvisC + PAI`; `Part 2`: `ED/FastED + ZoomEye`; `Main`: `Vintern-3B-beta` + Feasibility Audit) và cùng ghi kết quả vào `standardized_external_400img_1222qa_paper_v1/`.

---

## 2. Bảng Tổng Hợp Kết Quả Thực Nghiệm (`1.222 / 1.222` QA — `0` Lỗi)

| Phương pháp | Backbone | Trạng thái (`stage_status.json`) | Số mẫu đạt | EM (%) | Token-F1 (%) | Substring (%) | ANLS (%) | Độ trễ TB (s/QA) | Độ trễ trung vị (s/QA) | Tổng thời gian suy luận | Mean Steps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AvisC** (`sangminwoo/AvisC`) | `Vintern-1B-v3_5` | `FULL_PASS` | `1.222 / 1.222` | **24,22%** | **56,02%** | 55,73% | **45,09%** | 1,41 s | 1,34 s | 1.718,76 s (~28,6 phút) | 12,01 |
| **PAI** (`LALBJ/PAI`) | `Vintern-1B-v3_5` | `FULL_PASS` | `1.222 / 1.222` | 23,40% | 54,28% | 59,41% | 41,24% | 1,30 s | 1,17 s | 1.583,20 s (~26,4 phút) | 12,94 |
| **ZoomEye** (`om-ai-lab/ZoomEye`) | `Vintern-1B-v3_5` | `FULL_PASS` | `1.222 / 1.222` | 21,11% | 50,49% | 50,57% | 37,75% | **0,96 s** | **0,93 s** | **1.178,24 s (~19,6 phút)** | 11,28 |
| **ED / FastED** (`yjch00/ED`) | `Vintern-1B-v3_5` | `FULL_PASS` | `1.222 / 1.222` | 13,67% | 42,19% | 39,61% | 27,72% | 2,01 s | 1,87 s | 2.455,17 s (~40,9 phút) | 12,23 |
| **Vintern-3B-beta** (Zero-Shot) | `Vintern-3B-beta` | `FULL_PASS` | `1.222 / 1.222` | 16,53% | 49,73% | **61,54%** | 30,80% | 1,81 s | 1,87 s | 2.215,01 s (~36,9 phút) | 13,46 |

---

## 3. Tham Số Theo Bài Báo Gốc & Phân Tích Kết Quả

1. **AvisC** (`ACL 2025`, `sangminwoo/AvisC`, commit `772eba499dcbda0eaaf844fda2fdf5057dcd0175`):
   - **Tham số:** `layer_gamma = 0.5`, `lambda_threshold = 1.0`, `masking_scheme = 'zeros'`, `alpha = 1.0`, `beta = 0.1`, `decode = 'greedy'`.
   - **Nhận xét:** Đạt kết quả cao nhất trong cả 5 phương pháp ở 3 chỉ số chính trên thang đo chuẩn gốc (**EM `24,22%`**, **Token-F1 `56,02%`**, **ANLS `45,09%`**). Việc lọc blind visual tokens và giải mã tương phản trên `Vintern-1B-v3_5` giúp mô hình trả lời gọn, ít nhiễu từ ngữ xung quanh.

2. **PAI** (`ECCV 2024`, `LALBJ/PAI`, commit `9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58`):
   - **Tham số đúng bài báo gốc:** `attention_alpha = 0.2`, `cfg_gamma = 1.1` (đã chỉnh về đúng mặc định của repo gốc thay vì `2.0`), `cfg_beta = 0.1`, `start_layer = 2`, `end_layer_exclusive = 32` (tự giới hạn trong `2..23` trên 24 tầng của Qwen2-0.5B).
   - **Nhận xét:** Đứng thứ hai về `EM` (`23,40%`), `Token-F1` (`54,28%`), `ANLS` (`41,24%`) và đạt `Substring Match` cao (`59,41%`), với độ trễ khá nhanh (`1,30 s/QA`).

3. **ZoomEye** (`EMNLP 2025`, `om-ai-lab/ZoomEye`):
   - **Tham số:** `max_depth = 2`, `max_visited_nodes = 4`, `conf_stop = 0.75`, `backtrack_conf = 0.45`, `margin = 0.15`, giải mã `[Global, BestZoom]`.
   - **Nhận xét:** Nhanh nhất trong 5 phương pháp (**`0,96 s/QA`**, hoàn tất `1.222` mẫu trong ~`19,6` phút), đạt `Token-F1 = 50,49%`, `ANLS = 37,75%`.

4. **ED / FastED** (`ICLR 2025`, `yjch00/ED`):
   - **Tham số đúng bài báo gốc:** `overlap = 0.1`, `top_k_regions = 3`, `apc_beta = 0.5`, `decode = 'greedy'`.
   - **Nhận xét:** Chậm nhất (`2,01 s/QA`, ~`40,9` phút) và đạt điểm thấp nhất (`Token-F1 = 42,19%`, `ANLS = 27,72%`). Nguyên nhân kỹ thuật là việc cắt 4 góc phần tư cố định rồi trộn logit của top-3 vùng (`global + 2 quadrants`) dễ kéo nhiễu chữ từ các biển hiệu không liên quan trên ảnh đường phố Việt Nam.

5. **Vintern-3B-beta Zero-Shot** (`5CD-AI/Vintern-3B-beta`):
   - **Nhận xét:** Đạt **`Substring Match` cao nhất (`61,54%`)** — cho thấy khả năng đọc nhận diện chữ tốt hơn mô hình 1B, nhưng `EM` (`16,53%`) và `ANLS` (`30,80%`) thấp hơn `AvisC`/`PAI` trên thang đo chuẩn gốc vì mô hình 3B có xu hướng sinh câu trả lời dài hơn (`13,46` steps TB), bị phạt độ dài theo công thức ANLS/EM chuẩn.

---

## 4. Kết Quả Kiểm Toán Khả Thi Các Phương Pháp Không Chạy (`Feasibility Audit`)

Trích từ `external_method_feasibility.json`:

| Phương pháp | Nguồn / Commit | Trạng thái | Lý do kỹ thuật |
|---|---|---|---|
| **HALC** | `BillChan226/HALC` (`c757ced4f1f26d992e6e7200a44d3b899bb000af`) | `BLOCKED_NO_VINTERN_ADAPTER` | Repo chính thức chỉ hỗ trợ `minigpt4-v2`, `instructblip`, `llava-1.5`, `mplug-owl2`; không có adapter cho Vintern/InternVL/Qwen2. |
| **SECOND** | `AIDASLab/SECOND` (`4ad65872d9c03ea7b60ea68c2b663d22a373ec33`) | `BLOCKED_NO_VINTERN_ADAPTER` | Kiến trúc repo bám chặt `lmms-eval-vicuna` / `LLaVA-NeXT`; không có adapter cho Vintern. |
| **VEGD** | `arXiv:2611.25524` | `PAPER_ONLY_NO_VERIFIED_RUNNER` | Chưa có mã nguồn chính thức được xác minh để chạy thực nghiệm. |
| **AGLA** | — | `EXCLUDED_BY_REQUEST` | Bỏ qua theo yêu cầu của chủ dự án. |

---

## 5. Ghi Chú Kiểm Toán Tính Toàn Vẹn Tệp Kết Quả

- Các tệp `PART1_AVISC_PAI_AUDIT.json`, `PART2_ED_ZOOMEYE_AUDIT.json` và từng `stage_status.json` / `summary_metrics.json` / `predictions.jsonl` của cả 5 thư mục con đều ghi nhận **`FULL_PASS` (`1.222 / 1.222` QIDs duy nhất, `0` failures)**.
- Riêng tệp `EXTERNAL_STANDARDIZED_AUDIT.json` được ghi trước thời điểm notebook `Part 2` chạy xong nên còn hiển thị trạng thái `INCOMPLETE` cho `ed_fasted` và `zoomeye`; số liệu chính thức trong báo cáo này được đối chiếu trực tiếp từ `stage_status.json`, `summary_metrics.json` và `predictions.jsonl` của từng phương pháp.
