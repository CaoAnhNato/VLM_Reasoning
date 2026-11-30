# Báo Cáo Kỹ Thuật Thực Nghiệm: Thiết Kế Baseline, Tinh Chỉnh Kiến Trúc & Phân Tích Kết Quả Round 0 → Round 2 Trên ViTextVQA

> **Trạng thái lộ trình hiện tại:** **`IN PROGRESS` (Đang tiếp tục thực nghiệm — chưa chốt chạy Full Benchmark)**  
> **Tổng số vòng dự kiến:** **8 vòng (`Round 0` gốc + tối đa `7` vòng cải tiến `Round 1 → Round 7`)**, sau đó khóa cấu hình chạy chính thức **Full `400 ảnh / 1.222 QA` + `Held-Out 373 ảnh / 1.128 QA`**.  
> **Vòng hiện tại:** **Đang ở `Round 2` (Pilot 27 ảnh / 94 QA — đã xong Colab 2 & Colab 3: 7/11 cấu hình; chờ đồng bộ 4 cấu hình Colab 1) → chuẩn bị chuyển tiếp sang `Round 3`.**

| Vòng | Phạm vi dữ liệu | Mục tiêu chính | Trạng thái |
| :---: | :---: | :--- | :---: |
| **Round 0** | Full `400 ảnh / 1.222 QA` | Chạy thuần 5 baseline gốc, kiểm toán & phát hiện 3 lỗi code | **HOÀN TẤT** |
| **Round 1** | Pilot `27 ảnh / 94 QA` | Sửa 3 lỗi code, tách `Original` vs `R1`, đối chứng `P0/P1`, sàng lọc 15 cấu hình | **HOÀN TẤT** |
| **Round 2** | Pilot `27 ảnh / 94 QA` | Khôi phục prompt `P2` chuẩn SFT, bỏ `Prior-CD` trên 3B, thử `Tight-RoI` & `ED-Entropy-Tight` | **ĐANG Ở ĐÂY** *(7/11 cấu hình đã có; chờ 4 cấu hình Colab 1)* |
| **Round 3 → Round 7** | Pilot `27 ảnh / 94 QA` | Tiếp tục tinh chỉnh sâu (sửa lỗi `DynamicCache` Hybrid, nâng `Substring` trên 1B, ghép `KL-RoI + AvisC/PAI-tau090`) đến khi đạt ngưỡng mục tiêu | **TIẾP TỤC** |
| **Final Full Run** | Full `400 ảnh / 1.222 QA` + `Held-Out 373 ảnh` | Khóa cứng các cấu hình vô địch từ Pilot, chạy chính thức toàn tập & xuất báo cáo cuối | **CHƯA CHẠY** |

---

- **Bộ dữ liệu chuẩn hóa:** `answer_bboxes_400_verified.json` (`SHA256: 06215835169a43bd7b75f095f18b32dfa743d9186c6e90c54fc350040e8013b5`), gồm **400 ảnh / 1.222 QA**, 100% QA có tọa độ GT pixel (`answer_region_bbox`, `sub_bboxes`). Diện tích tương đối của GT bbox có trung vị **`1.83%`** diện tích ảnh (**52.5%** QA có GT bbox `< 2%` diện tích ảnh: `231` mẫu `< 0.5%`, `410` mẫu `0.5%–2%`).
- **Tập Pilot cụm ảnh & Held-Out độc lập:**
  - **Pilot (`27 ảnh / 94 QA`):** Đơn vị lấy mẫu là **cụm ảnh (image cluster)** nhằm giữ nguyên cơ chế cache ViT theo ảnh; 27 ảnh cố định (`[22, 126, 130, 589, 643, 705, 885, 1167, 1347, 1629, 1705, 1710, 1777, 1987, 2689, 2733, 2739, 2807, 3005, 3257, 3283, 3287, 3466, 3536, 3550, 3680, 3887]`) phủ đủ 9 nhóm lỗi Round 0, 4 tầng kích thước GT bbox và 7/12 QA multi-bbox. Điểm Pilot tổng hợp được báo cáo song song **Unweighted (UW)** và **Horvitz-Thompson Cluster-Weighted (CW)** với trọng số cụm $w_i = M_h / m_h$.
  - **Strict Image-Level Held-Out (`373 ảnh / 1.128 QA`):** Tách hoàn toàn 27 ảnh Pilot ở cấp độ ảnh để kiểm chứng tính khái quát độc lập ở Full Run.
- **Môi trường phần cứng & phần mềm khóa cứng:** Google Colab **NVIDIA Tesla T4** (15 GB VRAM, Compute Capability `7.5`, chỉ hỗ trợ FP16 Tensor Core, không có BF16 Tensor Core), `dtype=torch.float16`, `transformers==5.22.1`, `SEED=42`, `MAX_NEW_TOKENS=48`, giải mã `greedy`.
- **Thư mục lưu trữ bất biến theo từng vòng:**
  - Round 0 (Full): `SG-VCD_T4_Results/external_baselines_t4/standardized_external_400img_1222qa_v1/`
  - Round 1 (Pilot): `SG-VCD_T4_Results/external_baselines_t4/round1_pilot_27img_94qa_v1/`
  - Round 2 (Pilot): `SG-VCD_T4_Results/external_baselines_t4/round2_pilot_27img_94qa_v1/`

---

## 0. Chiến Lược Thực Nghiệm Hai Pha (Pilot-First Iterative Tuning → Final Full Benchmark)

Để kiểm soát chặt chi phí GPU Colab T4 và tránh lãng phí tài nguyên chạy toàn tập trên các giả thuyết chưa chứng minh hiệu quả, quy trình đánh giá tuân thủ nghiêm ngặt **chiến lược hai pha**:

1. **Pha 1 — Thiết lập mốc chuẩn gốc (`Round 0 — Full 400 ảnh / 1.222 QA`):** Chạy trọn bộ 400 ảnh / 1.222 QA cho các baseline gốc không can thiệp, khóa bất biến toàn bộ kết quả làm hệ quy chiếu ban đầu.
2. **Pha 2 — Tinh chỉnh lặp trên mẫu nhỏ (`Round 1, Round 2, ..., tối đa ~Round 7 — Pilot 27 ảnh / 94 QA`):**
   - Toàn bộ các vòng cải tiến kiến trúc, prompt và ghép lai (Hybrid) **chỉ chạy trên tập Pilot 27 ảnh / 94 QA** (`RUN_MODE = 'PILOT'`, ~10–15 phút/Colab) nhằm kiểm định giả thuyết, đo độ chính xác vùng chú ý (`Recall_GT`, `Crop Mean IoU`), đo VRAM thực tế (`peak_allocated/reserved_mib`) và **loại bỏ sớm các biến thể thất bại**.
   - **Điểm Pilot chỉ dùng để sàng lọc và tinh chỉnh, không thay thế kết luận toàn tập.**
3. **Pha 3 — Chạy chính thức (`Final Full Benchmark — 400 ảnh / 1.222 QA + Held-Out 373 ảnh / 1.128 QA`):**
   - Chỉ sau khi các cấu hình cải tiến **đạt ngưỡng mục tiêu ổn định trên Pilot**, mới khóa cứng cấu hình để chuyển sang `RUN_MODE = 'FULL'` chạy một lần duy nhất trên toàn bộ **400 ảnh / 1.222 QA**.
   - Trong suốt các vòng thử nghiệm Pilot, **373 ảnh còn lại (`1.128 QA`) tuyệt đối không được mở ra xem lỗi hay tinh chỉnh tham số**, bảo đảm bảng `Strict Image-Level Held-Out (373 ảnh / 1.128 QA)` ở bước chạy chính thức phản ánh đúng năng lực khái quát độc lập.

---

## 1. Đặc Tả Chi Tiết Các Baseline, Trục Thử Nghiệm & Quy Ước Đánh Giá

Hệ thống thực nghiệm phân tách rạch ròi **3 thành phần** để tránh nhiễu biến số (confounding): **(1) Baseline Anchor & Prompt Control**, **(2) Trục 1 — 4 họ phương pháp suy luận trên cùng backbone `Vintern-1B-v3_5`**, và **(3) Trục 2 — Mở rộng Backbone trên `Vintern-3B-beta`**.

### 1.1. Backbone Chuẩn (`Vintern-1B-v3_5`), Tiền Xử Lý Ảnh & 3 Prompt Control
- **Mô hình:** `5CD-AI/Vintern-1B-v3_5` (`revision: ec2e328c74b76d17e8ba6abbc1a4308d0a07962b`), kiến trúc InternVL2.5 gồm **InternViT-300M** (`patch_size=14`, `pixel_shuffle(0.5)`, `ps_version='v2'`) kết nối với **Qwen2-0.5B** (**24 tầng decoder self-attention thống nhất `qwen_layers[0..23]`**, không có cross-attention layer tách biệt).
- **Tiền xử lý động (`dynamic_preprocess_vintern`):** `image_size=448`, `max_num=6`, `use_thumbnail=True` → sinh $T \in [1, 7]$ tiles; mỗi tile `448×448` cho $32 \times 32$ patch, sau `pixel_shuffle(0.5)` còn $16 \times 16 = 256$ visual tokens (`<IMG_CONTEXT>`), tổng cộng `256–1.792` visual tokens/ảnh.
- **Ba mẫu prompt đối chứng được khóa verbatim trên cả 3 Colab:**
  - **`P0` (`ocr_short_vi_v2`, dùng ở Round 0 & Anchor R1):** `Trả lời thật ngắn gọn câu hỏi sau dựa vào chữ xuất hiện trong ảnh: {question}`
  - **`P1` (`ocr_short_vi_r1`, dùng ở Round 1):** `{question}\nChỉ trích xuất đúng chữ/số trả lời từ ảnh, không giải thích, không lặp lại câu hỏi. Trả lời ngắn gọn:`
  - **`P2` (`ocr_short_vi_r2`, dùng ở Round 2 — khôi phục thứ tự tiền tố SFT):** `Dựa vào chữ xuất hiện trong ảnh, chỉ viết đúng đáp án ngắn gọn nhất (không viết cả câu) cho câu hỏi sau: {question}`

### 1.2. Trục 1 — Đặc Tả Chi Tiết 4 Họ Phương Pháp Suy Luận (`Vintern-1B-v3_5`)

#### (1) `PAI` — Paying More Attention to Image (ECCV 2024)
- **Bản gốc (`pai_original_r1` & `pai_original_tau090_r1`):**
  1. *Khuếch đại attention pre-softmax trên visual tokens:* Chặn forward của `Qwen2Attention` ở chế độ eager tại `active_layers = [2..23]`. Với mọi chỉ số $j \in \text{image\_positions}$ trên hàng query cuối, cập nhật điểm attention trước softmax:
     $$\widetilde A_{n,j} = \widetilde A_{n,j} + \alpha \cdot |\widetilde A_{n,j}|, \quad \alpha = 0.2$$
     sau đó để `softmax` chuẩn của Qwen2 tự tái chuẩn hóa tổng bằng 1.
  2. *Hidden-state similarity trigger:* Thử nghiệm 2 chế độ độc lập: `trigger_tau = None` (can thiệp mọi bước từ `start_layer=2`) và `trigger_tau = 0.90` (chỉ bật can thiệp khi $\cos(h_t, h_{t-1}) \ge 0.90$ để xử lý text inertia).
  3. *Text-only refinement ở cấp phân phối xác suất:* Chạy song song 1 nhánh text-only (không có `<IMG_CONTEXT>`) để thu $P_{\text{uncond}} = \text{softmax}(z_{\text{uncond}})$, kết hợp với $P_{\text{cond}} = \text{softmax}(z_{\text{cond}})$:
     $$\log \tilde P(v) = \gamma \log(P_{\text{cond}}(v) + \epsilon) - (\gamma - 1)\log(P_{\text{uncond}}(v) + \epsilon), \quad \gamma = 2.0,\ \epsilon = 10^{-8}$$
     lọc ngưỡng hợp lệ `cfg_beta = 0.1` trên $P_{\text{cond}}$ rồi lấy `argmax`.
  4. *Khác biệt port được ghi nhận minh bạch:* Bản port trên decoder-only `Qwen2` của Vintern không tái hiện `attention-mode prior` đặc thù của LLaVA.
- **Biến thể thử nghiệm R1 (`pai_selective_r1`):** Lấy saliency nội sinh $s_j$ từ `layers[12..23]` tại bước prefill (0% GT leakage), chỉ chọn top 35% visual tokens và cộng $\alpha_j |\widetilde A_{n,j}|$ lên tập token này. *(Kết quả Pilot: dù đạt `Recall_GT = 82.21%`, `Enrichment = 2.35×`, điểm VQA tụt `-8.31% ANLS` so với `pai_original_r1` → bị loại.)*

#### (2) `AvisC` — Attentional Vision Calibration (EMNLP 2024)
- **Bản gốc (`avisc_original_r1`, `avisc_original_p2_r2`):**
  1. *Top-$P$ Layer Selection:* Tại bước prefill, tính tổng khối lượng attention lên visual tokens ở từng tầng $m_\ell = \sum_{j \in \text{img}} A_\ell(q_{\text{last}}, j)$, chuẩn hóa $\tilde m_\ell = m_\ell / \sum_k m_k$, sắp xếp giảm dần và chọn tập tầng tối thiểu $\mathcal{L}_{\text{top-}P}$ có tổng tích lũy $\ge \gamma_{\text{layer}} = 0.5$.
  2. *Blind-Token Identification:* Trung bình hóa attention trên $\mathcal{L}_{\text{top-}P}$ để tính $AP_j^{\text{image}}$, xác định tập blind tokens $B = \{j : AP_j^{\text{image}} > \mu + \lambda\sigma\}$ với $\lambda = 1.0$. *(Đo thực tế trên Vintern-1B ở Pilot: tỷ lệ token được chọn trung bình `3.62%`, `Recall_GT = 29.34%`, `Enrichment = 10.16×`.)*
  3. *Nhánh phản thực & kết hợp logit:* Giữ nguyên embedding tại $j \in B$, gán bằng `0.0` toàn bộ non-blind tokens ($j \notin B$) để tạo $\ell_t^*$; kết hợp $\ell_t^{\text{final}} = (1 + \alpha)\ell_t - \alpha \ell_t^*$ ($\alpha = 1.0$) kèm cắt ngưỡng hợp lệ `beta = 0.1`.
- **Biến thể thử nghiệm R1 (`avisc_ocr_counterfactual_r1`):** Đảo cực mặt nạ bằng cách làm mờ mềm `0.15 * e_j` lên nhóm token có attention cao ở tầng sâu `L//2:`, dùng hệ số động $\alpha_t = 0.25 + (1.20 - 0.25)\tanh(\kappa \cdot \text{JSD}(P_t^+ \| P_t^-))$ và CAPC `beta = 0.04`. *(Kết quả Pilot: tụt `-7.45% EM` so với `avisc_original_r1` → bị loại.)*

#### (3) `ED` & `FastED` — Ensemble Decoding (ICLR 2025, `yjch00/ED`)
- **`ed_original_bugfix_r1` (`N+1 = 5` nhánh):** Ảnh toàn cục (`global_features`, 1–7 tiles) + toàn bộ 4 góc phần tư chồng lấn `overlap=0.10` (đã sửa lỗi tọa độ `quad_3` từ `cy - my` sang `cx - mx`), trộn logit bằng trọng số attention-guided chuẩn hóa $\sum_{k=0}^{4} w_k = 1$ (đã sửa lỗi dùng trọng số thô `~5e-4` ở Round 0), kèm **ED Adaptive Plausibility Constraint (APC)** lọc token thỏa $P_{\text{global}}(v) \ge \beta_{\text{apc}} \max_w P_{\text{global}}(w)$ ($\beta_{\text{apc}}=0.1$).
- **`fasted_original_bugfix_r1` / `fasted_original_p2_r2` (`2` nhánh):** Biến thể tăng tốc gồm đúng 2 nhánh: `global_features` + **1 góc phần tư** có trọng số attention cao nhất + **ED APC**.
- **`ed_entropy_r1` & `ed_entropy_tight_p2_r2` (`3` nhánh):** Gồm `global_features` + Primary RoI + Context-Expanded RoI (`margin=0.20` và `0.45`), trộn logit theo trọng số nghịch đảo entropy có chặn chống tự tin giả:
  $$w_{k,t} \propto \text{att}_k \cdot \exp\left(-\frac{\max(\mathcal{H}_{k,t}, H_{\min})}{\tau}\right), \quad H_{\min}=0.30,\ \tau=0.50,\ w_{\text{global}} \ge 0.40$$
  kèm **ED APC** ($\beta_{\text{apc}} = 0.08$).

#### (4) `ZoomEye` — Tree-Based Exploration (EMNLP 2025, `om-ai-lab/ZoomEye`)
- **`zoomeye_original_bugfix_r1` (đủ 5 cơ chế gốc):** (i) Đầu vào Global + Local kiểu AnyRes (`[global_features, local_crop]`, không loại bỏ `global_features`), (ii) Cây phân cấp 4 vùng con chồng lấn (`margin=0.15`), (iii) Tính `existing confidence` $c_{\text{exist}}(b)$ và `latent confidence` $c_{\text{latent}}(b)$ bằng tỷ lệ xác suất `P(Yes) / (P(Yes) + P(No))`, xếp hàng đợi theo $\text{Priority}(b, d) = \lambda_d c_{\text{exist}} + (1 - \lambda_d) c_{\text{latent}}$, (iv) Điều kiện dừng theo answering confidence (không ép ghi đè root khi confidence tụt), (v) Zoom-in và backtracking qua `heapq`.
- **Biến thể R1 (`zoomeye_kl_roi_r1`):** Chấm điểm ứng viên bằng phân kỳ KL thị giác-ngôn ngữ $D_{\text{KL}}(P(\cdot \mid b, q) \| P(\cdot \mid q_{\text{text-only}}))$, ghép `[global_features, best_crop]` (tối đa 7 tiles), log eval-only `Crop-to-GT Mean IoU` & `Recall@1`.
- **Biến thể R2 (`zoomeye_tight_roi_p2_r2` & `zoomeye_tight_pai_tau090_r2`):** Thử thay bộ chọn KL nhiều ứng viên bằng cắt cụm top-18% attention quanh đỉnh đơn bước (kèm Hybrid #2 ghép với `PAI tau=0.90`).

### 1.3. Trục 2 — Mở Rộng Backbone (`5CD-AI/Vintern-3B-beta`) & External Audit
- **Kiến trúc:** InternViT-300M + **Qwen2.5-3B-Instruct** (**36 tầng decoder**), chạy ở `torch.float16` trên T4, vá `post_init()` cho `transformers==5.22.1`, dùng vòng lặp giải mã KV-cache trực tiếp (`_vintern3b_greedy_from_embeds`, loại bỏ hoàn toàn `.chat()`/`.generate()`), cache `vit_embeds` đơn ảnh trên GPU và giải phóng ngay khi chuyển ảnh, đo `peak_allocated_mib` và `peak_reserved_mib`.
- **Các cấu hình đã thử:** `vintern_3b_greedy_p0_r1` (`P0`), `vintern_3b_greedy_p1_r1` (`P1`), `vintern_3b_greedy_p2_r2` (`P2`), `vintern_3b_roi_prior_cd_r1` (`RoI` từ tầng `20..35` + `Prior-CD` `alpha: 0.50→0.15`), và `vintern_3b_tight_roi_p1/p2_r2` (`RoI` tắt hoàn toàn `Prior-CD`: `alpha=0.0`).
- **Các phương pháp external đã kiểm định tính khả thi (Fail-Closed Audit):** `HALC` (`BLOCKED_NO_VINTERN_ADAPTER`, chỉ hỗ trợ LLaVA/MiniGPT-4/InstructBLIP/mPLUG-Owl2), `SECOND` (`BLOCKED_NO_VINTERN_ADAPTER`, kiến trúc `lmms-eval-vicuna`/LLaVA-NeXT), `VEGD` (`PAPER_ONLY_NO_VERIFIED_RUNNER`).

### 1.4. Quy Ước Đánh Giá Dual Metrics & Đối Chiếu Leader
- Lưu song song `raw_prediction` và `normalized_prediction` (chỉ bóc tiền tố hội thoại qua `strip_conversational_preamble`, bảo toàn dấu `-` trong `0 - 1`, `7h - 22h`, `19-12-2021`).
- Chấm đủ **4 ma trận** trên Original GT: `Std Raw`, `Std Norm` (chuẩn `scripts/benchmark/metrics.py`, NFC giữ 100% dấu tiếng Việt), `R7-Sym Raw`, `R7-Sym Norm` (đối xứng 2 chiều theo code point NFC, ngưỡng $\text{Sim}_{\text{char}} \ge 0.85$, chặn đoạn văn $> 25$ tokens, `normalize_numeric_units` tách dấu hàng nghìn VN khỏi số thập phân `3.5`).
- **Minh bạch đối chiếu Leader:** Chấm lại `results/sg_vcd_400_benchmark/predictions.jsonl` bằng cùng bộ chấm V4 cho kết quả trên toàn tập 1.222 QA là `R7-Sym Raw: 38.87% EM / 76.58% F1 / 62.68% Sub / 76.46% ANLS` và trên đúng 94 QA Pilot là `R7-Sym Norm: 31.91% EM / 70.63% F1 / 56.38% Sub / 69.45% ANLS` (khác với bảng công bố `52.62% / 80.33% / 79.28% / 80.09%`). Do đó báo cáo trình bày **tách bạch cả hai**: (i) đối chứng 1-1 trên đúng 94 QA Pilot bằng cùng bộ chấm V4, và (ii) bảng Leader 1.222 QA như **published reference**.

---

## 2. Lộ Trình Tinh Chỉnh Kỹ Thuật Qua Từng Vòng

### Round 0 (`standardized_external_400img_1222qa_v1` — Full 400 Ảnh / 1.222 QA)
- **Thiết lập:** 5 cấu hình thuần (`PAI`, `AvisC`, `ZoomEye`, `ED/FastED`, `Vintern-3B-beta`) trên `P0` (`ocr_short_vi_v2`), chạy song song 3 Colab T4 (`1.222 / 1.222 FULL_PASS`).
- **Phân rã thừa số 2×2 trên toàn bộ 1.222 QA Round 0 (`StdRaw → StdNorm → R7Raw → R7Norm`, Original GT):**

| Phương pháp (Round 0, N=1.222) | StdRaw (`EM / F1 / Sub / ANLS`) | StdNorm (`EM / F1 / Sub / ANLS`) | R7Norm (`EM / F1 / Sub / ANLS`) | $\Delta_{\text{norm}}$ (ANLS) | $\Delta_{\text{metric}}$ (ANLS) | $\Delta_{\text{inter}}$ (ANLS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PAI** (`1.35s/QA`) | 24.71 / 55.91 / 56.63 / 46.05 | 28.23 / 58.66 / 55.07 / 50.91 | 28.81 / 75.84 / 58.27 / 75.54 | +4.86 | +29.96 | -5.33 |
| **AvisC** (`1.48s/QA`) | 24.22 / 56.02 / 55.73 / 45.09 | 29.62 / 60.48 / 54.99 / 53.45 | 30.93 / 75.52 / 59.08 / 74.90 | +8.36 | +29.08 | -7.64 |
| **ZoomEye** (`1.04s/QA`) | 21.11 / 50.49 / 50.57 / 37.75 | 27.91 / 56.48 / 50.00 / 48.24 | 28.64 / 71.19 / 55.97 / 69.74 | +10.48 | +30.06 | -8.56 |
| **ED/FastED** (`2.05s/QA`) | 13.67 / 42.19 / 39.61 / 27.72 | 21.36 / 49.92 / 39.03 / 40.98 | 22.09 / 63.93 / 49.26 / 61.21 | +13.26 | +27.66 | -7.44 |
| **Vintern-3B-beta** (`1.60s/QA`) | 16.53 / 49.73 / 61.54 / 30.80 | 29.62 / 61.40 / 60.72 / 50.15 | 30.20 / 80.10 / 65.22 / 78.60 | +19.35 | +44.82 | -16.38 |

- **3 lỗi code thực tế trong Round 0 được phát hiện khi kiểm toán:**
  1. `ED` Cell 9: tọa độ `quad_3` viết `(max(0, cy - my), max(0, cy - my), w, h)` thay vì `cx - mx`; và trộn logit bằng trọng số thô `wt (~5e-4)` chưa chuẩn hóa làm co `ens_logits` ~2.000× và vô hiệu hóa `apc_beta=0.1`.
  2. `ZoomEye` Cell 10: điều kiện `or best_node['depth'] == 0` ép ghi đè root kể cả khi confidence giảm (`0.5268 → 0.4702`), đồng thời bỏ `global_features` (4–7 tiles) chỉ giải mã từ 2 tile.
  3. `Vintern-3B-beta` Cell 23: gọi `extract_feature(pv)` lặp lại cho từng QA thay vì 1 lần/ảnh (tốn gấp ~3× thời gian ViT).

### Round 1 Pilot (`round1_pilot_27img_94qa_v1` — 15 Cấu Hình, 27 Ảnh / 94 QA)
- **Tinh chỉnh thực hiện:** Sửa sạch 3 lỗi code Round 0; tách `ED` (`5` nhánh) vs `FastED` (`2` nhánh); giữ bản gốc đối chứng cho mọi phương pháp; thêm `Vintern-1B Greedy Anchor (P0 vs P1)`; bổ sung kiểm định ánh xạ visual tokens theo `ps_version='v2'` + 256 sub-box riêng cho thumbnail (xuất 6 ảnh PNG kiểm chứng).
- **Kết quả sàng lọc:**
  - *Thắng cổng Pilot:* `zoomeye_kl_roi_r1` (`73.61% F1 / 75.00% ANLS`, `Crop Mean IoU = 8.08%`), `avisc_original_r1` (`43.62% EM`), `pai_original_tau090_r1` (`+6.39% EM` & `+6.38% Sub` so với `pai_original_r1`), `ed_entropy_r1` (thắng cả `ED-Orig` & `FastED`), và `vintern_3b_greedy_p1_r1` (`44.68% EM / 74.00% F1 / 80.47% CW-ANLS`).
  - *Bị loại:* `pai_selective_r1` (`-8.31% ANLS` dù `Recall_GT = 82.21%`), `avisc_ocr_counterfactual_r1` (`-7.45% EM`), `vintern_3b_roi_prior_cd_r1` (`-10.81% F1`).
  - *Phát hiện hồi quy do Prompt `P1`:* Trên 11 mẫu `P0` đọc đúng nhưng `P1` đọc sai (`VnExpress → VIA EXPRESS`, `Kim Mai → Kem Mai`, `Vision → Vivid`, `Lipton Tea Shops → Phai Pho`), `P1` đặt câu hỏi trước chỉ dẫn làm phá vỡ cấu trúc tiền tố SFT của `Vintern-1B`, kéo `Substring` tụt `-10.64%` (`61.70% → 51.06%`).

### Round 2 Pilot (`round2_pilot_27img_94qa_v1` — 27 Ảnh / 94 QA)
- **Tinh chỉnh thực hiện:**
  1. Đổi sang prompt **`P2` (`ocr_short_vi_r2`)** khôi phục cấu trúc tiền tố SFT (`Chỉ dẫn: {question}`).
  2. Tắt hoàn toàn `Prior-CD` trên `Vintern-3B` (`alpha_start = 0.0, alpha_end = 0.0`), chạy đối chứng `vintern_3b_greedy_p2_r2`, `vintern_3b_tight_roi_p1_r2`, `vintern_3b_tight_roi_p2_r2`.
  3. Trên `Vintern-1B`, thử `ed_entropy_tight_p2_r2`, `fasted_original_p2_r2`, `zoomeye_tight_roi_p2_r2`, và `zoomeye_tight_pai_tau090_r2`.
- **Trạng thái đồng bộ hiện tại:** Đã hoàn tất **7 / 7 cấu hình** của **Colab 2 (`4/4`)** và **Colab 3 (`3/3`)** (`94/94 QA, 0 lỗi, 0 OOM`). **4 cấu hình của Colab 1** (`vintern_1b_greedy_p2_r2`, `avisc_original_p2_r2`, `pai_tau090_p2_r2`, `zoomeye_tight_avisc_hybrid_r2`) chưa có trong thư mục đồng bộ local.

---

## 3. Bảng Kết Quả Đối Chiếu Toàn Diện Trên 94 QA Pilot (Cùng Bộ Chấm V4)

### 3.1. Trục 1 — Các Phương Pháp Suy Luận trên `Vintern-1B-v3_5`

| Cấu hình (`Vintern-1B`) | Vòng | Std Norm (`EM / F1 / Sub / ANLS`) | R7-Sym Norm — UW (`EM / F1 / Sub / ANLS`) | R7-Sym Norm — CW *(Cluster-Weighted)* | Latency | Peak VRAM (Alloc/Resv) | Crop Mean IoU / Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Leader `predictions.jsonl` (cùng 94 QA, chấm V4)* | *Ref* | *30.85 / 58.68 / 51.06 / 51.86* | *31.91 / 70.63 / 56.38 / 69.45* | *—* | *—* | *—* | *—* |
| **`zoomeye_kl_roi_r1`** *(Hạng 1 — 1B)* | **R1** | **38.30 / 60.80 / 52.13 / 58.70** | **38.30 / 73.61 / 58.51 / 75.00** | **43.56 / 77.91 / 66.83 / 79.40** | 2.12s | 2.38 / 3.14 GB | **8.08% / 61.74%** |
| **`avisc_original_r1`** *(Hạng 1 EM — 1B)* | **R1** | **43.62** / 59.47 / 52.13 / **61.79** | **43.62** / 67.85 / 54.26 / 70.29 | **51.00** / 73.81 / 61.29 / 75.96 | 1.16s | 2.37 / 2.85 GB | — |
| **`ed_entropy_tight_p2_r2`** *(Hạng 1 nhánh ED)* | **R2** | 32.98 / 57.05 / **54.26** / 49.08 | 32.98 / **71.06** / **57.45** / 67.56 | 37.91 / **76.20** / **64.99** / 73.31 | 2.21s | 2.32 / 2.85 GB | 3.26% / 55.77% |
| `zoomeye_tight_roi_p2_r2` | **R2** | 32.98 / 56.28 / **54.26** / 54.21 | 32.98 / 70.66 / 56.38 / 71.48 | 37.91 / 75.87 / 64.12 / 76.54 | 1.16s | 2.32 / 2.84 GB | 3.27% / 57.09% |
| **`pai_original_tau090_r1`** *(Nhanh nhất)* | **R1** | 38.30 / 58.12 / 52.13 / 58.05 | 38.30 / 68.80 / 56.38 / 70.13 | 45.65 / 73.91 / 63.43 / 75.74 | **0.96s** | 2.35 / 2.83 GB | — |
| `pai_original_r1` | **R1** | 31.91 / 56.97 / 50.00 / 58.31 | 31.91 / 68.80 / 50.00 / 71.89 | 34.64 / 73.45 / 54.08 / 76.93 | 1.10s | 2.35 / 2.83 GB | — |
| `zoomeye_original_bugfix_r1` | **R1** | 37.23 / 57.93 / 48.94 / 58.43 | 37.23 / 67.75 / 53.19 / 69.26 | 43.74 / 73.05 / 60.21 / 74.77 | 2.13s | 2.36 / 3.21 GB | 4.19% / 87.60% |
| `ed_entropy_r1` | **R1** | 37.23 / 56.11 / 48.94 / 55.94 | 37.23 / 65.68 / 55.32 / 68.01 | 43.33 / 71.93 / 62.78 / 74.18 | 1.75s | 2.24 / 2.46 GB | — |
| `fasted_original_p2_r2` | **R2** | 37.23 / 55.47 / 47.87 / 55.67 | 37.23 / 64.70 / 53.19 / 67.02 | 41.41 / 70.96 / 61.49 / 72.87 | 1.29s | 2.24 / 2.45 GB | — |
| `ed_original_bugfix_r1` | **R1** | 32.98 / 51.03 / 44.68 / 48.98 | 32.98 / 62.97 / 54.26 / 64.88 | 37.66 / 67.41 / 59.49 / 69.63 | 2.68s | 2.24 / 2.47 GB | — |
| `avisc_ocr_counterfactual_r1` *(Loại)* | **R1** | 36.17 / 55.63 / 47.87 / 56.83 | 36.17 / 66.05 / 53.19 / 68.39 | 43.08 / 71.11 / 60.21 / 73.92 | 1.13s | 2.37 / 2.86 GB | — |
| `pai_selective_r1` *(Loại)* | **R1** | 28.72 / 52.32 / 42.55 / 53.54 | 28.72 / 61.52 / 43.62 / 63.58 | 30.18 / 66.06 / 48.07 / 67.63 | 1.42s | 2.35 / 2.83 GB | — |
| `zoomeye_tight_pai_tau090_r2` *(Lỗi KV-cache)* | **R2** | 0.00 / 11.47 / 5.32 / 18.58 | 0.00 / 20.30 / 9.57 / 25.33 | 0.00 / 18.61 / 9.78 / 22.75 | 2.53s | 2.34 / 3.06 GB | 3.27% / 57.09% |
| `vintern_1b_greedy_anchor_p0` *(Anchor)* | **R1** | 28.72 / 53.45 / 58.51 / 44.32 | 29.79 / 71.47 / 61.70 / 70.24 | 33.75 / 75.49 / 67.96 / 73.93 | 0.80s | 2.34 / 2.82 GB | — |
| `vintern_1b_greedy_anchor_p1` *(Anchor)* | **R1** | 36.17 / 54.89 / 46.81 / 56.48 | 36.17 / 63.92 / 51.06 / 66.44 | 42.66 / 68.99 / 57.65 / 72.38 | 0.64s | 2.35 / 2.83 GB | — |

### 3.2. Trục 2 — Mở Rộng Backbone (`5CD-AI/Vintern-3B-beta`, T4 FP16) & Tham Chiếu Leader

| Cấu hình (`Vintern-3B` / Reference) | Vòng | Std Norm (`EM / F1 / Sub / ANLS`) | R7-Sym Norm — UW (`EM / F1 / Sub / ANLS`) | R7-Sym Norm — CW *(Cluster-Weighted)* | Latency | Peak VRAM (Alloc/Resv) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vintern_3b_greedy_p2_r2`** *(Hạng 1 Toàn Cục)* | **R2** | **47.87 / 65.90 / 56.38 / 66.49** | **47.87 / 75.27 / 64.89 / 76.73** | **50.16 / 77.75 / 69.21 / 80.54** | **0.97s** | 7.73 / 9.41 GB |
| `vintern_3b_greedy_p1_r1` | **R1** | 44.68 / 64.93 / 58.51 / 64.89 | 44.68 / 74.00 / 63.83 / 74.87 | 49.15 / **79.06** / **70.52** / 80.47 | **0.97s** | 7.73 / 9.96 GB |
| `vintern_3b_greedy_p0_r1` | **R1** | 23.40 / 51.23 / 58.51 / 42.85 | 23.40 / 72.08 / 60.64 / 72.57 | 24.81 / 76.15 / 66.05 / 77.42 | 1.30s | 7.73 / 9.40 GB |
| `vintern_3b_tight_roi_p2_r2` *(Bỏ Prior-CD)* | **R2** | 37.23 / 55.92 / 47.87 / 57.51 | 37.23 / 66.91 / 57.45 / 70.21 | 40.79 / 72.78 / 64.99 / 75.50 | 1.98s | 7.66 / 9.39 GB |
| `vintern_3b_tight_roi_p1_r2` *(Bỏ Prior-CD)* | **R2** | 37.23 / 55.54 / 52.13 / 54.96 | 37.23 / 65.65 / 58.51 / 67.93 | 43.31 / 71.74 / 65.87 / 73.62 | 2.39s | 7.67 / 9.39 GB |
| `vintern_3b_roi_prior_cd_r1` *(Có Prior-CD)* | **R1** | 36.17 / 53.75 / 52.13 / 52.03 | 36.17 / 63.19 / 57.45 / 65.30 | 40.57 / 70.32 / 64.92 / 72.43 | 2.30s | 7.67 / 9.39 GB |
| *Leader SG-VCD R7 (Published 1.222 QA, Orig GT)* | *Pub* | *—* | *Published: 52.62 / 80.33 / 79.28 / 80.09* | *—* | *2.99s (L4)* | *10.55 GB* |

---

## 4. Phân Tích Kỹ Thuật Các Kết Quả Đạt Được & Nguyên Nhân Thất Bại Ở Round 2

1. **Hiệu ứng khôi phục tiền tố SFT (`P2`) trên `Vintern-3B-beta` và `ED-Entropy`:**
   - `vintern_3b_greedy_p2_r2` tăng đồng loạt cả 4 chỉ số `UW-R7Norm` so với `P1`: `+3.19% EM`, `+1.27% F1`, `+1.06% Sub`, `+1.86% ANLS`, đạt **`CW-ANLS = 80.54%`** và **`CW-EM = 50.16%`** ở tốc độ `0.97 s/QA`. Trên các ca từng hồi quy ở `P1`, mô hình đạt Exact Match trực tiếp: `qid=74` (`'Nhà thuốc'`), `qid=376` (`'ANTA SPORTS'`), `qid=2352` (`'Lipton Tea Shop'`), `qid=4853` (`'vnexpress'`).
   - `ed_entropy_tight_p2_r2` tăng **`+5.38% R7-F1`** (`65.68% → 71.06%`) và **`+2.13% Sub`** (`55.32% → 57.45%`) so với `ed_entropy_r1`, vượt F1 (`70.63%`) và Sub (`56.38%`) của đối chứng Leader 94 QA.
2. **Tại sao `Tight-RoI` (centroid chú ý đơn bước) kém hơn `ZoomEye-KL-RoI` (R1) và kéo tụt `Vintern-3B`:**
   - Dữ liệu `CropDiag` chứng minh định lượng: cắt trực tiếp quanh cụm top-18% attention đơn bước làm `Crop Mean IoU` giảm từ **`8.08%` (`zoomeye_kl_roi_r1`) xuống `3.27%` (`zoomeye_tight_roi_p2_r2`)**, và `Recall@Rec0.5` tụt từ `70.21%` xuống `59.57%`.
   - Trên `Vintern-3B`, dù tắt `Prior-CD` giúp phục hồi `+4.91% ANLS` (`65.30% → 70.21%`), việc ghép thêm một crop có `IoU ~3.3%` vẫn đưa chữ nhiễu từ biển hiệu lân cận vào ngữ cảnh (ví dụ `qid=2352`, `GT: 'lipton tea shop'`: `3B Greedy P2` đọc đúng `'Lipton Tea Shop'`, còn `3B Tight-RoI P2` đọc nhầm `'Phái Phố'` từ crop lệch).
3. **Truy vết lỗi `DynamicCache` in-place trong `zoomeye_tight_pai_tau090_r2` (`EM 0.00%`):**
   - Hàm `generate_zoomeye_tight_pai_tau090_r2` gọi bước probe `language_core(..., past_key_values=cond_kv, use_cache=False)` để đo `cos_sim(cur_h, prev_h)` trước khi gọi lại với `use_cache=True`. Trong **`transformers 5.22.1`**, `DynamicCache.update()` ghi nối trực tiếp vào `cond_kv` ngay cả khi `use_cache=False`, khiến mỗi token sinh ra bị nhân đôi trong KV-cache và phá vỡ toàn bộ chuỗi đầu ra (`'NH THAN'`).
   - Cách xử lý đúng là tái sử dụng `prev_h` trực tiếp từ bước decode trước mà không gọi bước probe riêng trên `cond_kv` (như cách `pai_original_tau090_r1` đã triển khai thành công).

---

## 5. Nhật Ký Loại Bỏ Chi Tiết Các Phương Pháp & Biến Thể Thất Bại (Rejection Log — Round 1 & Round 2)

Mọi cấu hình không vượt được bản gốc đối chứng trên Pilot hoặc gặp lỗi cấu trúc đều bị loại khỏi danh sách chạy Full Benchmark (hoặc ghi nhận cần sửa cơ chế ở Round 3 nếu là lỗi kỹ thuật):

| # | Cấu hình bị loại | Vòng | Điểm Pilot (`UW-R7Norm`: `EM / F1 / Sub / ANLS`) | Chênh lệch so với bản đối chứng | Chẩn đoán kỹ thuật & Nguyên nhân gốc rễ |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **`pai_selective_r1`** | R1 | `28.72 / 61.52 / 43.62 / 63.58` | `-3.19 EM / -7.28 F1 / -6.38 Sub / -8.31 ANLS` *(so với `pai_original_r1`)* | Dù kiểm định GT-bbox đạt `Recall_GT = 82.21%` và `Enrichment = 2.35×`, việc chỉ khuếch đại pre-softmax trên 35% visual tokens làm mất cân bằng ngữ cảnh không gian của 65% visual tokens còn lại (biên biển hiệu, mối quan hệ vị trí "bên trái / bên phải / phía dưới"), khiến mô hình trả lời sai thực thể mục tiêu. |
| 2 | **`avisc_ocr_counterfactual_r1`** | R1 | `36.17 / 66.05 / 53.19 / 68.39` | `-7.45 EM / -1.80 F1 / -1.07 Sub / -1.90 ANLS` *(so với `avisc_original_r1`)* | Đảo cực mặt nạ bằng cách làm mờ mềm `0.15 * e_j` lên nhóm token attention cao (`3.83%` visual tokens, `Recall_GT = 33.90%`, `Enrichment = 10.94×`) kết hợp $\alpha_t$ động làm nhiễu tín hiệu tương phản trên `Vintern-1B`. Ngược lại, cực blind-token gốc của `avisc_original_r1` (`3.62%` tokens, `Enrichment = 10.16×`) vẫn giữ được `EM = 43.62%` cao nhất trục 1B. |
| 3 | **`ed_original_bugfix_r1`** | R1 | `32.98 / 62.97 / 54.26 / 64.88` | `-4.25 EM / -2.71 F1 / -3.13 ANLS` *(so với `ed_entropy_r1`)*; `-8.09 F1` *(so với `ed_entropy_tight_p2_r2`)* | Chậm nhất trục 1B (`2.68 s/QA` do chạy 5 nhánh) nhưng điểm thấp nhất họ ED. Cắt ảnh thành 4 góc phần tư cứng cắt đứt ngang nhiều biển hiệu tiếng Việt nằm giữa khung hình; trộn đồng thời 4 góc làm loãng xác suất đúng của nhánh toàn cục. |
| 4 | **`vintern_3b_roi_prior_cd_r1`** | R1 | `36.17 / 63.19 / 57.45 / 65.30` | `-8.51 EM / -10.81 F1 / -6.38 Sub / -9.57 ANLS` *(so với `vintern_3b_greedy_p1_r1`)* | Thất bại do tác động kép: (i) trừ nhánh `Prior-CD` (`alpha: 0.50 → 0.15`) phá vỡ độ hiệu chuẩn phân phối ngôn ngữ vốn rất tốt của `Qwen2.5-3B-Instruct`, gây sai chính tả/cụt chữ; (ii) crop RoI chú ý đơn bước bị lệch biển hiệu. |
| 5 | **`vintern_3b_tight_roi_p1_r2` & `p2_r2`** | R2 | `37.23 / 65.65 / 58.51 / 67.93` (`P1`)<br/>`37.23 / 66.91 / 57.45 / 70.21` (`P2`) | `-10.64 EM / -8.36 F1 / -7.44 Sub / -6.52 ANLS` *(bản `P2` so với `vintern_3b_greedy_p2_r2`)* | Đã tắt hoàn toàn `Prior-CD` (`alpha = 0.0`, giúp phục hồi `+4.91% ANLS` so với R1) nhưng vẫn thua xa `3B Greedy P2` và chậm gấp đôi (`1.98–2.39s` vs `0.97s`). Nguyên nhân: ảnh toàn cục 6 tiles của 3B đã đủ nét, trong khi ghép thêm crop RoI có `IoU ~3.3%` lại bơm chữ nhiễu từ biển hiệu lân cận (vd `qid=2352`: đọc nhầm `'Phái Phố'` thay vì `'Lipton Tea Shop'`). |
| 6 | **`zoomeye_tight_roi_p2_r2`** | R2 | `32.98 / 70.66 / 56.38 / 71.48` | `-5.32 EM / -2.95 F1 / -2.13 Sub / -3.52 ANLS` *(so với `zoomeye_kl_roi_r1`)* | Thay bộ chọn crop nhiều ứng viên bằng phân kỳ KL (`zoomeye_kl_roi_r1`: `Crop Mean IoU = 8.08%`, `Recall@Rec0.5 = 70.21%`) bằng cắt centroid chú ý đơn bước làm `Crop Mean IoU` sụp xuống **`3.27%`** (`Recall@Rec0.5 = 59.57%`), dẫn đến định vị chữ kém hơn rõ rệt. |
| 7 | **`zoomeye_tight_pai_tau090_r2`** | R2 | `0.00 / 20.30 / 9.57 / 25.33` | Sụp toàn bộ (`-38.30 EM / -48.50 F1`) | **Lỗi kỹ thuật cài đặt (không phải lỗi lý thuyết PAI):** Gọi bước probe `language_core(..., past_key_values=cond_kv, use_cache=False)` khiến `DynamicCache.update()` trong `transformers 5.22.1` ghi nối **in-place** vào `cond_kv`, nhân đôi mọi token trong KV-cache và làm vỡ chuỗi giải mã (`'NH THAN'`). Loại bản chạy lỗi này; nếu ghép Hybrid ở Round 3 phải dùng `prev_h` trực tiếp từ bước trước mà không probe trên `cond_kv`. |

---

## 6. Định Hướng Tiếp Theo (Round 3 Pilot Hoặc Chốt Chạy Full 1.222 QA)

*(Lưu ý: Danh sách dưới đây đang ở trạng thái **ứng viên sau Pilot Round 2**, chưa chạy Full 1.222 QA cho đến khi hoàn tất các vòng tinh chỉnh Pilot mong muốn.)*

| Trục thử nghiệm | Ứng viên dẫn đầu hiện tại | Cơ sở từ dữ liệu Pilot (94 QA) |
| :--- | :--- | :--- |
| **Trục 1 — `Vintern-1B`** | `zoomeye_kl_roi_r1` | Hạng 1 toàn diện 1B (`73.61% F1 / 75.00% ANLS`, `CW 79.40% ANLS`, `Crop Mean IoU 8.08%`). |
| **Trục 1 — `Vintern-1B`** | `avisc_original_r1` *(chờ đối chiếu thêm `avisc_original_p2_r2` từ Colab 1)* | Hạng 1 `EM` trên 1B (`43.62% EM`, `CW 51.00% EM`), giữ nguyên cực blind-token gốc. |
| **Trục 1 — `Vintern-1B`** | `pai_original_tau090_r1` *(chờ đối chiếu thêm `pai_tau090_p2_r2` từ Colab 1)* | Nhanh nhất (`0.96s/QA`), trigger `tau=0.90` tăng `+6.39% EM` & `+6.38% Sub` so với PAI gốc. |
| **Trục 1 — `Vintern-1B`** | `ed_entropy_tight_p2_r2` | Hạng 1 họ ED (`71.06% F1 / 57.45% Sub`, `+5.38% F1` so với R1). |
| **Trục 2 — `Vintern-3B`** | `vintern_3b_greedy_p2_r2` | Hạng 1 toàn cục (`47.87% EM / 75.27% F1 / 64.89% Sub / 76.73% ANLS`, `CW 80.54% ANLS`, `0.97s/QA`, `7.73 GB VRAM`). |
