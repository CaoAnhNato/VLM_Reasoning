# BÁO CÁO KẾT QUẢ THỰC NGHIỆM ROUND 4 — FULL DATASET (`400` ẢNH / `1.222` QA)

- **Nguồn dữ liệu xác thực:** `SG-VCD_T4_Results/external_baselines_t4/round4_full_400img_1222qa_v1/` (`dataset_sha256: 06215835169a43bd7b75f095f18b32dfa743d9186c6e90c54fc350040e8013b5`)
- **Phạm vi:** `1.222 / 1.222` QA (`FULL_PASS`, `0` lỗi) trên GPU `Tesla T4` (`FP16`, `transformers==5.22.1`)
- **Xác nhận:** Toàn bộ 7 phương pháp trong thư mục đều là **kết quả cải thiện của Round 4 trên toàn bộ tập dữ liệu** (`RUN_MODE = FULL`).

---

## 1. Kết Quả Tốt Nhất (Best Result)

- **Phương pháp đạt kết quả tốt nhất:** **`vintern_3b_strict_verified_kl_roi_p3_r4`** (`5CD-AI/Vintern-3B-beta` + Strict Confidence/Entropy-Gated KL-RoI, tỷ lệ kích hoạt RoI `27,09%`, độ trễ TB `2,49 s/QA`, Peak VRAM `7.747 MiB`, `0` OOM)
  - **Thang đo chuẩn gốc (`std_norm` / `std_raw`):**
    - **EM:** **`43,86%`** (`std_raw`: `43,04%`)
    - **Token-F1:** **`69,01%`** (`std_raw`: `68,20%`)
    - **Substring Match:** **`57,86%`** (`std_raw`: `58,51%`)
    - **ANLS ($\tau=0.5$):** **`66,07%`** (`std_raw`: `64,60%`)
  - **Thang đo mở rộng tham chiếu (`r7_sym_norm`):** EM `44,44%` | Token-F1 `80,12%` | Substring `66,28%` | ANLS `80,57%`
- **Tốt nhất ở nhóm mô hình nhẹ 1B (`Vintern-1B-v3_5`):** **`avisc_original_p2_r3`** (`std_norm`: EM **`35,27%`**, Token-F1 **`61,61%`**, ANLS **`57,09%`**, độ trễ TB **`1,27 s/QA`**).

---

## 2. So Sánh Với Các Phương Pháp Khác (`1.222 / 1.222` QA)

| Hạng | Phương pháp | Backbone | EM (`std_norm`) | Token-F1 (`std_norm`) | Substring (`std_norm`) | ANLS (`std_norm`) | Token-F1 (`r7_sym_norm`) | ANLS (`r7_sym_norm`) | Độ trễ TB |
|:-:|:---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`vintern_3b_strict_verified_kl_roi_p3_r4` (Tốt nhất)** | `Vintern-3B-beta` | **43,86%** | **69,01%** | **57,86%** | **66,07%** | **80,12%** | **80,57%** | 2,49 s/QA |
| 2 | `vintern_3b_greedy_p3_r4` | `Vintern-3B-beta` | 43,62% | 68,39% | 57,12% | 65,77% | 79,50% | 79,99% | — |
| 3 | `avisc_original_p2_r3` *(Tốt nhất 1B)* | `Vintern-1B-v3_5` | 35,27% | 61,61% | 52,95% | 57,09% | 75,35% | 75,04% | **1,27 s/QA** |
| 4 | `zoomeye_kl_pai_smooth_p3_r4` | `Vintern-1B-v3_5` | 33,80% | 60,48% | 56,71% | 55,03% | 74,71% | 74,97% | 1,75 s/QA |
| 5 | `zoomeye_kl_avisc_p2_r3` | `Vintern-1B-v3_5` | 32,00% | 58,58% | 47,46% | 54,44% | 71,31% | 70,56% | 2,66 s/QA |
| 6 | `zoomeye_kl_roi_multiscale_early_cd_p3_r4` | `Vintern-1B-v3_5` | 30,52% | 58,17% | 57,53% | 48,61% | 74,77% | 74,13% | 1,58 s/QA |
| 7 | `zoomeye_kl_roi_early_cd_p3_r4` | `Vintern-1B-v3_5` | 30,03% | 57,56% | 57,69% | 47,32% | 74,56% | 73,67% | 1,39 s/QA |

---

## 3. Đối Chiếu Mức Cải Thiện So Với Round 0 (`standardized_external_400img_1222qa_paper_v1`)

| Nhóm mô hình | Round 0 (Tốt nhất trước cải thiện) | Round 4 (Sau cải thiện) | Mức tăng (`std_norm` vs Round 0) |
|---|---|---|---|
| **3B (`Vintern-3B-beta`)** | Zero-shot: EM `16,53%` \| F1 `49,73%` \| ANLS `30,80%` | `vintern_3b_strict_verified_kl_roi_p3_r4`: EM **`43,86%`** \| F1 **`69,01%`** \| ANLS **`66,07%`** | **+27,33% EM \| +19,28% F1 \| +35,27% ANLS** |
| **1B (`Vintern-1B-v3_5`)** | AvisC: EM `24,22%` \| F1 `56,02%` \| ANLS `45,09%` | `avisc_original_p2_r3`: EM **`35,27%`** \| F1 **`61,61%`** \| ANLS **`57,09%`** | **+11,05% EM \| +5,59% F1 \| +12,00% ANLS** |
