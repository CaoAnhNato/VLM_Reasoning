# FRSA-PBCF (`011`): Phóng đại Biến phân Từ vựng Lớp-0 theo Phân kỳ Poisson–Bregman kết hợp Giải mã Tương phản Trắc địa Fisher–Rao cho Bài toán VQA Văn bản Cảnh tiếng Việt không Huấn luyện

> **Thông tin Tái lập & Phiên bản Hệ thống**  
> - **Kiến trúc nền (Backbone)**: `5CD-AI/Vintern-1B-v3_5` (`InternViT-300M` + `Qwen2.5-0.5B-Instruct`, 24 lớp giải mã, tỷ lệ GQA 7:1, $D = 896$)  
> - **Nhánh & Commit Vô địch**: `main` (tích hợp từ `0f8a2d4d` / `base/frsa-011-frozen` tại `69e515f`) — **100% Training-Free**, $\le 2$ siêu tham số giải mã khóa cứng ($\lambda = 0.50, \beta = 0.05$)  
> - **Tập Dữ liệu Kiểm chuẩn**: 400 ảnh ViTextVQA đã hiệu chỉnh nhãn & tọa độ ([`results/swintextspotter_auto_annot/answer_bboxes_400_verified.json`](../results/swintextspotter_auto_annot/answer_bboxes_400_verified.json), `1,222` cặp câu hỏi–đáp án)  
> - **Mã nguồn Lõi**: [`src/nevfe/core/frozen_foveation.py`](../src/nevfe/core/frozen_foveation.py), [`src/nevfe/core/engine.py`](../src/nevfe/core/engine.py), [`src/nevfe/adapter/vintern_adapter.py`](../src/nevfe/adapter/vintern_adapter.py)  
> - **Kết quả Đạt được (Stage B, `1,222` QIDs)**: **64.12% Token F1** | **62.19% Substring Match** | **63.16% Composite** | **36.99% Exact Match** | **55.55% ANLS** | `1.932 s/Q` (`2.461 GB` peak VRAM trên NVIDIA L4)

---

## Tóm tắt (Abstract)

Các mô hình Ngôn ngữ–Thị giác cỡ nhỏ (như `Vintern-1B-v3_5`) thường sụp đổ năng lực nhận diện khi trả lời câu hỏi về văn bản cảnh tiếng Việt (Scene-Text VQA) chứa chữ viết kích thước nhỏ hoặc hệ thống dấu thanh–dấu phụ phức tạp. Phân tích định lượng trên bộ 400 ảnh kiểm chuẩn đã hiệu chỉnh (`1,222` vùng đáp án) cho thấy khi thu phóng ảnh về lưới chuẩn `448 × 448` của bộ mã hóa `InternViT-300M`, có tới **27.4% vùng đáp án (335/1,222) có chiều cao dưới 16 pixel** và **13.7% (168/1,222) dưới 12 pixel**, tạo ra nút thắt mất thông tin dưới ngưỡng lấy mẫu Nyquist mà các phương pháp giải mã tương phản ở đầu ra đơn thuần (như `IG-VFED`) không thể tự phục hồi.

Trong báo cáo này, chúng tôi trình bày phương pháp **FRSA-PBCF (`011`) kết hợp IG-VFED (`1,1,1`)** — một khung suy luận hoàn toàn không huấn luyện (*100% training-free*) vận hành theo cơ chế phóng đại biến phân tại Lớp-0 kết hợp giải mã tương phản trắc địa hai luồng. Khác với giả định ban đầu về việc trộn bản đồ năng lượng cạnh màu sắc phi ngữ nghĩa ($P_{\text{opt}}$), thực nghiệm cắt bỏ có hệ thống chứng minh rằng việc **tắt hoàn toàn nhánh quang học thuần túy** (`ablation_mask = "011"`, `comp_a = 0`) và chỉ dẫn hướng bằng **phân phối không gian từ vựng Lớp-0 chuẩn hóa Bregman** ($P_{\text{lex}}$) giúp loại bỏ triệt để hiện tượng phân tâm vào kết cấu nền (tường gạch, tán lá, khung cửa). Từ $P_{\text{lex}}$, một thuật toán **Bảng Tổng Tích (SAT) tối ưu hóa phân kỳ Poisson–Bregman** tìm ra chính xác vùng chữ nhật tối ưu $R^*$ ($A(R) \le 0.5$) trong không gian $O(1)$ cho mỗi ứng viên, kết hợp với bộ cắt đa-tile khớp tỷ lệ khung hình (`min_tile_dim = 112 px`, `max_tiles = 3`, phóng đại tới $4.0\times$ trên ảnh RGB sắc nét không làm mờ) được gác bởi **cổng siêu phân giải Nyquist** ($M_{\text{crop}} > M_{\text{glob}}$). Các đặc trưng vùng phóng đại $V_{\text{crop}}$ được nối tạm thời ngay sau thumbnail toàn cục trước thẻ `</img>` nhằm tận dụng hiệu ứng cửa sổ gần (1D RoPE recency) mà không làm biến đổi bộ nhớ đệm `V_global`, rồi đưa vào bộ giải mã hai luồng `IG-VFED` với tham chiếu trường trung bình (`MFVR`). Trên toàn bộ 400 ảnh kiểm chuẩn (`1,222` QIDs), **FRSA-PBCF (`011`)** vượt trội cả 3 hướng nghiên cứu song song (30 lần chạy của 3 đội), đạt **64.12% Token F1** (`+3.93 pp` so với `IG-VFED`, `+15.84 pp` so với `Vintern-1B` gốc), **62.19% Substring Match**, **36.99% Exact Match** (`+5.40 pp`), **55.55% ANLS** (`+6.69 pp`), và nâng hiệu năng nhóm chữ siêu nhỏ `CLASS_A` từ `18.99%` lên **`25.40%`** (`+6.41 pp`) mà không sửa bất kỳ trọng số mô hình hay trạng thái ẩn nào.

---

## 1. Giới thiệu (Introduction)

Đọc hiểu văn bản trong ảnh tự nhiên (Scene-Text Visual Question Answering — VQA) tại môi trường tiếng Việt đặt ra bài toán khắt khe hơn nhiều so với tiếng Anh do hai đặc thù đồng thời: (i) mật độ thông tin thị giác dày đặc trên các biển hiệu, băng rôn, thực đơn, bao bì sản phẩm với phông chữ đa dạng và tỷ lệ khung hình kéo dài cực đoan; và (ii) hệ thống chữ viết giàu dấu thanh (`sắc`, `huyền`, `hỏi`, `ngã`, `nặng`) cùng dấu phụ (`ă`, `â`, `ê`, `ô`, `ơ`, `ư`, `đ`), trong đó sự sai lệch chỉ vài pixel ở phần mũ chữ đủ biến đổi hoàn toàn ngữ nghĩa từ (ví dụ: `"sĩ tử"` thành `"sĩ từ"`, hay chữ số `"9"` thành `"0"`).

Khi triển khai các Mô hình Ngôn ngữ–Thị giác (VLM) gọn nhẹ như `Vintern-1B-v3_5` (`InternViT-300M` kết hợp `Qwen2.5-0.5B-Instruct`), đầu vào ảnh phải đi qua cơ chế chia lưới động chuẩn hóa về độ phân giải `448 × 448` pixel trên mỗi tile (`256` token thị giác/tile sau pixel-shuffle $2\times 2$, bước nhảy hiệu dụng `28 px`/token). Trên tập 400 ảnh ViTextVQA đã hiệu chỉnh (`1,222` câu hỏi), phép đo phân bố hộp giới hạn đáp án cho thấy diện tích vùng chứa câu trả lời có trung vị chỉ chiếm **1.818%** diện tích ảnh (phân vị 10% chỉ đạt **0.324%**, nhỏ nhất **0.0295%**). Khi thu phóng toàn ảnh về lưới `448 × 448`, có **335/1,222 vùng đáp án (27.4%) bị nén xuống chiều cao dưới 16 pixel** và **168 vùng (13.7%) dưới 12 pixel**. Dưới ngưỡng lấy mẫu Nyquist này, nét dấu tiếng Việt bị hòa lẫn vào điểm ảnh lân cận ngay từ lớp đầu tiên của bộ mã hóa thị giác.

Các nỗ lực trước đây trong chiến dịch tối ưu hóa suy luận không huấn luyện (Iterations 1–23) chủ yếu tập trung vào **giải mã tương phản ở không gian logit đầu ra**. Cụ thể, thuật toán `IG-VFED` (`commit 148f870`) kết hợp tham chiếu trường trung bình (`MFVR`) với phép ghép trắc địa Fisher–Rao theo hệ số Bhattacharyya ($BC_t$) và tăng cường triệt tiêu mào đầu tại bước $t=1$, qua đó xóa bỏ hoàn toàn lỗi lặp câu rào đón (`PREAMBLE_ECHO = 0`), đưa Token F1 vượt ngưỡng 60% lên `60.19%` và Exact Match lên `31.59%`. Tuy nhiên, chính `IG-VFED` cũng chạm trần vật lý: khi tín hiệu thị giác đầu vào đã mất nét dưới 4 pixel (`CLASS_A`), mô hình giải mã chỉ còn cách dựa vào **ảo giác tiền nghiệm ngôn ngữ** (*Prior Hallucination* — chiếm `534/1,222` câu ở `148f870`) — ví dụ tự đoán biển hiệu `"Samsung"` đi kèm chữ `"LG"` thay vì đọc được chữ nhỏ `"HC"`, hay đoán tác giả truyện tranh `"Gomi Taro"` thay vì đọc tên `"Phan Việt Chi"` chiếm chỉ `0.34%` diện tích ảnh.

Để phá vỡ giới hạn này mà vẫn giữ nguyên nguyên tắc **100% không huấn luyện (training-free)**, không dùng công cụ OCR ngoài lúc suy luận, và không làm hỏng đa tạp biểu diễn tiền huấn luyện (*pretrained manifold*) của `Vintern-1B-v3_5`, chúng tôi thiết kế và kiểm chứng **FRSA-PBCF (`011`)** (*Fisher–Rao Spherical Amplitude & Poisson–Bregman Chromatic Foveation — cấu hình tinh giản `"011"`*). Trong chiến dịch đánh giá song song giữa 3 nhóm nghiên cứu độc lập trên 3 miền (Miền 1: Quang học & RGB đầu vào; Miền 2: Phân bố đầu ra sau `lm_head`; Miền 3: Trạng thái ẩn trong bộ giải mã), phương pháp thuộc Miền 1 này đã đạt đỉnh cao nhất toàn chiến dịch.

Các đóng góp chính của báo cáo bao gồm:
1. **Phát hiện tính phản tác dụng của độ nổi quang học phi ngữ nghĩa trong không gian VLM**: Thông qua kiểm định cắt bỏ *factorial Leave-One-Out* (`"111"`, `"011"`, `"101"`, `"110"`), chúng tôi chứng minh bản đồ cấu trúc màu $SO(2)$ thuần túy ($P_{\text{opt}}$) thường bị kéo về kết cấu nền tần số cao (tường gạch, lưới sắt, tán cây), và việc **tắt $P_{\text{opt}}$ (`"011"`)** để giữ thuần túy định vị từ vựng Lớp-0 chuẩn hóa Bregman ($P_{\text{lex}}$) giúp tăng `+2.86 pp` Composite trên Stage A (`40.92%` so với `38.06%`).
2. **Thuật toán Tuyển chọn Vùng con Chính xác theo Phân kỳ Poisson–Bregman trên SAT**: Thay vì chọn hộp tham lam hay chia đôi mù quáng nhiều hộp phụ gây nhiễu (`box2`), `FRSA-PBCF` sử dụng Bảng Tổng Tích 2D (SAT) để tìm cực đại toàn cục hàm mục tiêu KL tổng quát $J_{\text{Pois}}(R) = P(R)\ln(P(R)/A(R)) - (P(R) - A(R))$ trên tập chấp nhận bị chặn diện tích $A(R) \le 0.5$, đảm bảo tìm ra duy nhất một tâm điểm chú ý cô đọng.
3. **Cổng Siêu phân giải Nyquist & Cắt Đa-Tile Khớp Tỷ lệ (`min_tile_dim = 112`)**: Hạ ngưỡng chia lưới tối thiểu từ `224 px` xuống `112 px` để mở khóa chia tile bất đối xứng `(2,1)` và `(3,1)` (độ phóng đại tới $4.0\times$) cho các biển hiệu ngang hẹp, chỉ cắt ảnh RGB sắc nét (*0 làm mờ*, *0 phản chiếu biên*) khi và chỉ khi độ phóng đại thực tế vượt lưới toàn cục ($M_{\text{crop}} > M_{\text{glob}}$), đồng thời đặt `V_crop` ngay sau thumbnail để tận dụng cửa sổ gần `1D RoPE` trước `</img>`.
4. **Đánh giá Thực nghiệm Toàn diện & Đối chiếu Đa miền**: Kiểm chứng trên 400 ảnh đã hiệu chỉnh (`1,222` QIDs), đạt **64.12% Token F1**, **62.19% Substring Match**, **63.16% Composite**, **36.99% Exact Match**, **55.55% ANLS**, thắng đối đầu trực tiếp `204 / 76 / 942` (Win/Loss/Tie) so với `IG-VFED` và dẫn đầu toàn bộ 30 cấu hình của cả 3 đội nghiên cứu.

---

## 2. Nghiên cứu Liên quan (Related Work)

### 2.1. Xử lý Độ phân giải Cao & Chia Lưới Động trong VLM
Các kiến trúc Vision Transformer (ViT) truyền thống cố định kích thước đầu vào dẫn tới mất chi tiết nghiêm trọng ở văn bản nhỏ. *FlexiViT* (Beyer và cs., CVPR 2023) phân tích sự đánh đổi giữa kích thước bản vá (*patch size*) và độ chi tiết hiệu dụng theo tiêu chuẩn lấy mẫu Nyquist. *NaViT* (Dehghani và cs., NeurIPS 2023) đề xuất cơ chế đóng gói nhiều tỷ lệ khung hình (*Patch n' Pack*), trong khi *UReader* (Ye và cs., EMNLP 2023 Findings) và *mPLUG-DocOwl 1.5* (Hu và cs., EMNLP 2024 Findings) chứng minh việc chia ảnh tài liệu/cảnh thành nhiều sub-tile khớp tỷ lệ khung hình giúp cải thiện vượt bậc khả năng đọc OCR không cần mô-đun ngoài. *Dragonfly* (Thapa và cs., arXiv:2406.00977) mở rộng theo hướng cắt nhiều sub-crop đa độ phân giải vượt qua kích thước gốc kết hợp gộp trung bình token. Cơ chế cắt đa-tile trong `FRSA-PBCF` kế thừa trực tiếp tư duy tối ưu biến dạng log-tỷ lệ khung hình (*log-aspect-ratio*) của *UReader* và *mPLUG-DocOwl 1.5*, đồng thời áp dụng cổng Nyquist theo tinh thần *FlexiViT* nhưng hoàn toàn không cần huấn luyện lại mạng chiếu (*projector*).

### 2.2. Phóng đại & Chọn Vùng Không Huấn luyện (Training-Free Visual Foveation)
Gần đây, hướng tiếp cận mô phỏng thị giác hố trung tâm (*foveation*) ở thời điểm suy luận (*test-time*) bùng nổ mạnh mẽ để giải quyết nút thắt băng thông thị giác. *Zoom-Refine* (Yu và cs., arXiv:2506.01663) và *ECP — Extract Candidate then Predict* (Lee và cs., arXiv:2507.10202) sử dụng chính MLLM ở bước thứ nhất để sinh tọa độ hộp giới hạn hoặc dự đoán thô nhằm cắt lại ảnh ở bước thứ hai. *ZoomSearch* (Zhou và cs., arXiv:2511.20460) tìm kiếm phân nhánh thích nghi theo patch cho ảnh viễn thám siêu phân giải. Các công trình mới như *LLMind* (arXiv:2603.14882) dùng ánh xạ Möbius thích nghi lấy mẫu sinh học, *FOVEA* (arXiv:2605.01345) mô hình hóa dưới dạng thiết kế thực nghiệm tối ưu Bayes tuần tự, *GazeEarth* (arXiv:2609.31747) tái phân bổ điểm ảnh liên tục giữ cấu trúc tô-pô, và *WhereBits* (arXiv:2611.23432) dùng tỷ số log chú ý giữa các lớp có trừ nền ảnh xám. Đáng chú ý, phân tích thực nghiệm quy mô lớn *What Does a Zoom Actually Add?* (Ge và cs., arXiv:2611.26904) chỉ ra rằng phần lớn các ca được giải cứu nhờ zoom không hẳn chỉ do thiếu điểm ảnh thô, mà do **tái mã hóa (re-tokenization) ở mật độ dày hơn và cô lập vùng nhiễu xung quanh**.

Khác với *Zoom-Refine* hoặc *ECP* vốn tốn thêm ít nhất một vòng tự hồi quy đầy đủ của LLM để sinh tọa độ (dễ bị sai lệch khi LLM đang ảo giác), và khác với *WhereBits* cần trích xuất bản đồ attention qua nhiều tầng/đầu giải mã (vốn xung đột với tối ưu hóa SDPA/FlashAttention), `FRSA-PBCF ("011")` thực hiện định vị **ngay tại Lớp-0 trước khi vào khối Transformer giải mã**, chỉ tốn một phép nhân ma trận nhẹ trên lưới patch $H_g \times W_g$ đã trích xuất sẵn của `V_global`.

### 2.3. Giải mã Tương phản Thị giác & Nền tảng Hình học Thông tin
Để kiềm chế ảo giác do tiền nghiệm ngôn ngữ lấn át bằng chứng thị giác, *VCD — Visual Contrastive Decoding* (Leng và cs., arXiv:2311.16922) đối chiếu phân bố logit giữa ảnh gốc và ảnh bị làm nhiễu Gaussian; *Delve into VCD* (Lee và cs., arXiv:2412.06775) phân tích các phép biến đổi thị giác gồm giảm mẫu (*downsampling*) và chỉnh sửa ảnh, đồng thời *CRoPS* (Anand và cs., arXiv:2601.00659) kết hợp nhiều nguồn đối chiếu nhằm khắc phục suy giảm hiệu quả ở cuối chuỗi sinh. Trên nền tảng toán học của phân kỳ Bregman (Banerjee và cs., JMLR 2005) — trong đó trọng tâm duy nhất tối thiểu hóa kỳ vọng phân kỳ là trung bình số học — và giải tích cấu trúc màu cộng tác (Duran và cs., SIAM J. Imaging Sci. 2016; Lefkimmiatis và cs., IEEE TIP 2013), hệ thống kết hợp tầng phóng đại không gian `FRSA-PBCF` với bộ giải mã `IG-VFED` đo độ chồng lấn trên đa tạp thống kê Fisher–Rao thông qua tham chiếu trường trung bình (`MFVR`) có cùng chiều dài chuỗi thị giác.

---

## 3. Phương pháp Đề xuất (Method)

Hệ thống tích hợp **FRSA-PBCF (`011`) + IG-VFED (`1,1,1`)** gồm 4 giai đoạn nối tiếp chặt chẽ, bảo toàn tuyệt đối bộ trọng số gốc của `Vintern-1B-v3_5` và không gắn bất kỳ hook sửa đổi trạng thái ẩn nào bên trong 24 tầng của `Qwen2.5-0.5B-Instruct`. Hình 1 và Sơ đồ luồng dưới đây mô tả kiến trúc tổng thể.

```mermaid
flowchart LR
    subgraph G1["Giai đoạn 1: Mã hóa Toàn cục & Lớp-0"]
        I["Ảnh RGB gốc I (W x H)"] --> VIT["InternViT-300M (Dynamic Tiling 448x448)"]
        VIT --> VG["V_glob (N_tiles, 256, 896) - Bất biến"]
        Q["Câu hỏi Q"] --> EMB["LM Embedding Lớp-0 trừ PROMPT_INSTRUCTION"]
        EMB --> EQ["E_Q (M, 896) float32"]
    end

    subgraph G2["Giai đoạn 2: Phóng đại FRSA-PBCF ('011')"]
        VG --> PLEX["P_lex (comp_b=1): Tâm hóa Bregman + Cosin max_m + Softmax"]
        EQ --> PLEX
        POPT["P_opt Quang học (comp_a=0): TẮT"] -.-> PLEX
        PLEX --> SAT["Poisson-Bregman SAT (comp_c=1): Cực đại J_Pois, A <= 0.5"]
        SAT --> RSTAR["Hộp tối ưu R* và điểm J*"]
    end

    subgraph G3["Giai đoạn 3: Cổng Nyquist & Cắt Đa-Tile"]
        RSTAR --> GATE{"J* > 1e-6 và M_crop > M_glob?"}
        GATE -- "Không" --> VEFF0["V_eff = V_glob"]
        GATE -- "Có" --> CROP["DynamicMultiTileROICropper (min_tile=112, max=3, RGB sạch)"]
        CROP --> VCROP["V_crop (N_crop, 256, 896)"]
        VCROP --> VEFF1["V_eff = cat([V_glob, V_crop], dim=0)"]
    end

    subgraph G4["Giai đoạn 4: Giải mã Hai luồng IG-VFED (1,1,1)"]
        VEFF0 --> PLUS["Luồng dương p_t+ (Qwen2.5-0.5B)"]
        VEFF1 --> PLUS
        VEFF1 --> MFVR["MFVR V^0 = 1_P' v_bar^T"]
        VEFF0 --> MFVR
        MFVR --> ZERO["Luồng tham chiếu p_t0 (cùng độ dài chuỗi)"]
        PLUS --> FR["Fisher-Rao: BC_t, alpha_t (t=1 boost), beta_t"]
        ZERO --> FR
        FR --> ANS["Token đầu ra -> Đáp án cuối"]
    end
```

![Kiến trúc tổng thể FRSA-PBCF (011) + IG-VFED (1,1,1)](figures/frsa_pbcf_011/fig1_architecture_pipeline.png)
*Hình 1: Kiến trúc 4 giai đoạn của hệ thống FRSA-PBCF (`011`) + IG-VFED (`1,1,1`) trên nền tảng `Vintern-1B-v3_5`, phân tách hoàn toàn định vị quang học–từ vựng tại Lớp-0 khỏi bộ giải mã ngôn ngữ.*

---

### 3.1. Bất biến Tensor của Backbone & Nguyên tắc Độc lập Miền

Với ảnh RGB đầu vào $I \in [0, 1]^{3 \times H \times W}$, mô-đun `extract_visual_features` chia ảnh theo tỷ lệ gần nhất thành $B = g_{x,\text{glob}} \times g_{y,\text{glob}}$ ô vuông (`max_dynamic_patch = 6`, kích thước `448 × 448`) kèm một ảnh thu nhỏ toàn cảnh (*thumbnail*) khi $B > 1$, tạo ra $N_{\text{tiles}}$ tile và tensor đặc trưng:
$$V_{\text{glob}} \in \mathbb{R}^{N_{\text{tiles}} \times P_{\text{tile}} \times D}, \quad P_{\text{tile}} = 256 \; (p_{\text{side}} = 16), \quad D = 896$$
trên kiểu `bfloat16`. Tensor $V_{\text{glob}}$ được lưu đệm (*cache*) cố định theo khóa ảnh (`_cached_vit_embeds`) và **tuyệt đối không bị biến đổi hay ghi đè** qua nhiều câu hỏi trên cùng một ảnh. Phần $B$ tile không gian đầu tiên được sắp xếp lại thành lưới patch không gian 2D $V \in \mathbb{R}^{H_g \times W_g \times D}$ với $H_g = p_{\text{side}}\, g_{y,\text{glob}}$ và $W_g = p_{\text{side}}\, g_{x,\text{glob}}$ (bước nhảy hiệu dụng $28\,\text{px}$ trên mỗi `448×448` tile).

Song song đó, ở Lớp-0 của `Qwen2.5-0.5B-Instruct`, câu hỏi sau khi loại bỏ khoảng trắng $Q$ được mã hóa thành $M$ token và tra cứu qua bảng nhúng từ vựng đầu vào `get_input_embeddings()`. Để khử thành phần hướng chung của câu lệnh khuôn mẫu tiếng Việt $I_{\text{prompt}} =$ `"Trả lời thật ngắn gọn câu hỏi sau dựa vào chữ xuất hiện trong ảnh: "`, chúng tôi trừ đi vector trung bình của câu lệnh chỉ dẫn:
$$E_Q = \mathbf{e}_{\text{L0}}(Q) - \mathbf{1}_M \left(\frac{1}{|I_{\text{prompt}}|} \sum_{k \in I_{\text{prompt}}} \mathbf{e}_{\text{L0}}(k)\right)^\top \in \mathbb{R}^{M \times D}$$
tạo thành truy vấn từ vựng Lớp-0 thuần ngữ nghĩa ở độ chính xác `float32`.

---

### 3.2. Phân phối Không gian Từ vựng Lớp-0 Chuẩn hóa Bregman ($P_{\text{lex}}$, Comp B)

Trong hàm `compute_lexical_spatial_distribution` ([`frozen_foveation.py:L14-L44`](../src/nevfe/core/frozen_foveation.py#L14-L44)), mục tiêu là đo mức độ tương đồng hướng giữa từng patch thị giác $v_u \in \mathbb{R}^D$ ($u \in \Omega = \{1,\dots,H_g\}\times\{1,\dots,W_g\}$) với các token câu hỏi $e_m \in \mathbb{R}^D$ sao cho bất biến hoàn toàn theo tỷ lệ (*scale-invariant*) và an toàn số học ở biên `float32`.

Đầu tiên, loại bỏ `NaN/Inf` và co tỷ lệ an toàn theo chuẩn $L^\infty$ (bảo toàn bất biến tỷ lệ dương cho biên lớn mà không tràn số):
$$\tilde{v}_u = \frac{v_u}{\max(1.0,\; \max_{w \in \Omega} \|v_w\|_\infty)}, \qquad \tilde{e}_m = \frac{e_m}{\max(1.0,\; \|e_m\|_\infty)}$$
Theo Định đề 1 của Banerjee và cs. (2005), trọng tâm duy nhất tối thiểu hóa kỳ vọng phân kỳ Bregman bình phương trên $\mathbb{R}^D$ là trung bình số học $\bar{v} = \frac{1}{H_g W_g} \sum_{w \in \Omega} \tilde{v}_w$. Phép trừ trọng tâm $\Delta v_u = \tilde{v}_u - \bar{v}$ giúp triệt tiêu thành phần DC nền chung của tất cả patch trong ảnh. Sau chuẩn hóa đơn vị với ngưỡng an toàn $\tau_d = \tau_v \sqrt{D}$ ($\tau_v = 10^{-6}$):
$$\hat{v}_u = \begin{cases} \dfrac{\Delta v_u}{\max(\|\Delta v_u\|_2, \tau_d)} & \text{nếu } \|\Delta v_u\|_2 > \tau_d \\ \mathbf{0} & \text{ngược lại} \end{cases}, \qquad \hat{e}_m = \begin{cases} \dfrac{\tilde{e}_m}{\max(\|\tilde{e}_m\|_2, \tau_v)} & \text{nếu } \|\tilde{e}_m\|_2 > \tau_v \\ \mathbf{0} & \text{ngược lại} \end{cases}$$
Mỗi patch nhận điểm khớp từ vựng cực đại trên các từ khóa câu hỏi $c_q(u) = \max_{m \in \{1,\dots,M\}} \langle \hat{v}_u, \hat{e}_m \rangle$, sau đó chuẩn hóa Z-score không gian theo $\bar{c}_q = \text{mean}(c_q)$ và $\sigma_q = \sqrt{\text{mean}((c_q - \bar{c}_q)^2)}$:
$$z_q(u) = \begin{cases} \dfrac{c_q(u) - \bar{c}_q}{\max(\sigma_q, \tau_v)} & \text{nếu } \sigma_q > \tau_v \\ 0 & \text{ngược lại} \end{cases}, \qquad P_{\text{lex}}(u) = \frac{\exp(z_q(u))}{\sum_{w \in \Omega} \exp(z_q(w))} \in \mathbb{R}^{H_g \times W_g}$$
Chú ý rằng khi $\sigma_q \le \tau_v$ hoặc câu hỏi rỗng, $P_{\text{lex}}$ tự động suy biến sạch về phân phối đều $u_0 = \frac{1}{H_g W_g}$, khiến bước tuyển chọn vùng con kế tiếp trả về vùng toàn ảnh và không cắt sai.

---

### 3.3. Cơ chế Mask `"011"`: Vì sao Tắt Nhánh Quang học $P_{\text{opt}}$ (`comp_a = 0`) & Tách rời Coupling

Trong thiết kế ban đầu của `FRSA-PBCF` (`spec_iter_3.md`), cấu hình đầy đủ `"111"` dự định nhân ghép kết hợp $P_{\text{lex}}$ với một bản đồ năng lượng cấu trúc màu $SO(2)$ thuần túy từ ảnh RGB gốc (`compute_bregman_optical_distribution`, `comp_a`):
$$\mathcal{E}_{\text{CST}}(u) = \sqrt{\frac{\max(0,\; J_{xx}(u)J_{yy}(u) - J_{xy}(u)^2)}{\max(0,\; J_{xx}(u) + J_{yy}(u)) + 10^{-12}}}, \qquad P_{\text{post}}(u) \propto P_{\text{opt}}(u) \cdot P_{\text{lex}}(u)$$
Về lý thuyết hình học vi phân (Duran và cs., 2016), $\mathcal{E}_{\text{CST}}$ triệt tiêu các cạnh thẳng 1D và làm nổi bật các góc giao nhau 2D (như nét chữ). Tuy nhiên, trong ảnh cảnh thực tế ngoài trời tại Việt Nam, **các vùng kết cấu phi ngữ nghĩa có góc giao 2D dày đặc** như tường gạch, song sắt cửa cuốn, tán lá cây, đèn trang trí hoặc bảng hiệu quảng cáo lớn không liên quan lại đạt $\mathcal{E}_{\text{CST}}$ rất cao, trong khi biển hiệu chứa chữ nhỏ cần hỏi có năng lượng màu nhạt hơn. Khi nhân $P_{\text{opt}} \cdot P_{\text{lex}}$ (cấu hình `"111"`), bản đồ hậu nghiệm bị kéo lệch khỏi vị trí từ vựng mục tiêu.

Thử nghiệm cắt bỏ *Leave-One-Out* trên tập Stage A (`probe_70` và `probe_100`) đã xác nhận dứt khoát điều này: khi tắt $P_{\text{opt}}$ (`ablation_mask = "011"`, tức sử dụng trực tiếp $P_{\text{lex}}$), điểm `comp_70` nhảy vọt từ `38.06%` (`"111"`) lên **`40.92%` (`+2.86 pp`)** và `f1_70` tăng từ `41.83%` lên **`46.12%` (`+4.29 pp`)**.

Ngoài ra, quá trình kiểm tra mã nguồn sau chiến dịch tại [`0f8a2d4d`](../src/nevfe/core/engine.py) còn phát hiện một **lỗi ghép đôi hai tầng (*dual-coupling*)**: ở phiên bản gốc đó, cờ `comp_a=0` không chỉ tắt $P_{\text{opt}}$ trong `foveate()` mà còn vô tình tắt hệ số trắc địa $\alpha_t$ trong `decode_step()`. Do `VinternNEVFEAdapter.generate()` luôn chạy `IG-VFED (1,1,1)` độc lập, tại nhánh chuẩn hóa `base/frsa-011-frozen` (`69e515f`, đã merge vào `main`), chúng tôi đã **tách hoàn toàn** hai khối này: `foveate_frozen_011()` được đóng băng bất biến tại [`frozen_foveation.py`](../src/nevfe/core/frozen_foveation.py), còn `NEVFEEngine.decode_step()` chạy cố định `IG-VFED (1,1,1)`. Toàn bộ kết quả đối chứng trong bài báo sử dụng đúng cấu hình chuẩn hóa này.

---

### 3.4. Tuyển chọn Vùng con Tối ưu theo Phân kỳ Poisson–Bregman ($J_{\text{Pois}}$, Comp C)

Từ phân phối không gian $P = P_{\text{lex}} \in \mathbb{R}_{\ge 0}^{H_g \times W_g}$ đã chuẩn hóa tổng bằng 1, hàm `select_poisson_bregman_subwindow` ([`frozen_foveation.py:L47-L95`](../src/nevfe/core/frozen_foveation.py#L47-L95)) tìm một hình chữ nhật trục-song-song duy nhất $R = [i_1, i_2) \times [j_1, j_2)$ tối đa hóa độ tập trung thông tin so với mật độ nền đều theo **phân kỳ KL tổng quát (Poisson–Bregman, $\beta = 1$)**:
$$J_{\text{Pois}}(R) = P(R) \ln \frac{P(R)}{A(R)} - \big(P(R) - A(R)\big)$$
trong đó $P(R) = \sum_{(i,j)\in R} P(i,j)$ là tổng khối lượng xác suất trong vùng $R$ và $A(R) = \frac{(i_2 - i_1)(j_2 - j_1)}{H_g W_g}$ là tỷ lệ diện tích chuẩn hóa.

Tập ứng viên hợp lệ $\mathcal{A}$ được ràng buộc bởi hai điều kiện hình học thiết yếu ($\varepsilon_k = 10^{-6}$):
$$\mathcal{A} = \Big\{ R = [i_1, i_2)\times[j_1, j_2) \;\Big|\; P(R) > A(R) + \varepsilon_k,\;\; \varepsilon_k \le A(R) \le 0.5 \Big\}$$
Ràng buộc $A(R) \le 0.5$ đóng vai trò **chốt chặn chống suy biến toàn ảnh**: nếu hộp phóng đại bao trùm quá 50% ảnh gốc thì tỷ lệ phóng đại thu được sẽ thấp và lãng phí token thị giác. Nhờ sử dụng **Bảng Tổng Tích 2D (Summed-Area Table — SAT)** qua `cumsum` hai chiều kết hợp chỉ số tam giác trên `triu_indices`, toàn bộ không gian $\binom{H_g+1}{2} \times \binom{W_g+1}{2}$ hình chữ nhật có thể có được tính toán chính xác bằng đại số tensor song song chỉ trong dưới $0.5\text{ ms}$ (không cần heuristic trượt cửa sổ cố định). Nếu cực đại $J^* = \max_{R \in \mathcal{A}} J_{\text{Pois}}(R) \le \varepsilon_k$, hệ thống trả về toàn ảnh và bỏ qua bước cắt.

Một điểm then chốt rút ra từ thử nghiệm thất bại của Iteration 2 (`FR-STVF`) là **chỉ giữ duy nhất một hộp mục tiêu $R^*$** ($N_{\text{box}} = 1$). Việc trích thêm hộp phụ `box2` bằng cách khử xác suất hộp 1 đã chiếm tới `256` token (`50%` ngân sách phóng đại) cho các biển hiệu gây nhiễu xung quanh, khiến nhóm đa biển hiệu `CLASS_C` sụt `-3.95 pp` ở Iteration 2; loại bỏ `box2` giải phóng toàn bộ ngân sách `max_tiles = 3` cho đúng đối tượng được hỏi.

---

### 3.5. Cắt Đa-Tile Khớp Tỷ lệ (`DynamicMultiTileROICropper`) & Cổng Siêu phân giải Nyquist

Khi $J^* > 10^{-6}$, tọa độ lưới $(i_1, j_1, i_2, j_2)$ được ánh xạ về tọa độ pixel $(x_1, y_1, x_2, y_2)$ và đưa qua `encode_transient_roi_crops` ([`vintern_adapter.py:L422-L515`](../src/nevfe/adapter/vintern_adapter.py#L422-L515)):

1. **Mở rộng lề ngữ cảnh an toàn**: Đệm `context_margin = 0.15` theo cả hai chiều (`pad_y = max(round(0.15 * raw_h), 2)`) để bảo vệ hoàn toàn các dấu thanh trên đầu chữ (như `ấ`, `ở`, `ũ`) và phần chân nét dưới (`g`, `y`, `p`, `q`) không bị xén mất ở mép hộp.
2. **Chọn lưới đa-tile tối thiểu biến dạng tỷ lệ khung hình**: Với ngưỡng phần cứng cũ `min_tile_dim = 224 px`, mọi biển hiệu có chiều rộng $\Delta_x < 448\,\text{px}$ đều bị ép về lưới `(1, 1)`, buộc phải đệm vuông rộng và lãng phí hơn 75% token vào nền xung quanh. Trong `FRSA-PBCF`, chúng tôi hạ `min_tile_dim = force_image_size // 4 = 112 px` với `max_tiles = 3`, tối ưu hóa lưới $(g_x^*, g_y^*) \in \{(1,1), (2,1), (1,2), (3,1), (1,3)\}$ thỏa $g_x^* \le \lfloor \Delta_x / 112 \rfloor$, $g_y^* \le \lfloor \Delta_y / 112 \rfloor$:
   $$(g_x^*, g_y^*) = \arg\min_{(g_x, g_y)} \left|\ln\left(\frac{\Delta_x}{\Delta_y}\right) - \ln\left(\frac{g_x}{g_y}\right)\right|$$
   Điều này mở khóa cắt ngang `(2,1)` và `(3,1)` đạt độ phóng đại hiệu dụng tới $4.0\times$ cho các dòng chữ dài và hẹp.
3. **Sàn tỷ lệ mượt & Cổng Siêu phân giải Nyquist**: Tính kích thước ô đẳng hướng $s_{\text{unit}} = \max(\Delta_x / g_x^*, \Delta_y / g_y^*)$ có kẹp sàn sigmoid mượt $s_{\text{floor}}$ theo chuẩn ViT patch (`32 px`), sau đó kiểm tra hệ số phóng đại Nyquist:
   $$M_{\text{crop}} = \min\!\left(\frac{448\, g_x^*}{S_x},\; \frac{448\, g_y^*}{S_y}\right), \qquad M_{\text{glob}} = \min\!\left(\frac{448\, g_{x,\text{glob}}}{W},\; \frac{448\, g_{y,\text{glob}}}{H}\right)$$
   **Nếu $M_{\text{crop}} \le M_{\text{glob}}$**, vùng ảnh đã đủ độ phân giải ở lưới toàn cục nên **bỏ qua hoàn toàn việc cắt** (tránh tốn độ trễ và token dư thừa). Ngược lại, cắt $g_x^* \times g_y^*$ ô RGB gốc **hoàn toàn sắc nét** (*0 làm mờ Gaussian*, *0 phản chiếu biên*), resize `BICUBIC` về `448 × 448` và trích xuất qua `extract_feature` thành $V_{\text{crop}} \in \mathbb{R}^{N_{\text{crop}} \times 256 \times 896}$.
4. **Vị trí nối sau Thumbnail (1D RoPE Recency Anchor)**: $V_{\text{crop}}$ được nối tạm thời **phía sau** $V_{\text{glob}}$ (`V_eff = cat([V_glob, V_crop], dim=0)`), đặt các token phóng đại sắc nét ngay sát thẻ đóng `</img>` và ngay trước câu hỏi tiếng Việt. Nghiên cứu đối chứng ở Team 1 Iteration 10 (`SKG-TTAF`) đã chứng minh việc chèn $V_{\text{crop}}$ trước thumbnail làm trôi token phóng đại ra xa cửa sổ gần `1D RoPE`, khiến Exact Match rơi từ `36.99%` xuống `30.69%`.

```mermaid
flowchart TD
    A["Hộp R* trên lưới H_g x W_g, giá trị J*"] --> B{"J* > 1e-6?"}
    B -- "Không (bản đồ đều / câu hỏi rỗng)" --> Z["Trả về None (chỉ dùng V_glob)"]
    B -- "Có" --> C["Ánh xạ pixel + Đệm lề 15% (bảo vệ dấu tiếng Việt)"]
    C --> D["DynamicMultiTileROICropper (min_tile_dim=112, max_tiles=3)"]
    D --> E["Chọn lưới (g_x*, g_y*) giảm thiểu |ln(dx/dy) - ln(gx/gy)|"]
    E --> F["Tính khung đẳng hướng S_x, S_y & M_crop"]
    F --> G{"Cổng Nyquist: M_crop > M_glob?"}
    G -- "Không (toàn cục đã đủ nét)" --> Z
    G -- "Có (cần siêu phân giải)" --> H["Cắt RGB gốc sạch 0 làm mờ -> Resize BICUBIC 448x448"]
    H --> I["V_crop -> Nối sau thumbnail: V_eff = [V_glob; V_crop]"]
```

![Cơ chế Phóng đại Poisson-Bregman và Cổng Nyquist](figures/frsa_pbcf_011/fig2_foveation_nyquist_mechanics.png)
*Hình 2: (a) Bản đồ phân phối từ vựng Lớp-0 $P_{\text{lex}}$ tập trung vào biển hiệu mục tiêu khi tắt nhiễu nền $P_{\text{opt}}$; (b) Không gian hàm mục tiêu $J_{\text{Pois}}(P, A)$ và vùng chấp nhận $A \le 0.5, P > A$; (c) Cơ chế hạ `min_tile_dim = 112 px` mở khóa lưới `(3, 1)` kết hợp cổng Nyquist.*

---

### 3.6. Giải mã Năng lượng Tự do Biến phân Hình học Thông tin (`IG-VFED (1,1,1)`)

Toàn bộ đặc trưng thị giác hiệu dụng $V_{\text{eff}}$ đi qua bộ giải mã hai luồng đồng bộ KV-cache ([`engine.py:L103-L153`](../src/nevfe/core/engine.py#L103-L153)):
- **Luồng dương ($p_t^+$)**: Sử dụng $V_{\text{eff}}$ nguyên bản.
- **Luồng tham chiếu trường trung bình (`MFVR`, $p_t^0$)**: Sử dụng tensor phẳng không gian $V^0 = \mathbf{1}_{P'} \bar{v}^\top$ với $\bar{v} = \text{mean}(V_{\text{eff}})$ có **cùng chiều dài token $P' = (N_{\text{tiles}} + N_{\text{crop}}) \times 256$**. Việc đồng bộ chiều dài và bảo toàn trị trung bình giúp giữ nguyên phân bố vị trí RoPE và câu lệnh, chỉ xóa sạch cấu trúc không gian của chữ viết.

Tại mỗi bước sinh token $t \ge 1$ trên kiểu `float32`, xác suất hai luồng $p_t^+ = \text{Softmax}(z_t^+)$ và $p_t^0 = \text{Softmax}(z_t^0)$ được đo khoảng cách trên đa tạp Fisher–Rao thông qua **Hệ số Bhattacharyya**:
$$BC_t = \text{clamp}\!\left(\sum_{w=1}^{|\mathcal{V}|} \sqrt{\max(0,\; p_t^+(w)\, p_t^0(w))},\; 0,\; 1\right)$$
Hệ số ghép tương phản trắc địa $\alpha_t$ và phép lái logit được định nghĩa với bộ khuếch đại bước đầu $t=1$ ($\lambda = 0.50$, $\beta = 0.05$):
$$\alpha_t = \lambda \sqrt{1 - BC_t^2} + \lambda \cdot \mathbb{I}(t = 1) \cdot BC_t, \qquad z_t^* = z_t^+ + \alpha_t (z_t^+ - z_t^0)$$
Khi $p_t^+$ và $p_t^0$ trùng nhau ở bước đầu ($BC_1 \to 1$, dấu hiệu mô hình định trả lời bằng câu rào đón `"Dựa vào hình ảnh..."` bất chấp nội dung chữ), thành phần $\lambda \cdot \mathbb{I}(t=1)\cdot BC_1$ chủ động đẩy mạnh phép trừ để triệt tiêu ngay câu rào đón; khi sinh đến thực thể cần đọc phụ thuộc mạnh vào ảnh ($BC_t$ nhỏ), $\lambda\sqrt{1-BC_t^2}$ tăng cường tự nhiên phần khuếch đại bằng chứng thị giác. Cuối cùng, sàn ngưỡng tin cậy $\beta_t = \beta \cdot BC_t$ lọc bỏ các token có $p_t^+(w) < \beta_t \max_{w'} p_t^+(w')$ (gán $-10^9$) trước khi lấy `argmax`.

---

### 3.7. Thuật toán Tổng quát (Algorithm 1)

```text
Thuật toán 1: Suy luận FRSA-PBCF ("011") + IG-VFED (1, 1, 1)
Đầu vào: Ảnh RGB gốc I (W x H), câu hỏi tiếng Việt Q, mô hình Vintern-1B-v3_5 (đóng băng),
         siêu tham số khóa cứng lambda = 0.50, beta = 0.05, max_tiles = 3, min_tile_dim = 112.
Đầu ra:  Chuỗi câu trả lời tiếng Việt Y.

1. Nếu I chưa có trong cache -> Trích xuất lưới động 448x448: V_glob <- InternViT(I) [N_tiles, 256, D].
2. Sắp xếp B tile không gian đầu của V_glob thành patch_embeds V in R^(Hg x Wg x D) (không sửa V_glob).
3. Trích xuất E_Q in R^(M x D) tại Lớp-0 của LLM trừ trung bình PROMPT_INSTRUCTION.
4. Tính phân phối từ vựng Lớp-0 chuẩn hóa Bregman:
   P_lex <- compute_lexical_spatial_distribution(V, E_Q)  [Phương trình mục 3.2; comp_a=0 tắt P_opt].
5. Tìm vùng con cực đại Poisson-Bregman bằng SAT 2D trên tập A(R) <= 0.5, P(R) > A(R) + eps_k:
   (R*, J*) <- select_poisson_bregman_subwindow(P_lex, comp_c=True).
6. Nếu J* > 1e-6:
     Ánh xạ R* về pixel + đệm lề 15% -> chọn lưới (gx*, gy*) với min_tile_dim=112, max_tiles=3.
     Nếu M_crop > M_glob (Cổng Nyquist đạt):
       Cắt các ô RGB gốc sắc nét (0 blur), resize BICUBIC 448x448 -> V_crop <- InternViT(crop_tiles).
       V_eff <- concat([V_glob, V_crop], dim=0).
     Ngược lại: V_eff <- V_glob.
   Ngược lại: V_eff <- V_glob.
7. Khởi tạo tham chiếu trường trung bình đồng độ dài V^0 <- 1_P' * mean(V_eff)^T.
8. Chạy Prefill cho luồng dương (V_eff, Q) -> (logits_plus, kv_plus) và luồng MFVR (V^0, Q) -> (logits_zero, kv_zero).
9. Lặp t = 1 .. max_new_tokens:
     Tính BC_t, alpha_t = lambda*sqrt(1-BC_t^2) + lambda*I(t=1)*BC_t, beta_t = beta*BC_t.
     next_id <- argmax_{w: p_t+(w) >= beta_t max p_t+} [z_t+(w) + alpha_t*(z_t+(w) - z_t0(w))].
     Nếu next_id là <|im_end|> hoặc EOS -> Dừng và giải mã chuỗi Y; ngược lại cập nhật kv_plus, kv_zero.
```

---

## 4. Thực nghiệm & Đánh giá trên 400 Ảnh Verified (Experiments)

### 4.1. Đặc trưng Bộ dữ liệu Kiểm chuẩn 400 Ảnh Verified & Thiết lập Đánh giá

Toàn bộ thực nghiệm được tiến hành trên tập kiểm chuẩn `ViTextVQA` gồm **400 ảnh** với **1,222 câu hỏi và 1,222 vùng hộp đáp án đã kiểm chứng thủ công** tại [`results/swintextspotter_auto_annot/answer_bboxes_400_verified.json`](../results/swintextspotter_auto_annot/answer_bboxes_400_verified.json). Bảng 1 tổng hợp các thông số hình học chứng minh tính khắc nghiệt của tập kiểm chuẩn này:

| Thuộc tính Tập dữ liệu (`400` Ảnh Verified) | Giá trị Đo trực tiếp | Ý nghĩa đối với Bài toán VLM |
| :--- | :---: | :--- |
| Số lượng ảnh / Số lượng QIDs & Vùng đáp án | `400` ảnh / `1,222` QIDs (`1,222` vùng) | Trung bình `3.055` câu hỏi mỗi ảnh |
| Vùng đáp án có biến thể GT bổ sung (`added_gt_answers`) | `151` vùng (`12.36%`) | Bao phủ đa dạng biến thể viết hoa/dấu câu tiếng Việt |
| Số vùng còn gắn cờ cần chỉnh tay (`needs_manual_edit`) | `0` (`0.00%`) | 100% nhãn và tọa độ đã hoàn tất kiểm chứng |
| Kích thước ảnh gốc: Rộng `W` (Min / Trung vị / Max) | `149` / `800` / `4,624 px` | Độ phân giải biến thiên gấp >30× |
| Kích thước ảnh gốc: Cao `H` (Min / Trung vị / Max) | `68` / `596` / `4,608 px` | Yêu cầu chia tile động + cổng Nyquist chặt |
| Diện tích hộp đáp án tương đối (P10 / Trung vị / P90 / Min) | `0.324%` / `1.818%` / `12.789%` / `0.0295%` | Hơn một nửa vùng đáp án chiếm < 2% ảnh |
| Chiều cao hộp đáp án gốc (P10 / P25 / Trung vị / P75 / Max) | `21` / `30` / `53` / `99` / `2,450 px` | Nhiều nhãn gốc chỉ cao ~10–21 px |
| **Chiều cao sau thu phóng về `448 × 448` (`<16 px` / `<12 px`)** | **`335` (`27.4%`) / `168` (`13.7%`)** (Trung vị `25.2 px`) | **Gần 1/3 câu hỏi bị nén dưới ngưỡng đọc dấu tiếng Việt** |

**Thiết lập Giao thức 2 giai đoạn & Chỉ số đánh giá**:
- **Stage A (Cắt bỏ & Sàng lọc nhanh)**: Chạy trên `configs/probe_100_manifest.json` gồm 100 QIDs phân tầng theo 5 lớp độ khó (`30` `CLASS_A`, `35` `CLASS_B`, `12` `CLASS_C`, `20` `CLASS_D`, `3` `CLASS_E`), tách thành `30` mẫu hiệu chuẩn (`is_calibration: true`) và `70` mẫu giữ kín (`held-out`) để chọn `ablation_mask` dựa trên `Composite_70 = (F1_70 + Substring_70) / 2`.
- **Stage B (Kiểm chuẩn Toàn tập)**: Chạy toàn bộ `1,222` câu hỏi bằng 4 worker song song trên GPU **NVIDIA L4** (Google Colab), đo lường **Token F1**, **Substring Match**, **Composite = `(F1 + Sub)/2`**, **Exact Match (EM)**, **ANLS**, độ trễ trung bình (`s/Q`) và đỉnh bộ nhớ VRAM (`GB`). Để thăng hạng chính thức, ứng viên phải đạt đồng thời **3 chốt chặn đơn điệu (*promotion ratchet*)**: $\Delta\text{Composite} \ge +0.25\text{ pp}$, không tụt `Token F1` và không tụt `Substring Match` quá ngưỡng cho phép so với mốc neo `IG-VFED` (`60.19%` / `61.46%`).

---

### 4.2. Kết quả Benchmark Chính & Đối chiếu Giữa 3 Đội Nghiên cứu

Bảng 2 đối chiếu toàn diện hiệu năng của `FRSA-PBCF ("011")` với các mốc lịch sử trên `Vintern-1B-v3_5` và kết quả cao nhất của cả 3 đội nghiên cứu độc lập trên cùng tập `1,222` QIDs:

| Phương pháp / Đội Nghiên cứu | Miền Can thiệp | Token F1 (%) | Substring (%) | Composite (%) | EM (%) | ANLS (%) | Độ trễ (`s/Q`) | Trạng thái |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Vintern-1B-v3_5` (Raw Greedy Baseline) | Không can thiệp | `48.28` | `36.80` | `42.54` | `25.37` | — | — | Mốc gốc |
| `NEVFE Iter 4` (Analytic Mean-Field) | Logit cơ sở | `56.25` | `50.41` | `53.33` | `25.86` | `48.05` | — | Baseline cũ |
| `MF-CD` (`commit ab3e9c4`, `main` cũ) | Giải mã đầu ra | `58.50` | `61.70` | `60.10` | `28.23` | `45.46` | `1.397` | Champion cũ |
| `IG-VFED (1,1,1)` (`commit 148f870`, Anchor) | Giải mã Fisher–Rao | `60.19` | `61.46` | `60.83` | `31.59` | `48.86` | `1.380` | Mốc neo chiến dịch |
| **Team 3 — `OG-DMFR`** (`iter_10`, `1b0f510`) | Đọc tầng ẩn 12–23 | `60.24` | `61.37` | `60.81` | `31.34` | `49.03` | `1.440` | Reject (`-0.09` Sub) |
| **Team 3 — `BSGQA-LTR`** (`iter_3`, `c379347`) | Đọc/lái tầng ẩn | `62.20` | `57.28` | `59.74` | **`38.46`** | **`56.91`** | **`1.328`** | Reject (`-4.18` Sub) |
| **Team 2 — `CH-BEIT / Iter 2`** | Hậu `lm_head` simplex | `62.14` | `60.72` | `61.43` | `35.19` | `53.23` | `1.367` | Reject (`-0.74` Sub) |
| **Team 2 Best — `BEIT-D ("011")`** (`iter_7`, `a6fdcca6`) | Hậu `lm_head` simplex | `61.77` | `61.46` | `61.62` | `34.12` | `51.76` | `1.555` | Vô địch Team 2 |
| **Team 1 Best — `FRSA-PBCF ("011")`** (`iter_3`, **`0f8a2d4d`**) | **Quang học & Từ vựng Lớp-0** | **`64.12`** | **`62.19`** | **`63.16`** | `36.99` | `55.55` | `1.932` | **Vô địch Toàn chiến dịch** |

*(Ghi chú: Trên hệ quy chiếu Original GT chưa bổ sung biến thể, `FRSA-PBCF ("011")` đạt `61.27%` F1, `57.53%` Substring, `33.14%` EM và `53.99%` ANLS — đều là đỉnh cao nhất so với tất cả các cấu hình vượt cổng Substring).*

Các phát hiện chính từ Bảng 2 và Hình 3:
- **Phá trần toàn diện cả hai chỉ số chốt**: `FRSA-PBCF ("011")` là cấu hình duy nhất đồng thời vượt mốc `64%` Token F1 (`+3.93 pp` so với `IG-VFED`, `+5.62 pp` so với `MF-CD`) **và** phá kỷ lục `Substring Match` lên **`62.19%`** (`+0.73 pp` so với `IG-VFED`, `+0.49 pp` so với `MF-CD`), đưa Composite lên **`63.16%`** (`+2.33 pp`).
- **Tăng trưởng đột phá ở độ chính xác khớp tuyệt đối (`EM`) và `ANLS`**: Exact Match tăng từ `31.59%` (`386` câu) lên **`36.99%` (`453` câu, `+5.40 pp`)**, còn ANLS tăng **`+6.69 pp`** (`48.86% -> 55.55%`), chứng minh phóng đại đúng vùng chữ giúp mô hình đọc đúng từng dấu thanh tiếng Việt thay vì đoán gần đúng.
- **Đối đầu trực tiếp từng câu hỏi (Pairwise Win / Loss / Tie)**: So với `IG-VFED (148f870)` trên cùng `1,222` QIDs, `FRSA-PBCF ("011")` thắng trực tiếp **204 câu**, chỉ thua **76 câu** và hòa **942 câu** (tỷ lệ thắng ròng **+128 QIDs**, tỷ suất thắng/thua đạt **2.68 : 1**).
- **Lý giải chiến thắng trước Miền 2 (`BEIT-D`) và Miền 3 (`OG-DMFR` / `BSGQA-LTR`)**: Cả Miền 2 và Miền 3 chỉ khai thác thông tin sẵn có trong biểu diễn thô từ lưới toàn cục. Khi nét chữ thực tế trên `448 × 448` đã mất dưới ngưỡng Nyquist (`<12–16 px`), không một phép lái logit hay đọc tầng ẩn nào có thể tái tạo thông tin thị giác đã bị xóa mờ; ngược lại, Miền 1 bổ sung trực tiếp các tile ảnh RGB gốc độ phân giải cao đúng lúc và đúng chỗ.

![So sánh Benchmark 400 Ảnh Verified và Đường biên Pareto 30 Iterations](figures/frsa_pbcf_011/fig3_benchmark_comparison_and_pareto.png)
*Hình 3: (a) Đối chiếu 5 chỉ số đánh giá chính trên 400 ảnh verified; (b) Biểu đồ phân tán Độ trễ – Hiệu năng qua 29 lần chạy hoàn tất Stage B của cả 3 đội (`team_2_iter_3` không có `summary_metrics.json`), cho thấy `FRSA-PBCF ("011")` xác lập đỉnh cao mới trên đường biên Pareto.*

---

### 4.3. Nghiên cứu Cắt bỏ Factorial Leave-One-Out (Stage A)

Để kiểm chứng vai trò nhân quả thực sự của từng thành phần trong `FRSA-PBCF`, Bảng 3 tổng hợp kết quả chạy ma trận cắt bỏ trực giao 3 thành phần (`comp_a`: Nhánh quang học $P_{\text{opt}}$; `comp_b`: Nhánh từ vựng Lớp-0 $P_{\text{lex}}$; `comp_c`: Tuyển chọn SAT Poisson–Bregman $J_{\text{Pois}}$) trên tập Stage A (`team_1_iter_3/probe_ablation_summary.json`):

| Cấu hình Mask | `P_opt` (`a`) | `P_lex` (`b`) | `SAT J_Pois` (`c`) | `F1_70` (%) | `Sub_70` (%) | **`Comp_70` (%)** | `F1_100` (%) | `Sub_100` (%) | Kết luận cơ chế |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline `IG-VFED` | — | — | — | `42.94` | `31.43` | `37.19` | `44.17` | `35.00` | Không phóng đại ROI |
| **`"101"`** (Thiếu $P_{\text{lex}}$) | ✓ | ✗ | ✓ | `40.43` | `28.57` | `34.50` | `43.73` | `34.00` | Sụt `-2.69 pp` dưới cả Baseline do zoom nhầm nền |
| **`"110"`** (Thiếu SAT) | ✓ | ✓ | ✗ | `42.94` | `31.43` | `37.19` | `44.17` | `35.00` | Bỏ SAT khiến không cắt được vùng nhỏ, về đúng Baseline |
| **`"111"`** (Bật cả 3) | ✓ | ✓ | ✓ | `41.83` | `34.29` | `38.06` | `45.58` | **`40.00`** | $P_{\text{opt}}$ kéo lệch tâm chú ý của $P_{\text{lex}}$ |
| **`"011"` (Đề xuất)** | **✗** | **✓** | **✓** | **`46.12`** | **`35.71`** | **`40.92`** | **`46.56`** | `39.00` | **Tối ưu tuyệt đối (`+2.86 pp` vs `"111"`, `+3.73 pp` vs Anchor)** |

Kết quả cắt bỏ phản bác hoàn toàn giả định trực giác rằng *"thêm đặc trưng cạnh màu $P_{\text{opt}}$ luôn hỗ trợ định vị chữ"*: khi tắt $P_{\text{lex}}$ (`"101"`), hệ thống zoom nhầm vào các chi tiết nền rườm rà khiến `Comp_70` tụt còn `34.50%` (`-2.69 pp` tệ hơn cả không zoom); ngược lại, khi giữ $P_{\text{lex}} + \text{SAT}$ và **tắt hoàn toàn $P_{\text{opt}}$ (`"011"`)**, điểm `Comp_70` vọt lên **`40.92%`** và `F1_100` đạt **`46.56%`**.

---

### 4.4. Phân tích Chiều sâu theo Loại Câu hỏi & Lớp Độ khó `CLASS_A..CLASS_E`

#### Hiệu năng theo 5 Loại Câu hỏi (`1,222` QIDs)
Bảng 4 cho thấy `FRSA-PBCF ("011")` **cải thiện đồng đều trên tất cả 5 nhóm câu hỏi và trên cả 4 chỉ số đánh giá** (F1, Substring, ANLS, EM) so với `IG-VFED (148f870)`:

| Loại Câu hỏi | Số QIDs | `IG-VFED` F1 / Sub / ANLS / EM (%) | `FRSA-PBCF ("011")` F1 / Sub / ANLS / EM (%) | Mức tăng $\Delta\text{F1}$ / $\Delta\text{ANLS}$ / $\Delta\text{EM}$ |
| :--- | :---: | :---: | :---: | :---: |
| **`number_count`** *(Số đếm / Số lượng)* | `114` | `57.38` / `65.79` / `53.04` / `38.60` | **`63.13`** / **`67.54`** / **`61.30`** / **`44.74`** | **`+5.75`** / **`+8.26`** / **`+6.14 pp`** |
| **`where`** *(Địa điểm / Ở đâu)* | `78` | `65.04` / `56.41` / `57.25` / `37.18` | **`70.38`** / **`57.69`** / **`64.58`** / **`43.59`** | **`+5.34`** / **`+7.33`** / **`+6.41 pp`** |
| **`what_name`** *(Tên gọi / Cái gì)* | `341` | `64.36` / `63.34` / `54.76` / `38.42` | **`68.38`** / **`63.64`** / **`60.23`** / **`42.82`** | **`+4.02`** / **`+5.47`** / **`+4.40 pp`** |
| **`which_who`** *(Loại nào / Ai)* | `320` | `57.20` / `62.19` / `42.61` / `27.81` | **`60.99`** / **`63.12`** / **`49.22`** / **`32.81`** | **`+3.79`** / **`+6.61`** / **`+5.00 pp`** |
| **`other`** *(Câu hỏi khác)* | `369` | `58.78` / `58.81` / `45.77` / `25.20` | **`61.88`** / **`59.35`** / **`53.04`** / **`31.44`** | **`+3.10`** / **`+7.27`** / **`+6.24 pp`** |

Đáng chú ý nhất là nhóm **`number_count`** (`+5.75 pp` F1, `+8.26 pp` ANLS) và **`where`** (`+5.34 pp` F1, vọt qua mốc **`70.38%`**): các con số (số nhà, số điện thoại, năm, giá tiền) và địa chỉ trên biển hiệu thường có kích thước cực nhỏ và không thể suy đoán từ tiền nghiệm ngôn ngữ nếu thiếu ảnh phóng đại rõ nét.

![Nghiên cứu Cắt bỏ Factorial và Phân tích theo Loại Câu hỏi](figures/frsa_pbcf_011/fig4_ablation_and_question_types.png)
*Hình 4: (a) So sánh điểm Stage A giữa 4 cấu hình cắt bỏ, khẳng định `"011"` dẫn đầu rõ rệt; (b) Mức tăng Token F1 đồng đều trên cả 5 loại câu hỏi của ViTextVQA.*

#### Hiệu năng theo Phân tầng Độ khó `probe_100` (`CLASS_A..CLASS_E`)
Bảng 5 đối chiếu Token F1 trên 100 QIDs phân tầng (`configs/probe_100_manifest.json`) cùng phần còn lại (`UNLABELED`):

| Phân tầng (`probe_100`) | Đặc trưng Diện tích & Khó khăn | Số QIDs | `MF-CD` (`ab3e9c4`) F1 | `IG-VFED` (`148f870`) F1 | **`FRSA-PBCF ("011")`** F1 (Sub / EM) | $\Delta\text{F1}$ vs `IG-VFED` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CLASS_A`** | Chữ siêu nhỏ (diện tích `0.030%–0.262%`) | `30` | `15.60%` | `18.99%` | **`25.40%`** (`33.33%` / `6.67%`) | **`+6.41 pp`** *(EM gấp 2×)* |
| **`CLASS_B`** | Bối cảnh rõ, lỗi tiền nghiệm / cắt ngắn | `35` | `62.88%` | `63.68%` | **`64.71%`** (`37.14%` / `17.14%`) | **`+1.03 pp`** |
| **`CLASS_C`** | Nhiều biển hiệu cạnh tranh | `12` | `42.09%` | `46.86%` | **`52.46%`** (`41.67%` / `8.33%`) | **`+5.60 pp`** |
| **`CLASS_D`** | Chuỗi dài / nhiều trường thông tin | `20` | `45.58%` | **`47.38%`** | `44.56%` (`50.00%` / `20.00%`) | `-2.82 pp` *(Sub `+10.0 pp`)* |
| **`CLASS_E`** | Bối cảnh rất khó / ngữ nghĩa ẩn | `3` | `36.23%` | `36.23%` | `36.23%` (`33.33%` / `33.33%`) | `0.00 pp` |
| `UNLABELED` | Phần còn lại của `1,222` QIDs | `1,122` | `59.98%` | `61.62%` | **`65.69%`** (`64.26%` / `39.04%`) | **`+4.07 pp`** |

Trên `CLASS_A` (nút thắt chữ siêu nhỏ `<4px`), `FRSA-PBCF ("011")` bứt phá từ `15.60%` (`ab3e9c4`) và `18.99%` (`148f870`) lên **`25.40%`**; đồng thời `CLASS_C` tăng **`+5.60 pp`** nhờ loại bỏ hộp phụ `box2` gây nhiễu giữa nhiều biển hiệu. Riêng `CLASS_D` tăng mạnh Substring Match từ `40.00%` lên **`50.00%` (`+10.0 pp`)** dù F1 giảm nhẹ `-2.82 pp` do mô hình đôi khi đọc thêm từ ngữ cảnh xung quanh khi phóng đại danh sách nhiều cửa hàng.

---

### 4.5. Phân tích Lỗi Forensic & Ví dụ Định tính Thực tế

Sử dụng bộ phân loại ưu tiên xác định của [`scripts/benchmark/diff_predictions.py`](../scripts/benchmark/diff_predictions.py) (`MATCHED > PREAMBLE_ECHO > TRUNCATION > GLYPH_CONFUSION > PRIOR_HALLUCINATION`), Bảng 6 và Hình 5b ghi nhận sự dịch chuyển rõ rệt của các lỗi qua ba cột mốc:

| Nhóm Phân loại Lỗi (`1,222` QIDs) | `MF-CD` (`ab3e9c4`) | `IG-VFED` (`148f870`) | **`FRSA-PBCF ("011")`** | Dịch chuyển (`FRSA` vs `IG-VFED`) |
| :--- | :---: | :---: | :---: | :---: |
| **`MATCHED`** (`EM = 1` hoặc `F1 ≥ 0.99`) | `345` (`28.2%`) | `386` (`31.6%`) | **`453` (`37.1%`)** | **`+67` câu khớp hoàn hảo (`+17.4%`)** |
| **`PRIOR_HALLUCINATION`** (`ANLS < 0.65` phẳng dấu) | `577` (`47.2%`) | `534` (`43.7%`) | **`451` (`36.9%`)** | **`-83` ca ảo giác tiền nghiệm** |
| **`GLYPH_CONFUSION`** (gần đúng $\ge 0.65$, nhầm dấu/ký tự) | `291` (`23.8%`) | `291` (`23.8%`) | `306` (`25.0%`) | `+15` *(một phần từ ảo giác chuyển sang gần đúng)* |
| **`TRUNCATION`** (cắt cụt tiền tố) | `9` (`0.7%`) | `11` (`0.9%`) | `12` (`1.0%`) | `+1` *(ổn định $\le 1\%$)* |
| **`PREAMBLE_ECHO`** (câu rào đón thừa) | `0` (`0.0%`) | `0` (`0.0%`) | **`0` (`0.0%`)** | **Duy trì tuyệt đối 0 lỗi** |

![Phân bố Chiều cao Hộp Đáp án và Tiến hóa Lỗi Forensic](figures/frsa_pbcf_011/fig5_dataset_distribution_and_errors.png)
*Hình 5: (a) Phân bố chiều cao hộp đáp án trên lưới `448 × 448` của 400 ảnh verified; (b) Chuyển dịch phân loại lỗi qua 3 mốc; (c) Token F1 theo phân tầng `CLASS_A..CLASS_E`.*

Bảng 7 trích xuất các ví dụ thực tế từ log dự đoán trên `1,222` QIDs, minh họa cả các ca cứu lỗi ngoạn mục lẫn các ca lỗi còn tồn đọng:

| Trạng thái | QID (Ảnh, Tỷ lệ BBox) | Câu hỏi | Đáp án chuẩn (GT) | `IG-VFED (148f870)` | `FRSA-PBCF ("011")` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cứu lỗi** | `10076` (`3378.jpg`, `0.33%`) | *trên bảng chữ sam sung có chữ gì ?* | `hc` | `LG` *(F1: 0.0%)* | **`HC`** *(F1: 100%)* |
| **Cứu lỗi** | `11339` (`3812.jpg`, `0.34%`) | *cuốn sách này do ai viết chữ việt nam ?* | `phan việt chi` | `Gomi Taro` *(F1: 0.0%)* | **`Phan Việt Chi`** *(F1: 100%)* |
| **Cứu lỗi** | `10728` (`3591.jpg`, dải ngang `677×43 px`) | *đơn vị gialong chuyên làm cái gì ?* | `thi công gian hàng hội chợ vietbuild` | `Advertising & Construction Co., Ltd` *(0.0%)* | **`Thi công gian hàng hội chợ Vietbuild`** *(100%)* |
| **Cứu lỗi** | `10608` (`3550.jpg`, `4032×3024 px`) | *quán sau quán hai phượng và quán ba bảo bán gì ?* | `gà ta nướng` | `Gà ta nướng, gà nướng + xôi, cơm cháy, cơm + cơm cháy...` *(19.4%)* | **`Gà ta nướng`** *(100%)* |
| **Cứu lỗi** | `5847` (`2021.jpg`, `0.42%`) | *báo này đăng vào thứ mấy ?* | `thứ tư` | `Báo này đăng vào thứ 2` *(25.0%)* | **`Thứ Tư`** *(100%)* |
| **Tồn đọng** | `613` (`206.jpg`, `512×377`, cao `15 px`) | *số điện thoại của nhà hàng này là gì ?* | `05103919229` | `05/10391922` *(0.0%)* | `05103910229` *(nhầm số `9` → `0`)* |
| **Tồn đọng** | `1009` (`341.jpg`, `1080×1080`) | *chiếc xe bò đã làm điều gì ?* | `chiếc xe bò đã ship hàng triệu sĩ tử 2k5 ra chuồng gà` | `Ship hàng triệu sĩ từ 2k5 ra chuồng gà` *(72.7%)* | `Ship hàng triệu sĩ từ 2k5 ra chuồng gà` *(nhầm dấu hỏi `tử` → `từ`)* |
| **Tồn đọng** | `247` (`68.jpg`, `1280×960`, `0.16%`) | *ở đây có bán điện thoại nào ?* | `galaxy note9` | `Ở đây có bán điện thoại Oppo.` *(0.0%)* | `Ở đây có bán điện thoại Oppo.` *(bị kéo sang biển hiệu Oppo lớn cạnh đó)* |

---

### 4.6. Phân tích Hiệu năng Tính toán & Đánh đổi Pareto

Trên phần cứng NVIDIA L4 (4 worker phân mảnh dữ liệu xác định, không mất mẫu nào trong `1,222 / 1,222` QIDs), `FRSA-PBCF ("011")` hoàn tất toàn bộ benchmark trong **`678.2 giây` (`11.30 phút`)**, đạt tốc độ **`31.06 câu/phút`** (**`1.932 giây / câu hỏi`**) với đỉnh bộ nhớ **`2.461 GB` VRAM**. So với `IG-VFED` (`1.380 s/Q`), độ trễ tăng thêm `+0.552 s/Q` (`+40.0%`) chủ yếu đến từ việc mã hóa thêm $1\text{--}3$ tile phóng đại qua `InternViT-300M` và kéo dài chuỗi đầu vào cho `Qwen2.5-0.5B`. Mặc dù chậm hơn ngưỡng tức thời của Miền 2 (`BEIT-D`: `1.555 s/Q`, `61.62%` Comp), mức tăng `+2.33 pp` Composite (`+3.93 pp` F1, `+5.40 pp` EM) đặt `FRSA-PBCF ("011")` vào vị trí điểm không bị trội (*non-dominated*) có chất lượng cao nhất trên toàn đường biên Pareto của 30 lần thử nghiệm (Hình 3b).

---

## 5. Thảo luận, Giới hạn & Hướng phát triển (Limitations & Future Work)

### Giới hạn Hiện tại
1. **Nhận diện chữ số và dấu thanh ở ảnh gốc có độ phân giải rất thấp (`GLYPH_CONFUSION = 306`)**: Với các ảnh gốc vốn nhỏ hoặc mờ sẵn (như QID `613`, ảnh `512 × 377 px`, số điện thoại cao `15 px`), phép nội suy `BICUBIC` lên `448 × 448` không thể tạo thêm thông tin tần số cao vốn không tồn tại trong ảnh gốc, dẫn tới nhầm giữa `'9'` và `'0'` hay dấu `'hỏi'` và `'huyền'`.
2. **Định vị từ vựng dựa trên phép lấy cực đại `max_m` trên từng từ khóa**: Phép chiếu `max_m <v_hat, e_hat_m>` có thể bị thu hút bởi một từ chung chung lặp lại ở biển hiệu lớn (ví dụ từ `"điện thoại"` kéo hộp chú ý về quầy `"Oppo"` lớn thay vì nhãn `"Galaxy Note9"` nhỏ ở QID `247`).
3. **Độ trễ `1.932 s/Q` và hiện tượng cắt rời ngữ cảnh đa vùng (`CLASS_D`)**: Chiến lược cắt 1 vùng duy nhất đạt Composite tối ưu trên 90% mẫu, nhưng với câu hỏi liệt kê nhiều cửa hàng rời rạc (`CLASS_D`), một vùng chữ nhật đơn lẻ khó bao phủ đồng thời mọi thực thể mà vẫn đạt độ phóng đại cao.

### Hướng phát triển Kế tiếp
Từ tổng hợp kết quả của cả 3 đội nghiên cứu, hai hướng kết hợp trực giao đầy hứa hẹn nhất gồm:
- **Gom Cụm Từ khóa Đặc hiệu (Specificity-Weighted Soft-OR)**: Thay `max_m` trong $P_{\text{lex}}$ bằng trọng số độ đặc hiệu KL cầu chia sẻ RMS (đã giúp Team 1 Iteration 9 `SKS-OIF` đạt kỷ lục Stage A `41.68%` và nâng `CLASS_A` lên `30.34%` F1) nhưng **giữ nguyên hoàn toàn bộ cắt không chồng lấn** `DynamicMultiTileROICropper` và vị trí nối sau thumbnail của `FRSA-PBCF ("011")` để tránh lỗi nhân đôi ký tự qua mép tile.
- **Kết hợp Trực giao với Miền 2 (`BEIT-D`) và Miền 3 (`OG-DMFR`)**: Vì `FRSA-PBCF ("011")` đóng băng hoàn toàn ở Lớp-0 đầu vào, `BEIT-D` vận hành trên không gian logit sau `lm_head`, còn `OG-DMFR` đọc chỉ đọc (*read-only*) tầng ẩn `12..23` với $0$-ULP sai lệch KV-cache, ba kỹ thuật này tạo thành chuỗi bổ trợ không xung đột nhằm giải quyết đồng thời cả 3 nút thắt: chữ siêu nhỏ (Miền 1), ảo giác hậu tố và phân phối đầu ra (Miền 2), và ghi đè tiền nghiệm ở các lớp trên của bộ giải mã (Miền 3).

---

## 6. Kết luận (Conclusion)

Báo cáo đã trình bày chi tiết phương pháp **FRSA-PBCF (`011`) + IG-VFED (`1,1,1`)** — giải pháp không huấn luyện kết hợp định vị không gian từ vựng Lớp-0 chuẩn hóa Bregman, tối ưu vùng con chính xác theo phân kỳ Poisson–Bregman trên bảng tổng tích 2D, cắt đa-tile khớp tỷ lệ khung hình qua cổng siêu phân giải Nyquist, và giải mã tương phản trắc địa Fisher–Rao hai luồng. Thực nghiệm trên **400 ảnh ViTextVQA đã kiểm chứng (`1,222` QIDs)** khẳng định việc loại bỏ nhiễu quang học phi ngữ nghĩa (`"011"`) là nhân tố quyết định giúp đạt **64.12% Token F1**, **62.19% Substring Match**, **63.16% Composite**, **36.99% Exact Match** và **55.55% ANLS**, thiết lập đỉnh cao mới trên toàn bộ đường biên hiệu năng giữa 3 đội nghiên cứu độc lập với mức tiêu thụ chỉ `2.461 GB` VRAM và tốc độ `1.932 s/Q`.

---

## Tài liệu tham khảo (References)

1. **Banerjee, A., Merugu, S., Dhillon, I. S., & Ghosh, J.** (2005). *Clustering with Bregman Divergences*. Journal of Machine Learning Research (JMLR), 6, 1705–1749.
2. **Beyer, L., Izmailov, P., Kolesnikov, A., Caron, M., Kornblith, S., Zhai, X., Minderer, M., Tschannen, M., Alabdulmohsin, I., & Pavetic, F.** (2023). *FlexiViT: One Model for All Patch Sizes*. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 14496–14506. arXiv:2212.08013.
3. **Dehghani, M., Mustafa, B., Djolonga, J., Heek, J., Minderer, M., Caron, M., Steiner, A., Puigcerver, J., Geirhos, R., Alabdulmohsin, I., Oliver, A., Padlewski, P., Gritsenko, A., Lučić, M., & Houlsby, N.** (2023). *Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution*. Advances in Neural Information Processing Systems (NeurIPS), 36, 2252–2274. arXiv:2307.06304.
4. **Ye, J., Hu, A., Xu, H., Ye, Q., Yan, M., Xu, G., Li, C., Tian, J., Qian, Q., Zhang, J., Jin, Q., He, L., Lin, X., & Huang, F.** (2023). *UReader: Universal OCR-free Visually-situated Language Understanding with Multimodal Large Language Model*. Findings of EMNLP 2023, 2841–2858. arXiv:2310.05126.
5. **Hu, A., Xu, H., Ye, J., Yan, M., Zhang, L., Zhang, B., Li, C., Zhang, J., Jin, Q., Huang, F., & Zhou, J.** (2024). *mPLUG-DocOwl 1.5: Unified Structure Learning for OCR-free Document Understanding*. Findings of EMNLP 2024, 14099–14120. arXiv:2403.12895.
6. **Leng, S., Zhang, H., Chen, G., Li, X., Lu, S., Miao, C., & Bing, L.** (2023). *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding (VCD)*. arXiv:2311.16922.
7. **Thapa, R., Chen, K., Covert, I., Chalamala, R., Athiwaratkun, B., Song, S. L., & Zou, J.** (2024). *Dragonfly: Multi-Resolution Zoom-In Encoding Enhances Vision-Language Models*. arXiv:2406.00977.
8. **Lee, Y.-L., Tsai, Y.-H., & Chiu, W.-C.** (2024). *Delve into Visual Contrastive Decoding for Hallucination Mitigation of Large Vision-Language Models*. arXiv:2412.06775.
9. **Yu, X., Guan, D., Yang, M. Y., & Gu, Y.** (2025). *Zoom-Refine: Boosting High-Resolution Multimodal Understanding via Localized Zoom and Self-Refinement*. arXiv:2506.01663.
10. **Lee, J., Choi, Y., Choi, H., Kim, H., & Kim, S.** (2025). *A Training-Free, Task-Agnostic Framework for Enhancing MLLM Performance on High-Resolution Images (ECP)*. arXiv:2507.10202.
11. **Zhou, Y., Jiang, C., Yuan, C., & Li, J.** (2025). *Look Where It Matters: Training-Free Ultra-HR Remote Sensing VQA via Adaptive Zoom Search (ZoomSearch)*. arXiv:2511.20460.
12. **Anand, N., Jha, S., Bamba, U., & Rahaman, R.** (2026). *CRoPS: A Training-Free Hallucination Mitigation Framework for Vision-Language Models*. arXiv:2601.00659.
13. **LLMind** (2026). *Bio-inspired Training-free Adaptive Visual Representations for Vision-Language Models*. arXiv:2603.14882.
14. **FOVEA** (2026). *The Perceptual Bandwidth Bottleneck in Vision-Language Models: Active Visual Reasoning via Sequential Experimental Design*. arXiv:2605.01345.
15. **GazeEarth** (2026). *The Earth in One Gaze: Training-Free Active Focus for UHR Remote Sensing Understanding*. arXiv:2609.31747.
16. **WhereBits** (2026). *Bits, Not Boxes: Label-Free Layer Selection for Visual Localization in VLMs*. arXiv:2611.23432.
17. **Ge, Z., Li, A., Geng, K., & Qiu, W.** (2026). *What Does a Zoom Actually Add? Decomposing Fine-Grained Perception Failures in Vision-Language Models*. arXiv:2611.26904.
18. **Duran, J., Moeller, M., Sbert, C., & Cremers, D.** (2016). *Collaborative Total Variation: A General Framework for Vectorial TV Models*. SIAM Journal on Imaging Sciences, 9(1), 116–151.
19. **Lefkimmiatis, S., Ward, J. P., & Unser, M.** (2013). *Hessian Schatten-Norm Regularization for Linear Inverse Problems*. IEEE Transactions on Image Processing, 22(5), 1873–1888.
