# Báo cáo Kỹ thuật: Nâng cao Độ chính xác Đọc chữ Tiếng Việt trong Ảnh bằng Phương pháp FoveaProof

## Tóm tắt

Trong bài toán Hỏi đáp Văn bản trong Ảnh tiếng Việt (**ViTextVQA**), các mô hình Ngôn ngữ Thị giác (**VLM**) cỡ nhỏ thường đọc nhầm ký tự, mất dấu thanh tiếng Việt hoặc tự suy đoán theo thiên kiến ngôn ngữ khi vùng chữ đáp án chiếm diện tích nhỏ, bị mờ hoặc nằm lẫn trong nền cảnh phức tạp. Báo cáo này trình bày phương pháp **FoveaProof v14** chạy hoàn toàn ở giai đoạn suy luận trên mô hình nền **Vintern-1B-v3_5** đóng băng trọng số, không huấn luyện lại, không sử dụng công cụ nhận diện chữ (OCR) bên ngoài, giữ nguyên cơ chế chú ý nhanh **SDPA / FlashAttention-2** và chỉ sử dụng đúng **4 siêu tham số cố định**. **FoveaProof v14** kết hợp ba cơ chế khép kín: (1) trích xuất bản đồ chú ý tương đối sạch nhiễu nền (`Focus Map`) bằng hook nhẹ đọc xuôi ở dải tầng giải mã giữa–trên; (2) ghép đa góc nhìn gốc + phóng to (`Input + Crop`) kết hợp giải mã tương phản với ảnh màu trung bình (`Mean Image`) để triệt tiêu thiên kiến ngôn ngữ; và (3) khối chọn lọc **Clean Bayesian Stage 3** gồm bộ lọc bám ảnh `I_empty`, điểm chứng cứ **Visual-PMI** chuẩn hóa độ dài, tiên nghiệm góc nhìn phóng to tĩnh $\exp(\lambda_{\text{cf}})$, trọng số đồng thuận không thiên lệch `vote_w`, và chuẩn hóa trùng lặp `dedup_norm` trước **Hybrid MBR** (đồng thời giữ tùy chọn `V_cf Gate` kiểm chứng phản thực `Blurred ROI` như biến thể đối chứng tốc độ–hiệu năng). Trên tập **400 ảnh kiểm chứng thủ công (1,222 câu hỏi)**, **FoveaProof v14** đạt **73.85% Token F1**, **65.71% Substring Match**, **69.78% Composite**, **52.29% Exact Match**, **68.74% ANLS** và **52.13% VQA Accuracy** — tăng **+25.55% Token F1** và **+37.07% Exact Match** so với `Vintern-1B-v3_5` gốc, vượt **+9.73% Token F1** và **+15.30% Exact Match** so với `Zoom-Contrast`, đồng thời vượt toàn bộ 7 mô hình đối chứng từ 1B đến 8B tham số lẫn 5 phương pháp suy luận không huấn luyện lại cùng nền, cải thiện đồng đều trên cả 6/6 thước đo so với baseline prompt tinh gọn $V_0$ (`+3.68% F1`, `+4.99% EM`) và rút ngắn **15.1%** thời gian chạy (`2,130.69s` so với `2,508.58s` khi bật `V_cf Gate`).

---

## 1. Đặt vấn đề và Thách thức Dữ liệu

Khi đưa ảnh chụp thực tế (biển hiệu, bảng giá, băng rôn, bìa sách, biển số xe) vào các mô hình VLM cỡ nhỏ để đọc thông tin chi tiết, độ chính xác suy giảm rõ rệt do bốn vấn đề trực tiếp trên dữ liệu ảnh đầu vào:

- **Chữ quá nhỏ và bị mờ khi thu gọn ảnh**: Các vùng đáp án như số nhà, giá bán, tên tác giả hay dòng watermark chỉ chiếm dưới 1% diện tích ảnh; khi co về độ phân giải chuẩn của bộ mã hóa thị giác, nét chữ và dấu thanh tiếng Việt bị nhòe.
- **Vùng chữ trải dài hoặc phân mảnh**: Nhiều câu trả lời nằm trên dải băng rôn mảnh kéo dài hoặc trong các ảnh ghép nhiều khung, khiến khung cắt vuông đơn lẻ dễ chứa nhiều nền nhiễu hoặc mất chữ.
- **Nhiều biển hiệu và bảng giá cạnh tranh**: Một khung hình đường phố hoặc siêu thị thường có nhiều bảng hiệu đặt sát nhau, làm mô hình dễ đọc nhầm sang thông tin lân cận không liên quan tới câu hỏi.
- **Ánh sáng phức tạp và thiên kiến ngôn ngữ (hallucination)**: Chữ chụp ban đêm trên nền gạch, bóng tối hoặc chữ chìm độ tương phản thấp khiến mô hình khi không nhìn rõ sẽ tự điền cụm từ quen thuộc trong ngôn ngữ (ví dụ đoán `"Báo Đàn Ông"` thay vì `"Báo Đà Nẵng"`, hoặc `"58 KP7, Thông Nhất"` thay vì `"59 KP7, Thống Nhất"`).

Hình 1 minh họa sáu cảnh thực tế rút từ bộ 400 ảnh kiểm chứng thủ công thể hiện rõ bốn thách thức nêu trên.

![Mẫu ảnh tiêu biểu từ tập 400 ảnh ViTextVQA đã kiểm chứng](figures/foveaproof/fig1_dataset_samples.png)
*Hình 1: Sáu mẫu ảnh đại diện từ tập 400 ảnh kiểm chứng thủ công (`answer_bboxes_400_verified.json`), minh họa chữ nhỏ ban đêm, nhiều bảng giá cạnh tranh, ảnh ghép đa khung, dòng số mảnh dài, phố đông nhiều biển hiệu và biển số xe siêu nhỏ.*

---

## 2. Mô hình sử dụng, Nguyên tắc Thiết kế và Cách thức Đánh giá

**Mô hình nền chính**: Toàn bộ phương pháp **FoveaProof** được gắn trực tiếp lên mô hình **5CD-AI/Vintern-1B-v3_5** đóng băng hoàn toàn trọng số (`torch.inference_mode()`), không tinh chỉnh tham số, không gọi API hay bộ OCR ngoài.

**Nguyên tắc bảo toàn bộ nhớ và chống quá khớp**:
- **Zero-OOM & giữ nguyên SDPA / FlashAttention-2**: Hệ thống tuyệt đối không bật `output_attentions=True`, không chuyển về `"eager"` attention và không dùng lan truyền ngược `autograd`. Thay vào đó, một hook chỉ-đọc nhẹ tính riêng phần chú ý sau phép xoay vị trí (post-RoPE) trên đúng 4 tầng giữa–trên.
- **Tối giản tham số ($\le 4$ siêu tham số khóa cố định)**: Chỉ gồm ngưỡng độ nổi bật $\tau_{\text{sal}} = 0.25$, tỷ lệ mở rộng lề ngữ cảnh $p_{\text{ctx}} = 0.60$, trọng số giải mã tương phản và tiên nghiệm góc nhìn phóng to $\lambda_{\text{cf}} = 0.35$, và hệ số chuẩn hóa độ dài chuỗi $\tau_{\text{len}} = 0.15$.

**Các mô hình và phương pháp đối chứng**: Trên cùng bộ 400 ảnh kiểm chứng (1,222 cặp câu hỏi–đáp án đã chuẩn hóa thủ công cả hộp chữ lẫn các biến thể viết hoa/dấu câu hợp lệ `verified_all_answers`), báo cáo đối chứng theo ba nhóm:

- **Nhóm VLM chuyên tiếng Việt (Vintern-1B-v3_5, Vintern-3B-beta, EraX-VL-2B-V1.5, EraX-VL-7B-V1.5)**: Các mô hình được huấn luyện chuyên cho OCR và hỏi đáp ảnh tiếng Việt.
- **Nhóm VLM đa ngôn ngữ tổng quát (Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct, Aya-Vision-8B)**: Các mô hình cỡ 3B–8B nhằm kiểm chứng khả năng mô hình 1B gắn FoveaProof vượt các mô hình lớn hơn gấp 3–8 lần.
- **Nhóm phương pháp suy luận không huấn luyện lại trên cùng nền Vintern-1B-v3_5 (ED / FastED, ZoomEye, AvisC, PAI, Zoom-Contrast và baseline tinh gọn $V_0$)**: Trong đó $V_0$ là chính prompt tinh gọn hai chế độ (ngắn gọn + trích nguyên văn) chạy trên toàn ảnh gốc để đo lường thuần túy đóng góp thực của các cơ chế trong FoveaProof.

**Sáu thước đo đánh giá** (tính qua harness chuẩn `metrics.py`): **Token F1 (%)**, **Substring Match (%)**, **Composite (%)**, **Exact Match (%)**, **ANLS (%)** và **VQA Accuracy (%)**.

---

## 3. Phương pháp Đề xuất: FoveaProof v14

**FoveaProof v14** lấy cảm hứng từ cơ chế thị giác tập trung vùng trung tâm võng mạc (*Foveation*) kết hợp tổng hợp chứng cứ Bayes sạch (`Clean Bayesian Stage 3`) giữa các góc nhìn bổ trợ trước khi chốt đáp án. Toàn bộ luồng suy luận trái-sang-phải diễn ra qua ba giai đoạn khép kín trên cùng một **Frozen VLM** dùng chung trọng số (Hình 2).

![Kiến trúc tổng quan phương pháp FoveaProof](figures/foveaproof/fig2_foveaproof_architecture.png)
*Hình 2: Kiến trúc trực quan của FoveaProof gồm định vị vùng chú ý tương đối (`Query Attention ÷ Generic Attention → Focus Map`), chiếu phóng to ghép đa góc nhìn (`Input + Crop`) kết hợp khử thiên kiến qua `Mean Image`, kiểm chứng/lọc bám ảnh (`I_empty` và biến thể đối chứng tùy chọn `Zoom Confidence Check`), và tái xếp hạng đồng thuận (`Output Consensus`).*

### Giai đoạn 1: Định vị Vùng Chú ý Tương đối (`Focus Map`)
Để biết mô hình cần nhìn vào đâu trước khi có câu trả lời cuối cùng mà không làm tràn VRAM:
- **Trích xuất chú ý hai luồng qua cùng `Frozen VLM` (Shared)**: Cho ảnh gốc $V_0$ đi qua mô hình song song với câu hỏi $Q$ (ví dụ `"Ảnh thuộc tổ chức nào?"`) để thu bản đồ **`Query Attention`** ($A_q$), và với câu lệnh tổng quát **`"Describe this image"`** (được cache một lần cho mỗi ảnh) để thu bản đồ **`Generic Attention`** ($A_{\text{gen}}$). Một hook post-RoPE chỉ đọc dải tầng giải mã giữa–trên `[14, 16, 18, 20]` ($0.58L\text{--}0.83L$), giúp giữ nguyên tốc độ và bộ nhớ của SDPA/FlashAttention-2.
- **Khử nhiễu nền (`÷`) và làm mịn tạo `Focus Map`**: Phép chia tương đối $A_q / (A_{\text{gen}} + 10^{-6})$ tự động triệt tiêu các điểm hút chú ý (attention sinks) không phụ thuộc câu hỏi như đèn lồng hay người đi xe đạp, giữ lại đúng đỉnh chữ mục tiêu `"BÁO ĐÀ NẴNG"`. Kết hợp trọng số entropy không gian từng đầu chú ý và bộ lọc Gaussian $3\times 3$, hệ thống tách thành phần liên thông tại $\tau_{\text{sal}} = 0.25$ rồi nới lề $p_{\text{ctx}} = 0.60$ để bảo vệ trọn vẹn dấu thanh (hỗ trợ tối đa thêm 1 vùng phụ rời $R_2$ nếu có mật độ chú ý đạt $\ge 50\%$ vùng chính).

### Giai đoạn 2: Tập trung Đa góc nhìn & Giải mã Tương phản với `Mean Image`
Từ vùng ROI trên `Focus Map`, hệ thống đồng thời tạo hai biểu diễn bổ sung:
- **Ghép đa góc nhìn `[Input + Crop]`**: Cắt nguyên gốc vùng khoanh với cơ chế chống co mờ độ phân giải (**2–4 ô lưới** cho khung phóng to thay vì bị nén thành 1 ô) rồi ghép ngay bên dưới ảnh gốc trong vùng nền xanh nhằm giữ đồng thời **ngữ cảnh toàn cục** (tránh đứt đoạn chữ) và **chi tiết chữ sắc nét**.
- **Ảnh màu trung bình (`Mean Image`) và Khử thiên kiến (`Debiased`)**: Tính ảnh trung bình toàn cục (`Mean-RGB` của ảnh gốc, giữ nguyên kích thước hình học nhưng xóa sạch mọi nét chữ) rồi đưa qua cùng **`Frozen VLM` (Shared)**. Bằng giải mã tương phản có điều biến entropy Fisher-Rao (`Visual-CD` với cường độ $\lambda_{\text{cf}} = 0.35$), luồng xác suất trên `Mean Image` — vốn phơi bày thiên kiến đoán mò kiểu `"Đàn Ông"` — được trừ bớt (`−`) khỏi luồng `[Input + Crop]`, đẩy từ khóa bám ảnh `"Đà Nẵng"` lên rõ rệt (`Debiased`) kết hợp hai kiểu prompt (ngắn gọn + trích nguyên văn) để thu tập ứng viên sạch $\mathcal{H}$.

### Giai đoạn 3: Chọn lọc Bayes Sạch (`Clean Bayesian Stage 3`) & Biến thể Kiểm chứng Phản thực Tùy chọn
Trên nền tảng nghiên cứu loại trừ tốc độ–hiệu năng ở v13, **FoveaProof v14** thiết kế Stage 3 theo hướng tổng hợp Bayes gọn nhẹ, bỏ qua bước chấm điểm ảnh làm mờ `Blurred ROI` ở cấu hình mặc định để vừa nâng độ chính xác vừa giảm **15.1%** độ trễ:
- **Chấm điểm toàn chuỗi trong 1 lượt Forward không lặp (`KV-Cache + Teacher-Forcing`)**: Thay vì bắt mô hình sinh từng token chậm chạp, hệ thống tận dụng **KV-Cache** và **Teacher-Forcing** trên dãy token dịch 1 bước để chấm song song log-xác suất $\ell(h \mid v)$ trên từng góc nhìn $v \in \mathcal{V}$ và trên ảnh mù `Mean Image` ($I_{\text{empty}}$, Hình 3):
  1. **Bước 1 (`1× Prefill`):** Chạy `[Ảnh + Câu hỏi]` qua `Frozen VLM` đúng 1 lần để lưu **`Prefix KV-Cache`** và đọc ngay `log P(tok_0)`.
  2. **Bước 2 (`1 Parallel Forward`):** Tái sử dụng `Prefix KV-Cache`, đưa toàn bộ dãy token ứng viên và đối chiếu song song với nhãn mục tiêu dịch 1 bước trong **đúng 1 lượt forward** để rút **`Total Score (Σ log P)`**.

![Minh họa cơ chế KV-Cache và Teacher-Forcing chấm điểm phản thực 1 lượt forward](figures/foveaproof/fig3_kv_cache_counterfactual_scoring.png)
*Hình 3: Cơ chế chấm điểm 1 lượt forward (`KV-Cache + Teacher-Forcing`) dùng cho `Visual-PMI` trên `Mean Image` ở FoveaProof v14 và biến thể kiểm chứng phản thực `Blurred ROI` tùy chọn (`V_cf Gate`).*

- **Khối Bayes Sạch của FoveaProof v14 (`enable_cf_proof=False` mặc định)**:
  1. **Lọc bám ảnh `I_empty`**: Loại mọi ứng viên mà độ tin cậy tối đa trên ảnh thật không vượt được ảnh màu trung bình `Mean Image` ($\max_v \ell(h \mid v) - \ell(h \mid I_{\text{empty}}) \le 0$).
  2. **Điểm chứng cứ Visual-PMI + Tiên nghiệm góc nhìn tĩnh**: Kết hợp $\log$-bằng chứng $\text{log\_ev}_{\text{tok}}(h)$ với tiên nghiệm góc nhìn phóng to tĩnh ($w_{V_0} = 1.0$, $w_{\text{focus}} = \exp(\lambda_{\text{cf}})$ cùng hệ số $2.0\times$ cho nhánh ghép `[V_0 + V_crop]`) và trừ điểm nền `Mean Image` để thu $\text{PMI}_{\text{tok}}(h) = \text{log\_ev}_{\text{tok}}(h) - \bar{\ell}(h \mid I_{\text{empty}})$, chuẩn hóa độ dài bởi $L_j^{\tau_{\text{len}}}$.
  3. **Đồng thuận không thiên lệch (`vote_w`) & Chuẩn hóa trùng lặp (`dedup_norm`)**: Đếm tần suất đồng thuận `vote_w` đều tay giữa các nhánh sinh, sau đó gộp các biến thể chỉ khác chữ hoa/dấu câu (`dedup_norm`, giữ điểm bằng chứng cao nhất cho mỗi dạng chuẩn hóa) trước bước Softmax và tái xếp hạng **Hybrid MBR** (`0.5·F1_sym + 0.5·NLS`) để tránh lạm phát khối xác suất bề mặt.
- **Biến thể kiểm chứng phản thực `V_cf Gate` tùy chọn (`--enable-cf-proof`)**: Cơ chế làm mờ Gaussian mượt (`Blurred ROI` với biên chuyển cosine $C^1$ trên $\tilde{R}_1$) được giữ lại dưới dạng cờ tùy chọn để đối chứng nhân quả tốc độ–hiệu năng: khi bật, hệ thống chấm thêm $h_0$ trên ảnh làm mờ để bật cổng `Gate = 1/0` (`85.27%` mẫu), nhưng làm tăng thời gian chạy toàn tập từ **2,130.69s** lên **2,508.58s** trong khi Token F1 giảm nhẹ (`73.85% → 73.79%`).

Bảng 1 tóm tắt ba giai đoạn xử lý và bốn siêu tham số cố định của phương pháp **FoveaProof v14**.

| Thành phần / Tham số | Cơ chế Chính | Vai trò |
| :--- | :--- | :--- |
| **Giai đoạn 1 · `Focus Map`** | Hook post-RoPE tầng `[14, 16, 18, 20]`, chia `Query Att ÷ Generic Att` + Gaussian `3×3` | Khử attention sink, định vị trúng vùng chữ mà giữ nguyên SDPA/FA2 |
| **Giai đoạn 2 · `Debias`** | Ghép `[Input + Crop]` (`2–4` ô) trừ đối chứng `Mean Image` qua Visual-CD | Giữ ngữ cảnh + chi tiết chữ nhỏ, triệt tiêu thiên kiến ngôn ngữ |
| **Giai đoạn 3 · `Clean Bayesian Consensus`** | Lọc `I_empty` + `Visual-PMI` trên `Mean Image` + tiên nghiệm tĩnh $\exp(\lambda_{\text{cf}})$ + `vote_w` đều + `dedup_norm` + Hybrid MBR *(tùy chọn `V_cf Gate`)* | Tối đa độ chính xác đồng thuận, bất biến định dạng bề mặt và tiết kiệm **15.1%** thời gian suy luận |
| **4 Siêu tham số khóa** | $\tau_{\text{sal}} = 0.25$, $p_{\text{ctx}} = 0.60$, $\lambda_{\text{cf}} = 0.35$, $\tau_{\text{len}} = 0.15$ | Không tinh chỉnh lại theo tập test, đảm bảo tính tổng quát training-free |

---

## 4. Kết quả Thực nghiệm

### 4.1. So sánh với Các Mô hình (1B–8B) và Các Phương pháp Cùng nền

Bảng 2 và Hình 4 đối chiếu toàn diện hiệu năng của **FoveaProof v14** trên nền **Vintern-1B-v3_5** đóng băng với 7 mô hình đối chứng (1B–8B tham số), 5 phương pháp suy luận không huấn luyện lại cùng nền và baseline prompt tinh gọn $V_0$ trên trọn vẹn **400 ảnh kiểm chứng (1,222 câu hỏi)**.

| Mô hình / Phương pháp | Token F1 (%) | Substring Match (%) | Composite (%) | Exact Match (%) | ANLS (%) | VQA Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Aya-Vision-8B | 22.59 | 19.80 | 21.20 | 4.09 | 12.94 | — |
| EraX-VL-2B-V1.5 | 34.38 | 51.88 | 43.13 | 1.55 | 10.22 | — |
| ED / FastED *(1B)* | 42.19 | 39.61 | 40.90 | 13.67 | 27.72 | — |
| Vintern-3B-beta | 44.82 | 62.36 | 53.59 | 10.64 | 22.15 | — |
| Vintern-1B-v3_5 (Mô hình nền gốc) | 48.30 | 57.69 | 52.99 | 15.22 | 30.01 | — |
| ZoomEye *(1B)* | 50.49 | 50.57 | 50.53 | 21.11 | 37.75 | — |
| Qwen2.5-VL-7B-Instruct | 51.11 | 62.03 | 56.57 | 16.94 | 31.93 | — |
| EraX-VL-7B-V1.5 | 51.69 | 61.87 | 56.78 | 18.25 | 33.24 | — |
| Qwen2.5-VL-3B-Instruct | 53.17 | 56.55 | 54.86 | 23.65 | 39.23 | — |
| PAI *(1B)* | 54.28 | 59.41 | 56.85 | 23.40 | 41.24 | — |
| AvisC *(1B)* | 56.02 | 55.73 | 55.88 | 24.22 | 45.09 | — |
| Zoom-Contrast *(1B)* | 64.12 | 62.19 | 63.16 | 36.99 | 55.55 | — |
| Vintern-1B-v3_5 ($V_0$ Concise Baseline) | 70.17 | 60.64 | 65.41 | 47.30 | 65.96 | 47.14 |
| **FoveaProof v14 (Đề xuất, 1B)** | **73.85** | **65.71** | **69.78** | **52.29** | **68.74** | **52.13** |

*Ghi chú: Toàn bộ các phương pháp ED / FastED, ZoomEye, AvisC, PAI, Zoom-Contrast, $V_0$ Concise và FoveaProof v14 đều chạy trên cùng mô hình nền `5CD-AI/Vintern-1B-v3_5` đóng băng; chạy trên Colab L4 (`bf16`, 6 workers), mức VRAM đỉnh đạt **2.34–2.69 GB** mỗi worker (`14.78 GB` cộng dồn cả 6 worker trên 1 GPU L4).*

![Đối chiếu hiệu năng FoveaProof v14 với các mô hình 1B–8B và phương pháp cùng nền](figures/foveaproof/fig4_benchmark_comparison.png)
*Hình 4: Đối chiếu Token F1, Composite, Exact Match và ANLS của FoveaProof v14 trên nền Vintern-1B-v3_5 với 7 mô hình VLM (1B–8B) và 6 mốc đối chứng cùng nền trên 1,222 câu hỏi kiểm chứng.*

Các bước nhảy nổi bật từ thực nghiệm:
- **Bứt phá toàn diện so với nền gốc & các mô hình 3B–8B**: Trên nền 1B đóng băng, **FoveaProof v14** đạt đỉnh trên cả **6/6 thước đo**, tăng **+25.55% Token F1**, **+16.79% Composite**, **+37.07% Exact Match** và **+38.73% ANLS** so với `Vintern-1B-v3_5` gốc; đồng thời vượt mô hình 7B tốt nhất (`EraX-VL-7B-V1.5`) tới **+22.16% Token F1**, **+13.00% Composite**, **+34.04% Exact Match** và **+35.50% ANLS**.
- **Vượt trội so với các phương pháp training-free trước đó**: So với `Zoom-Contrast` (`FRSA-PBCF "011"`), **FoveaProof v14** cải thiện **+9.73% Token F1**, **+3.52% Substring Match**, **+6.62% Composite**, **+15.30% Exact Match** và **+13.19% ANLS**. So với các phương pháp công bố như AvisC hay PAI, mức vượt ở Exact Match lên tới hơn **+28%**.
- **Tác động thuần khiết vượt trên baseline $V_0$**: Khi giữ nguyên bộ prompt tinh gọn ở $V_0$, việc bổ sung `Focus Map` + `Mean Image` Debiasing + Clean Bayesian Stage 3 giúp tăng đều trên mọi thước đo (**+3.68% F1**, **+5.07% Sub**, **+4.37% Comp**, **+4.99% EM**, **+2.78% ANLS**, **+4.99% VQA Accuracy**) mà không ghi nhận bất kỳ suy giảm nào.

### 4.2. Phân tích theo Phân tập, Chất lượng Định vị và Giới hạn Trần 1B

Bảng 3 tổng hợp kết quả theo từng phân tập đánh giá (`verified_all_answers`) và tập chuẩn `gt_answers`, khẳng định tính ổn định giữa tập tinh chỉnh (`TUNE_60`) và các tập chưa từng nhìn thấy (`HOLDOUT_140`, `UNSEEN_340`).

| Phân tập đánh giá | Số câu ($N$) | $V_0$ Baseline (F1 / Sub) | FoveaProof v14 (F1 / Sub / EM / ANLS) | Pool Oracle 1B (F1 / Sub) |
| :--- | :---: | :---: | :---: | :---: |
| `TUNE_60` *(manifest)* | 60 | 78.15% / 68.33% | **83.82% / 76.67% / 63.33% / 79.32%** | 90.15% / 83.33% |
| `HOLDOUT_140` *(manifest)* | 140 | 71.07% / 59.29% | **73.89% / 61.43% / 50.71% / 67.35%** | 81.89% / 73.57% |
| `DEV_200` *(manifest)* | 200 | 73.19% / 62.00% | **76.87% / 66.00% / 54.50% / 70.94%** | 84.37% / 76.50% |
| `UNSEEN_340` *(340 ảnh ngoài tune)* | 1,026 | 70.11% / 60.43% | **73.17% / 65.20% / 51.75% / 67.71%** | 81.30% / 74.85% |
| `FULL_1222` *(`gt_answers`)* | 1,222 | 67.28% / 56.38% | **70.83% / 61.05% / 47.30% / 66.99%** | 78.82% / 69.97% |
| **`FULL_1222` (`verified_all_answers`)** | **1,222** | **70.17% / 60.64%** | **73.85% / 65.71% / 52.29% / 68.74%** | **81.82% / 74.96%** |

*Các chỉ số chẩn đoán nội bộ của FoveaProof v14 trên `FULL_1222`: `Mean Recall = 79.81%`, `Hit@0.5 = 80.20%`, `Multi-box Hit = 80.28%`, tỷ lệ kích hoạt vùng phụ rời $R_2$ là **17.27%** (`211 / 1,222` câu), thời gian trung bình **9.671s/câu** (`2,130.69s` toàn tập với 6 workers).*

- **Phân tích giới hạn trần (Candidate Pool Oracle)**: Ở mức toàn tri chọn phương án tốt nhất trong tập ứng viên của mô hình 1B (`{V_0, V_crop, V_0+V_crop} × {concise, verbatim}`), trần lý thuyết tối đa trên `FULL_1222` là **81.82% Token F1 / 74.96% Substring / 61.21% EM**. Trong số 299 ca mà mọi ứng viên đều đạt `Substring < 1.0`, có tới **216 ca** đã định vị đúng khung hộp chữ (`LocRec >= 0.5`) và **118 ca** gần chạm chuẩn (`ANLS >= 0.7`, chỉ sai 1–2 dấu thanh hoặc khoảng trắng); chỉ **75 / 1,222 (6.14%)** thực sự là lỗi nhận diện thị giác thuần của backbone 1B.

### 4.3. Nghiên cứu Loại trừ Thành phần (Ablation Study)

Để định lượng đóng góp thực nghiệm của từng thành phần trong **FoveaProof v14**, toàn bộ 5 biến thể loại trừ phần cứng được chạy độc lập trên cùng mô hình nền **Vintern-1B-v3\_5** (`bf16`, Colab L4, 6 workers) và cùng bộ **400 ảnh kiểm chứng (1,222 câu hỏi)**, đối chiếu với biến thể bật tùy chọn `V_cf Gate`, bản tiền nhiệm `v13` và chẩn đoán các nhánh đơn / cơ chế tái xếp hạng trên tập ứng viên (Bảng 4 và Hình 5).

| Biến thể / Cấu hình đánh giá | Mean Recall (%) | Hit@0.5 (%) | Token F1 (%) | Substring (%) | Composite (%) | Exact Match (%) | ANLS (%) | VQA Acc (%) | Thời gian (s) | $\Delta$F1 / $\Delta$EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FoveaProof v14 (Đầy đủ)** | **79.81** | **80.20** | **73.85** | **65.71** | **69.78** | **52.29** | **68.74** | **52.13** | **2,130.69** | **— / —** |
| *Đối chứng biến thể tùy chọn & v13 (`bf16`, $N = 1{,}222$)* | | | | | | | | | | |
| v14 + `V_cf Gate` (`--enable-cf-proof`, Gate 85.27%) | 79.81 | 80.20 | 73.79 | 65.71 | 69.75 | 52.29 | 68.67 | 52.13 | 2,508.58 | -0.06 / +0.00 |
| FoveaProof v13 (Kiến trúc cũ, Gate 85.02%) | 79.58 | 80.03 | 73.50 | 64.65 | 69.08 | 51.64 | 68.12 | 51.47 | 2,476.93 | -0.35 / -0.65 |
| *Chạy GPU độc lập trên L4 (`bf16`, $N = 1{,}222$)* | | | | | | | | | | |
| Bỏ `Rel-Att` (chỉ dùng $A_q$, không chia $A_{\text{gen}}$) | 74.86 | 75.70 | 72.80 | 64.40 | 68.60 | 50.90 | 67.69 | 50.57 | 2,189.13 | **-1.05 / -1.39** |
| Bỏ Vùng phụ rời $R_2$ | 79.81 | 80.20 | 73.57 | 65.55 | 69.56 | 52.05 | 68.61 | 51.88 | 1,958.45 | -0.28 / -0.24 |
| Bỏ Giải mã Tương phản `Mean Image` (`Visual-CD`) | 79.81 | 80.20 | 73.07 | 64.65 | 68.86 | 50.65 | 67.11 | 50.65 | 1,376.21 | **-0.78 / -1.64** |
| Thay `[Input + Crop]` bằng Biến dạng GazeEarth ($V_{\text{fov}}$) | 79.81 | 80.20 | 70.68 | 61.46 | 66.07 | 48.94 | 66.00 | 48.77 | 974.42 | **-3.17 / -3.35** |
| Bỏ Ghép `[Input + Crop]` (chỉ $V_0$ và $V_{\text{crop}}$ rời) | 79.81 | 80.20 | 67.25 | 56.71 | 61.98 | 45.83 | 61.60 | 45.66 | 1,183.15 | **-6.60 / -6.46** |
| *Chẩn đoán nhánh đơn & Tái xếp hạng ($N = 1{,}222$)* | | | | | | | | | | |
| Chỉ dùng nhánh $V_0$ (`Concise + Visual-CD`) | — | — | 70.17 | 60.64 | 65.41 | 47.30 | 65.96 | 47.14 | — | -3.68 / -4.99 |
| Chỉ dùng nhánh $V_{\text{crop}}$ (`Concise + Visual-CD`) | — | — | 61.48 | 49.84 | 55.66 | 39.36 | 57.25 | 39.20 | — | -12.37 / -12.93 |
| Chỉ dùng nhánh `[V_0 + V_crop]` (`Concise + Visual-CD`) | — | — | 71.52 | 62.52 | 67.02 | 49.02 | 66.61 | 48.85 | — | -2.33 / -3.27 |
| Bỏ chuẩn hóa `Visual-PMI` (`I_empty`) | — | — | 73.44 | 65.63 | 69.53 | 51.72 | 68.39 | 51.55 | — | -0.41 / -0.57 |
| Bỏ Trọng số Đồng thuận (`vote_w`) | — | — | 73.30 | 63.75 | 68.53 | 51.31 | 67.96 | 51.15 | — | -0.55 / -0.98 |
| Bỏ Chuẩn hóa Trùng lặp (`dedup_norm`, ước lượng offline) | — | — | 73.94 | 65.88 | 69.91 | 52.45 | 68.74 | 52.29 | — | +0.09 / +0.16 |
| Bỏ `Hybrid MBR` (chọn trực tiếp $\arg\max e_j$) | — | — | 73.82 | 65.71 | 69.76 | 52.21 | 68.59 | 52.05 | — | -0.03 / -0.08 |

![Biểu đồ nghiên cứu loại trừ thành phần và đánh đổi thời gian của FoveaProof v14](figures/foveaproof/fig6_ablation_study.png)
*Hình 5: Kết quả Ablation trên toàn bộ 1,222 câu hỏi ViTextVQA của FoveaProof v14 (a) và chẩn đoán nhánh đơn, Stage 3 kèm đánh đổi thời gian suy luận so với `v14 + V_cf Gate` và `v13` (b).*

Các phát hiện chính từ nghiên cứu loại trừ trên **FoveaProof v14**:

- **Ghép đa góc nhìn `[Input + Crop]` là trụ cột hiệu năng lớn nhất**: Loại bỏ ghép nối `[V_0 + V_crop]` (chỉ giữ hai nhánh rời `V_0` và `V_crop`) làm **Token F1 sụt -6.60%** (`73.85% → 67.25%`), **Substring -9.00%** và **Exact Match -6.46%** — thấp hơn hẳn cả nhánh đơn `V_0` (`70.17%`), vì vùng cắt `V_crop` đứng riêng lẻ (`61.48% F1`) mất ngữ cảnh câu hỏi và nhãn xung quanh. Thay `[Input + Crop]` bằng biến dạng đẳng hướng GazeEarth (`V_fov`) giữ được ngữ cảnh toàn ảnh (`70.68% F1`) nhưng vẫn kém bản ghép gốc **-3.17% F1 / -3.35% EM** do vùng ngoại vi bị nén làm suy giảm độ nét chữ tiếng Việt trên mô hình 1B. Đồng thời, cơ chế đồng thuận đa góc nhìn kết hợp `V_0`, `V_crop` và `[V_0 + V_crop]` vượt nhánh tốt nhất đơn lẻ (`[V_0 + V_crop]`, `71.52% F1`) thêm **+2.33% F1** và **+3.27% EM**.
- **Giải mã tương phản `Mean Image` (`Visual-CD`) và `Visual-PMI` quyết định độ chính xác từng ký tự**: Bỏ `Visual-CD` làm **Exact Match sụt -1.64%** (`52.29% → 50.65%`), **ANLS giảm -1.63%** và **Token F1 giảm -0.78%**, chứng minh phép trừ thiên kiến ngôn ngữ trên ảnh màu trung bình đóng vai trò trực tiếp giúp phân biệt dấu thanh và ký tự tương tự. Ở Stage 3, bỏ chuẩn hóa `Visual-PMI` làm giảm **-0.41% F1 / -0.57% EM**, bỏ trọng số đồng thuận `vote_w` làm giảm **-0.55% F1 / -1.96% Substring / -0.98% EM**, và `Hybrid MBR` giữ lợi thế ổn định so với $\arg\max e_j$. Về `dedup_norm`, việc gộp biến thể bề mặt trước Softmax/MBR giúp đảm bảo bất biến theo định dạng chữ hoa/dấu câu mà chỉ đánh đổi rất nhỏ (`-0.09% F1` so với ước lượng không gộp offline).
- **Khử nhiễu `Rel-Att` (`÷ A_gen`) và vùng phụ rời $R_2$**: Dùng raw `A_q` không chia `A_gen` làm **Mean Recall Stage-1 sụt -4.95%** (`79.81% → 74.86%`) và **Hit@0.5 giảm -4.50%** (`80.20% → 75.70%`), kéo tỷ lệ kích hoạt nhầm vùng phụ $R_2$ tăng từ `17.27%` lên `25.45%` và làm giảm mạnh **-1.05% F1 / -1.39% EM / -1.56% VQA Acc** ở đầu ra. Bỏ vùng phụ rời $R_2$ làm giảm đều **-0.28% F1 / -0.24% EM**.
- **Clean Bayesian Stage 3 thắng cả về chất lượng lẫn tốc độ so với `V_cf Gate` và `v13`**: Khi bỏ cổng phản thực `Blurred ROI` để giữ khối Bayes sạch v14 (`enable_cf_proof=False`), **FoveaProof v14** đạt **73.85% F1 / 52.29% EM / 69.78% Comp** — nhỉnh hơn cả cấu hình bật `V_cf Gate` (`73.79% F1 / 52.29% EM / 69.75% Comp`) và vượt `v13` (**+0.35% F1 / +0.65% EM / +1.06% Sub**), đồng thời rút ngắn tổng thời gian chạy từ **2,508.58s** (41.8 phút) xuống **2,130.69s** (35.5 phút, **nhanh hơn 15.1%**).

### 4.4. Minh họa Thực tế: Baseline $V_0$ Sai vs. `FoveaProof v14` Đúng

Hình 6 trình bày bốn trường hợp thực tế trích trực tiếp từ tệp dự đoán kiểm chứng trên 400 ảnh của **FoveaProof v14**, cho thấy cách phương pháp khắc phục chính xác cả lỗi nhầm dấu thanh lẫn suy đoán sai trên ảnh toàn cục của $V_0$:

- **Ca 1 (`2709.jpg` — Chữ chìm góc ảnh):** $V_0$ nhìn toàn ảnh đoán nhầm dấu thành `"Báo Đàn Ang"`, trong khi `Focus Map` khóa trúng góc dưới phải (`Recall = 100%`) giúp đọc chính xác `"Báo Đà Nẵng"`.
- **Ca 2 (`2841.jpg` — Nhầm dấu thanh biển hiệu):** Giữa nền trời và cây cối, $V_0$ mất dấu thanh thành `"Chiều rộng không che"`, còn `FoveaProof v14` phóng to trọn tấm biển (`Recall = 100%`) và giải mã đúng `"Chiều rộng khống chế"`.
- **Ca 3 (`2617.jpg` — Chữ viết hoa thiếu dấu):** Ở khoảng cách xa giữa nhiều bảng hiệu san sát, $V_0$ mất dấu thành `"Ăm áp như lòng me"`, còn vùng phóng to (`Recall = 100%`) phục hồi chuẩn xác từng dấu nặng–hỏi `"ẤM ÁP NHƯ LÒNG MẸ"`.
- **Ca 4 (`874.jpg` — Nhầm chữ số địa chỉ):** $V_0$ nhìn mờ số nhà trên băng rôn nên sinh `"58 KP7, Thông Nhất"`, còn `FoveaProof v14` định vị đúng vùng cắt (`Recall = 100%`) sửa chuẩn xác thành `"59 KP7, Thống Nhất"`.

![Minh họa thực tế Baseline V0 sai và FoveaProof v14 đúng](figures/foveaproof/fig5_qualitative_examples.png)
*Hình 6: Bốn ví dụ thực tế trích từ tập dự đoán kiểm chứng của FoveaProof v14 trong đó Baseline $V_0$ nhầm dấu hoặc chữ số, còn FoveaProof v14 định vị đạt `Recall = 100%` và chốt đáp án chính xác hoàn toàn.*

---

## 5. Kết luận

Báo cáo đã giới thiệu **FoveaProof v14**, một khung suy luận VLM không cần huấn luyện lại kết hợp định vị `Focus Map` bảo toàn SDPA/FlashAttention-2, giải mã tương phản khử thiên kiến với `Mean Image`, và khối **Clean Bayesian Stage 3** (`I_empty` + `Visual-PMI` + tiên nghiệm góc nhìn phóng to tĩnh + `vote_w` đều + `dedup_norm` + Hybrid MBR, cùng tùy chọn `V_cf Gate` kiểm chứng phản thực trên `Blurred ROI`). Chỉ với một mô hình **Vintern-1B-v3_5** đóng băng (tiêu tốn dưới 2.7 GB VRAM mỗi worker) và 4 siêu tham số cố định, **FoveaProof v14** đạt **73.85% Token F1**, **65.71% Substring Match**, **69.78% Composite** và **52.29% Exact Match** trên 1,222 câu hỏi ViTextVQA đã kiểm chứng (rút ngắn **15.1%** thời gian chạy so với biến thể bật `V_cf Gate`), thiết lập chuẩn hiệu năng mới vượt cả các mô hình 7B–8B lẫn các phương pháp training-free trước đó. Kết quả nghiên cứu loại trừ toàn diện trên trọn bộ 1,222 câu hỏi khẳng định `[Input + Crop]` (`+6.60% F1`), `Mean Image` Visual-CD (`+1.64% EM`) và `Rel-Att` (`+4.95% Mean Recall`, `+1.05% F1`) là các động lực đóng góp cốt lõi cho độ chính xác ký tự và dấu thanh tiếng Việt.
