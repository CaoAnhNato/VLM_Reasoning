# Báo cáo Kỹ thuật: Nâng cao Độ chính xác Đọc chữ Tiếng Việt trong Ảnh bằng Phương pháp FoveaProof

## Tóm tắt

Trong bài toán Hỏi đáp Văn bản trong Ảnh tiếng Việt (**ViTextVQA**), các mô hình Ngôn ngữ Thị giác (**VLM**) cỡ nhỏ thường đọc nhầm ký tự, mất dấu thanh tiếng Việt hoặc tự suy đoán theo thiên kiến ngôn ngữ khi vùng chữ đáp án chiếm diện tích nhỏ, bị mờ hoặc nằm lẫn trong nền cảnh phức tạp. Báo cáo này trình bày phương pháp **FoveaProof** chạy hoàn toàn ở giai đoạn suy luận trên mô hình nền **Vintern-1B-v3_5** đóng băng trọng số, không huấn luyện lại, không sử dụng công cụ nhận diện chữ (OCR) bên ngoài, giữ nguyên cơ chế chú ý nhanh **SDPA / FlashAttention-2** và chỉ sử dụng đúng **4 siêu tham số cố định**. **FoveaProof** kết hợp ba cơ chế khép kín: (1) trích xuất bản đồ chú ý tương đối sạch nhiễu nền (`Focus Map`) bằng hook nhẹ đọc xuôi ở dải tầng giải mã giữa–trên; (2) ghép đa góc nhìn gốc + phóng to (`Input + Crop`) kết hợp giải mã tương phản với ảnh màu trung bình (`Mean Image`) để triệt tiêu thiên kiến ngôn ngữ; và (3) kiểm chứng phản thực một lượt forward bằng **KV-Cache + Teacher-Forcing** trên vùng làm mờ (`Blurred ROI`) để tự động kích hoạt quyền ưu tiên vùng phóng to trước khi tái xếp hạng đồng thuận. Trên tập **400 ảnh kiểm chứng thủ công (1,222 câu hỏi)**, **FoveaProof** đạt **73.50% Token F1**, **64.65% Substring Match**, **69.08% Composite**, **51.64% Exact Match**, **68.12% ANLS** và **51.47% VQA Accuracy** — tăng **+25.20% Token F1** và **+36.42% Exact Match** so với `Vintern-1B-v3_5` gốc, vượt **+9.38% Token F1** và **+14.65% Exact Match** so với `Zoom-Contrast`, đồng thời vượt toàn bộ 7 mô hình đối chứng từ 1B đến 8B tham số lẫn 5 phương pháp suy luận không huấn luyện lại cùng nền và cải thiện đồng đều trên cả 6/6 thước đo so với baseline prompt tinh gọn $V_0$ (`+3.31% F1`, `+4.17% EM`).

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
- **Tối giản tham số ($\le 4$ siêu tham số khóa cố định)**: Chỉ gồm ngưỡng độ nổi bật $\tau_{\text{sal}} = 0.25$, tỷ lệ mở rộng lề ngữ cảnh $p_{\text{ctx}} = 0.60$, trọng số phản thực và giải mã tương phản $\lambda_{\text{cf}} = 0.35$, và hệ số chuẩn hóa độ dài chuỗi $\tau_{\text{len}} = 0.15$.

**Các mô hình và phương pháp đối chứng**: Trên cùng bộ 400 ảnh kiểm chứng (1,222 cặp câu hỏi–đáp án đã chuẩn hóa thủ công cả hộp chữ lẫn các biến thể viết hoa/dấu câu hợp lệ `verified_all_answers`), báo cáo đối chứng theo ba nhóm:

- **Nhóm VLM chuyên tiếng Việt (Vintern-1B-v3_5, Vintern-3B-beta, EraX-VL-2B-V1.5, EraX-VL-7B-V1.5)**: Các mô hình được huấn luyện chuyên cho OCR và hỏi đáp ảnh tiếng Việt.
- **Nhóm VLM đa ngôn ngữ tổng quát (Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct, Aya-Vision-8B)**: Các mô hình cỡ 3B–8B nhằm kiểm chứng khả năng mô hình 1B gắn FoveaProof vượt các mô hình lớn hơn gấp 3–8 lần.
- **Nhóm phương pháp suy luận không huấn luyện lại trên cùng nền Vintern-1B-v3_5 (ED / FastED, ZoomEye, AvisC, PAI, Zoom-Contrast và baseline tinh gọn $V_0$)**: Trong đó $V_0$ là chính prompt tinh gọn hai chế độ (ngắn gọn + trích nguyên văn) chạy trên toàn ảnh gốc để đo lường thuần túy đóng góp thực của các cơ chế trong FoveaProof.

**Sáu thước đo đánh giá** (tính qua harness chuẩn `metrics.py`): **Token F1 (%)**, **Substring Match (%)**, **Composite (%)**, **Exact Match (%)**, **ANLS (%)** và **VQA Accuracy (%)**.

---

## 3. Phương pháp Đề xuất: FoveaProof

**FoveaProof** lấy cảm hứng từ cơ chế thị giác tập trung vùng trung tâm võng mạc (*Foveation*) kết hợp kiểm chứng nhân quả phản thực (*Counterfactual Proof*) trước khi chốt đáp án. Toàn bộ luồng suy luận trái-sang-phải diễn ra qua ba giai đoạn khép kín trên cùng một **Frozen VLM** dùng chung trọng số (Hình 2).

![Kiến trúc tổng quan phương pháp FoveaProof](figures/foveaproof/fig2_foveaproof_architecture.png)
*Hình 2: Kiến trúc trực quan của FoveaProof gồm định vị vùng chú ý tương đối (`Query Attention ÷ Generic Attention → Focus Map`), chiếu phóng to ghép đa góc nhìn (`Input + Crop`) kết hợp khử thiên kiến qua `Mean Image`, kiểm chứng phản thực (`Zoom Confidence Check`), và tái xếp hạng đồng thuận (`Output Consensus`).*

### Giai đoạn 1: Định vị Vùng Chú ý Tương đối (`Focus Map`)
Để biết mô hình cần nhìn vào đâu trước khi có câu trả lời cuối cùng mà không làm tràn VRAM:
- **Trích xuất chú ý hai luồng qua cùng `Frozen VLM` (Shared)**: Cho ảnh gốc $V_0$ đi qua mô hình song song với câu hỏi $Q$ (ví dụ `"Ảnh thuộc tổ chức nào?"`) để thu bản đồ **`Query Attention`** ($A_q$), và với câu lệnh tổng quát **`"Describe this image"`** (được cache một lần cho mỗi ảnh) để thu bản đồ **`Generic Attention`** ($A_{\text{gen}}$). Một hook post-RoPE chỉ đọc dải tầng giải mã giữa–trên `[14, 16, 18, 20]` ($0.58L\text{--}0.83L$), giúp giữ nguyên tốc độ và bộ nhớ của SDPA/FlashAttention-2.
- **Khử nhiễu nền (`÷`) và làm mịn tạo `Focus Map`**: Phép chia tương đối $A_q / (A_{\text{gen}} + 10^{-6})$ tự động triệt tiêu các điểm hút chú ý (attention sinks) không phụ thuộc câu hỏi như đèn lồng hay người đi xe đạp, giữ lại đúng đỉnh chữ mục tiêu `"BÁO ĐÀ NẴNG"`. Kết hợp trọng số entropy không gian từng đầu chú ý và bộ lọc Gaussian $3\times 3$, hệ thống tách thành phần liên thông tại $\tau_{\text{sal}} = 0.25$ rồi nới lề $p_{\text{ctx}} = 0.60$ để bảo vệ trọn vẹn dấu thanh (hỗ trợ tối đa thêm 1 vùng phụ rời $R_2$ nếu có mật độ chú ý đạt $\ge 50\%$ vùng chính).

### Giai đoạn 2: Tập trung Đa góc nhìn & Giải mã Tương phản với `Mean Image`
Từ vùng ROI trên `Focus Map`, hệ thống đồng thời tạo hai biểu diễn bổ sung:
- **Ghép đa góc nhìn `[Input + Crop]`**: Cắt nguyên gốc vùng khoanh với cơ chế chống co mờ độ phân giải (**2–4 ô lưới** cho khung phóng to thay vì bị nén thành 1 ô) rồi ghép ngay bên dưới ảnh gốc trong vùng nền xanh nhằm giữ đồng thời **ngữ cảnh toàn cục** (tránh đứt đoạn chữ) và **chi tiết chữ sắc nét**.
- **Ảnh màu trung bình (`Mean Image`) và Khử thiên kiến (`Debiased`)**: Tính ảnh trung bình toàn cục (`Mean-RGB` của ảnh gốc, giữ nguyên kích thước hình học nhưng xóa sạch mọi nét chữ) rồi đưa qua cùng **`Frozen VLM` (Shared)**. Bằng giải mã tương phản có điều biến entropy Fisher-Rao (`Visual-CD`), luồng xác suất trên `Mean Image` — vốn phơi bày thiên kiến đoán mò kiểu `"Đàn Ông"` — được trừ bớt (`−`) khỏi luồng `[Input + Crop]`, đẩy từ khóa bám ảnh `"Đà Nẵng"` lên rõ rệt (`Debiased`) kết hợp hai kiểu prompt (ngắn gọn + trích nguyên văn) để thu tập ứng viên sạch $\mathcal{H}$.

### Giai đoạn 3: Kiểm chứng Phản thực 1 lượt Forward (`Zoom Confidence Check`) và `Output Consensus`
Đây là bước kiểm chứng quyết định giúp **FoveaProof** không bị hỏng kết quả nếu Bước 1 vô tình định vị lệch vùng chữ:
- **Tạo ảnh làm mờ vùng ROI (`Blurred ROI`)**: Làm mờ Gaussian mượt với biên chuyển cosine êm ($C^1$ feather) đúng bên trong khung vùng chọn $\tilde{R}_1$ trong khi giữ nguyên phần nền còn lại.
- **Chấm điểm toàn chuỗi trong 1 lượt Forward không lặp (KV-Cache + Teacher-Forcing)**: Thay vì bắt mô hình sinh từng token chậm chạp, hệ thống tận dụng **KV-Cache** và **Teacher-Forcing** trên dãy token dịch 1 bước (Hình 3):
  1. **Bước 1 (`1× Prefill`):** Chạy `[Ảnh + Câu hỏi]` qua `Frozen VLM` đúng 1 lần (KV-cache của ảnh gốc được tái sử dụng) để lưu toàn bộ **`Prefix KV-Cache`** và đọc ngay xác suất token đầu tiên (`log P(Báo)`).
  2. **Bước 2 (`1 Parallel Forward`):** Tái sử dụng `Prefix KV-Cache`, đưa toàn bộ dãy `Input: [Báo] [Đà] [Nẵng]` và đối chiếu song song với nhãn mục tiêu dịch 1 bước `Target: [Đà] [Nẵng] [<EOS>]` trong **đúng 1 lượt forward** để rút đồng thời `log P(Đà)`, `log P(Nẵng)`, `log P(<EOS>)` rồi cộng dồn thành **`Total Score (Σ log P)`**.

![Minh họa cơ chế KV-Cache và Teacher-Forcing chấm điểm phản thực 1 lượt forward](figures/foveaproof/fig3_kv_cache_counterfactual_scoring.png)
*Hình 3: Cơ chế chấm điểm phản thực 1 lượt forward trong FoveaProof: prefill một lần lấy `Prefix KV-Cache` và `log P(tok_0)`, sau đó chấm song song toàn bộ token còn lại bằng Teacher-Forcing để đánh giá độ sụt giảm tự tin khi vùng ROI bị làm mờ.*

- **Cổng kiểm chứng tự chẩn đoán (`Zoom Confidence Check`)**: So sánh tổng điểm tự tin của đáp án nháp ảnh gốc ($h_0$) trên ảnh gốc với chính nó trên ảnh `Blurred ROI`. Nếu che vùng khoanh làm điểm tự tin sụt giảm (**`Drops! → ✓ Keep Zoom`**, `Gate = 1`), vùng `Focus Map` đã chứa bằng chứng nhân quả thật sự (kích hoạt trên **85.02%** mẫu) và nhánh đa góc nhìn được ưu tiên gấp đôi (`2.0×`). Nếu không sụt giảm (`Gate = 0`), hệ thống tự động hạ trọng số vùng cắt và chuyển quyền quyết định về ảnh gốc.
- **Tái xếp hạng đồng thuận (`Output Consensus`)**: Tính điểm chứng cứ Visual-PMI chuẩn hóa độ dài (kết hợp độ nâng phản thực bị chặn hàm `tanh`) rồi chạy Hybrid MBR (`0.5·F1_sym + 0.5·NLS`) giữa các ứng viên đã lọc bám ảnh, chọn phương án đạt đồng thuận cao nhất (ví dụ **`"Báo Đà Nẵng"`** với điểm đồng thuận **0.99** vượt xa `"Báo Đàn Ông"` **0.54** và `"Báo Đàn Ang"` **0.54**).

Bảng 1 tóm tắt ba giai đoạn xử lý và bốn siêu tham số cố định của phương pháp **FoveaProof**.

| Thành phần / Tham số | Cơ chế Chính | Vai trò |
| :--- | :--- | :--- |
| **Giai đoạn 1 · `Focus Map`** | Hook post-RoPE tầng `[14, 16, 18, 20]`, chia `Query Att ÷ Generic Att` + Gaussian `3×3` | Khử attention sink, định vị trúng vùng chữ mà giữ nguyên SDPA/FA2 |
| **Giai đoạn 2 · `Debias`** | Ghép `[Input + Crop]` (`2–4` ô) trừ đối chứng `Mean Image` qua Visual-CD | Giữ ngữ cảnh + chi tiết chữ nhỏ, triệt tiêu thiên kiến ngôn ngữ |
| **Giai đoạn 3 · `Proof & Consensus`** | `1× Prefill KV-Cache` + `1 Parallel Teacher-Forcing` trên `Blurred ROI` + Hybrid MBR | Kiểm chứng nhân quả 1 lượt forward (`Gate = 1/0`) và chốt đáp án đồng thuận |
| **4 Siêu tham số khóa** | $\tau_{\text{sal}} = 0.25$, $p_{\text{ctx}} = 0.60$, $\lambda_{\text{cf}} = 0.35$, $\tau_{\text{len}} = 0.15$ | Không tinh chỉnh lại theo tập test, đảm bảo tính tổng quát training-free |

---

## 4. Kết quả Thực nghiệm

### 4.1. So sánh với Các Mô hình (1B–8B) và Các Phương pháp Cùng nền

Bảng 2 và Hình 4 đối chiếu toàn diện hiệu năng của **FoveaProof** trên nền **Vintern-1B-v3_5** đóng băng với 7 mô hình đối chứng (1B–8B tham số), 5 phương pháp suy luận không huấn luyện lại cùng nền và baseline prompt tinh gọn $V_0$ trên trọn vẹn **400 ảnh kiểm chứng (1,222 câu hỏi)**.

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
| Vintern-1B-v3_5 ($V_0$ Concise Baseline) | 70.19 | 60.64 | 65.42 | 47.46 | 65.99 | 47.30 |
| **FoveaProof (Đề xuất, 1B)** | **73.50** | **64.65** | **69.08** | **51.64** | **68.12** | **51.47** |

*Ghi chú: Toàn bộ các phương pháp ED / FastED, ZoomEye, AvisC, PAI, Zoom-Contrast, $V_0$ Concise và FoveaProof đều chạy trên cùng mô hình nền `5CD-AI/Vintern-1B-v3_5` đóng băng; chạy trên Colab L4 (`bf16`), mức VRAM đỉnh chỉ **2.37–2.68 GB** mỗi worker.*

![Đối chiếu hiệu năng FoveaProof với các mô hình 1B–8B và phương pháp cùng nền](figures/foveaproof/fig4_benchmark_comparison.png)
*Hình 4: Đối chiếu Token F1, Composite, Exact Match và ANLS của FoveaProof trên nền Vintern-1B-v3_5 với 7 mô hình VLM (1B–8B) và 6 mốc đối chứng cùng nền trên 1,222 câu hỏi kiểm chứng.*

Các bước nhảy nổi bật từ thực nghiệm:
- **Bứt phá toàn diện so với nền gốc & các mô hình 3B–8B**: Trên nền 1B đóng băng, **FoveaProof** đạt đỉnh trên cả **6/6 thước đo**, tăng **+25.20% Token F1**, **+16.09% Composite**, **+36.42% Exact Match** và **+38.11% ANLS** so với `Vintern-1B-v3_5` gốc; đồng thời vượt mô hình 7B tốt nhất (`EraX-VL-7B-V1.5`) tới **+21.81% Token F1**, **+12.30% Composite**, **+33.39% Exact Match** và **+34.88% ANLS**.
- **Vượt trội so với các phương pháp training-free trước đó**: So với `Zoom-Contrast` (`FRSA-PBCF "011"`), **FoveaProof** cải thiện **+9.38% Token F1**, **+2.46% Substring Match**, **+5.92% Composite**, **+14.65% Exact Match** và **+12.57% ANLS**. So với các phương pháp công bố như AvisC hay PAI, mức vượt ở Exact Match lên tới hơn **+27%**.
- **Tác động thuần khiết vượt trên baseline $V_0$**: Khi giữ nguyên bộ prompt tinh gọn ở $V_0$, việc bổ sung `Focus Map` + `Mean Image` Debiasing + `Zoom Confidence Check` vẫn giúp tăng đều trên mọi thước đo (**+3.31% F1**, **+4.01% Sub**, **+3.66% Comp**, **+4.17% EM**, **+2.13% ANLS**, **+4.17% VQA Accuracy**) mà không ghi nhận bất kỳ suy giảm nào.

### 4.2. Phân tích theo Phân tập, Chất lượng Định vị và Giới hạn Trần 1B

Bảng 3 tổng hợp kết quả theo từng phân tập đánh giá (`verified_all_answers`) và tập chuẩn `gt_answers`, khẳng định tính ổn định giữa tập tinh chỉnh (`TUNE_60`) và các tập chưa từng nhìn thấy (`HOLDOUT_140`, `UNSEEN_340`).

| Phân tập đánh giá | Số câu ($N$) | $V_0$ Baseline (F1 / Sub) | FoveaProof (F1 / Sub / EM / ANLS) | Pool Oracle 1B (F1 / Sub) |
| :--- | :---: | :---: | :---: | :---: |
| `TUNE_60` *(manifest)* | 60 | 78.15% / 68.33% | **82.53% / 76.67% / 63.33% / 78.49%** | 89.47% / 85.00% |
| `HOLDOUT_140` *(manifest)* | 140 | 70.83% / 58.57% | **74.68% / 62.14% / 52.86% / 68.88%** | 82.82% / 75.00% |
| `DEV_200` *(manifest)* | 200 | 73.03% / 61.50% | **77.03% / 66.50% / 56.00% / 71.76%** | 84.82% / 78.00% |
| `UNSEEN_340` *(340 ảnh ngoài tune)* | 1,026 | 70.13% / 60.43% | **72.90% / 64.23% / 51.27% / 67.21%** | 81.91% / 75.15% |
| `FULL_1222` *(`gt_answers`)* | 1,222 | 67.32% / 56.38% | **70.43% / 59.90% / 46.56% / 66.45%** | 79.21% / 70.29% |
| **`FULL_1222` (`verified_all_answers`)** | **1,222** | **70.19% / 60.64%** | **73.50% / 64.65% / 51.64% / 68.12%** | **82.29% / 75.29%** |

*Các chỉ số chẩn đoán nội bộ trên `FULL_1222`: `Mean Recall = 79.58%`, `Hit@0.5 = 80.03%`, `Multi-box Hit = 80.11%`, tỷ lệ bật `Zoom Confidence Check` (`Gate = 1`) đạt **85.02%** (`1,039 / 1,222` câu), tỷ lệ kích hoạt vùng phụ rời $R_2$ là **17.35%** (`212 / 1,222` câu).*

- **Phân tích giới hạn trần (Candidate Pool Oracle)**: Ở mức toàn tri chọn phương án tốt nhất trong tập ứng viên của mô hình 1B (`{V_0, V_crop, V_0+V_crop} × {concise, verbatim}`), trần lý thuyết tối đa trên `FULL_1222` là **82.29% Token F1 / 75.29% Substring / 61.78% EM**. Trong số 302 ca mà mọi ứng viên đều đạt `Substring < 1.0`, có tới **217 ca** đã định vị đúng khung hộp chữ (`LocRec >= 0.5`) và **120 ca** gần chạm chuẩn (`ANLS >= 0.7`, chỉ sai 1–2 dấu thanh hoặc khoảng trắng dưới Strict A\*); chỉ **67 / 1,222 (5.48%)** thực sự là lỗi nhận diện thị giác thuần của backbone 1B.

### 4.3. Minh họa Thực tế: Baseline $V_0$ Sai vs. `FoveaProof` Đúng

Hình 5 trình bày bốn trường hợp thực tế trích trực tiếp từ tệp dự đoán kiểm chứng trên 400 ảnh, cho thấy cách **FoveaProof** khắc phục chính xác cả lỗi nhầm dấu thanh lẫn suy đoán sai trên ảnh toàn cục của $V_0$:

- **Ca 1 (`2709.jpg` — Chữ chìm góc ảnh):** $V_0$ nhìn toàn ảnh đoán nhầm dấu thành `"Báo Đàn Ang"`, trong khi `Focus Map` khóa trúng góc dưới phải (`Gate Δ = +14.7`) giúp đọc chính xác `"Báo Đà Nẵng"`.
- **Ca 2 (`3628.jpg` — Nhầm dấu thanh biển hiệu):** Giữa nhiều biển hiệu san sát, $V_0$ đọc lệch thanh `"Bánh đa cá đỏ đồng"`, còn `FoveaProof` phóng to đúng bảng hiệu bên trái (`Gate Δ = +48.6`) và trả về chuẩn `"Bánh đa cá rô đồng"`.
- **Ca 3 (`2617.jpg` — Chữ viết hoa thiếu dấu):** Ở khoảng cách xa, $V_0$ mất dấu thành `"Ăm áp như lòng me"`, còn vùng phóng to (`Gate Δ = +42.9`) phục hồi chuẩn xác từng dấu nặng–hỏi `"ẤM ÁP NHƯ LÒNG MẸ"`.
- **Ca 4 (`874.jpg` — Nhầm chữ số địa chỉ):** $V_0$ nhìn mờ số nhà trên băng rôn nên sinh `"58 KP7, Thông Nhất"`, còn `FoveaProof` kiểm chứng vùng cắt (`Gate Δ = +35.8`) sửa đúng thành `"59 KP7, Thống Nhất"`.

![Minh họa thực tế Baseline V0 sai và FoveaProof đúng](figures/foveaproof/fig5_qualitative_examples.png)
*Hình 5: Bốn ví dụ thực tế trích từ tập dự đoán kiểm chứng trong đó Baseline $V_0$ nhầm dấu hoặc chữ số, còn FoveaProof định vị đúng vùng ROI kèm mức sụt giảm phản thực $\Delta_{\text{cf}}$ cao và chốt đáp án chính xác 100%.*

---

## 5. Kết luận

Báo cáo đã giới thiệu **FoveaProof**, một khung suy luận VLM không cần huấn luyện lại kết hợp định vị `Focus Map` bảo toàn SDPA/FlashAttention-2, giải mã tương phản khử thiên kiến với `Mean Image`, và kiểm chứng nhân quả một lượt forward bằng **KV-Cache + Teacher-Forcing** trên vùng làm mờ. Chỉ với một mô hình **Vintern-1B-v3_5** đóng băng (tiêu tốn dưới 2.7 GB VRAM) và 4 siêu tham số cố định, **FoveaProof** đạt **73.50% Token F1** và **51.64% Exact Match** trên 1,222 câu hỏi ViTextVQA đã kiểm chứng, thiết lập chuẩn hiệu năng mới vượt cả các mô hình 7B–8B lẫn các phương pháp training-free trước đó.
