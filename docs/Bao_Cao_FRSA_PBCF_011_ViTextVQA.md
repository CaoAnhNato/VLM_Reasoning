# FRSA-PBCF: Phương pháp Phóng đại Cục bộ Dẫn hướng Từ vựng Lớp-0 theo Phân kỳ Poisson–Bregman kết hợp Giải mã Tương phản Hình học cho Bài toán Hỏi đáp Văn bản Cảnh tiếng Việt

## Tóm tắt

Các mô hình Ngôn ngữ–Thị giác cỡ nhỏ thường suy giảm đáng kể độ chính xác khi đọc văn bản cảnh tiếng Việt có kích thước chữ nhỏ và hệ thống dấu thanh, dấu phụ phức tạp. Phân tích định lượng trên bộ 400 ảnh kiểm chuẩn gồm 1,222 cặp câu hỏi–đáp án đã được kiểm chứng thủ công cho thấy: khi chuẩn hóa ảnh về độ phân giải đầu vào cố định của bộ mã hóa thị giác, có tới 27.4% vùng đáp án (335/1,222 vùng) bị thu hẹp xuống chiều cao dưới 16 pixel và 13.7% (168/1,222 vùng) xuống dưới 12 pixel. Dưới ngưỡng lấy mẫu Nyquist này, chi tiết nét dấu bị xóa nhòa ngay ở tầng biểu diễn đầu vào, khiến các phương pháp chỉ hiệu chỉnh ở không gian đầu ra của bộ giải mã ngôn ngữ không thể tự phục hồi thông tin thị giác đã mất.

Trong báo cáo này, em trình bày phương pháp **FRSA-PBCF** — một khung suy luận hoàn toàn không huấn luyện kết hợp phóng đại cục bộ biến phân tại Lớp-0 và giải mã tương phản hình học hai luồng. Thay vì sử dụng độ nổi cạnh màu sắc phi ngữ nghĩa vốn dễ bị nhiễu bởi kết cấu nền như tường gạch hay tán lá, FRSA-PBCF định vị vùng văn bản mục tiêu hoàn toàn dựa trên phân phối chú ý không gian từ vựng Lớp-0 chuẩn hóa Bregman. Từ bản đồ chú ý này, thuật toán tối ưu hóa phân kỳ Poisson–Bregman bằng bảng tổng tích hai chiều tìm ra duy nhất một vùng chữ nhật tối ưu, rồi kích hoạt cắt đa ô khớp tỷ lệ khung hình trên ảnh gốc qua cổng siêu phân giải Nyquist. Các đặc trưng vùng phóng đại được nối ngay sau biểu diễn ảnh toàn cục và đưa vào bộ giải mã hai luồng đối chiếu với tham chiếu trung bình phẳng theo hình học Fisher–Rao. Thực nghiệm trên bộ 400 ảnh kiểm chuẩn cho thấy FRSA-PBCF đạt **64.12% Token F1**, **62.19% Substring Match**, **63.16% Composite**, **36.99% Exact Match** và **55.55% ANLS**, vượt trội rõ rệt so với cả mô hình gốc lẫn giải pháp chỉ giải mã tương phản mà không chỉnh sửa bất kỳ trọng số nào.

---

## 1. Giới thiệu

Bài toán Hỏi đáp Văn bản trong Ảnh Cảnh tiếng Việt đòi hỏi mô hình trí tuệ nhân tạo vừa định vị đúng vùng chữ chứa thông tin liên quan trên khung cảnh phức tạp (như biển hiệu cửa hàng, băng rôn quảng cáo, thực đơn, bìa sách), vừa nhận diện chính xác từng ký tự kèm dấu thanh và dấu phụ. Khác với văn bản tiếng Anh, chỉ một sai lệch vài pixel tại phần mũ hoặc dấu thanh tiếng Việt có thể làm biến đổi hoàn toàn nghĩa của từ hoặc gây nhầm lẫn chữ số trên số điện thoại và giá bán.

Trong các mô hình Ngôn ngữ–Thị giác cỡ nhỏ, ảnh đầu vào thường được chia thành các ô vuông độ phân giải cố định trước khi đưa vào bộ mã hóa thị giác. Thống kê hình học trên tập 400 ảnh kiểm chuẩn cho thấy diện tích trung vị của hộp đáp án chỉ chiếm **1.818%** diện tích ảnh gốc (phân vị 10% chỉ đạt **0.324%**, thấp nhất là **0.0295%**). Khi thu phóng ảnh về lưới chuẩn hóa của bộ mã hóa, gần một phần ba số vùng đáp án rơi xuống chiều cao dưới 16 pixel, tạo ra nút thắt mất thông tin trước khi dữ liệu chạm tới bộ giải mã ngôn ngữ.

Các giải pháp giải mã tương phản ở không gian đầu ra giúp giảm đáng kể hiện tượng trả lời rào đón dài dòng và hạn chế phần nào sự phụ thuộc vào tiền nghiệm ngôn ngữ. Tuy vậy, khi bằng chứng thị giác đầu vào đã mất nét dưới ngưỡng phân giải, bộ giải mã ngôn ngữ không có đủ tín hiệu để phân biệt các ký tự nhỏ, dẫn tới tình trạng tự suy đoán theo xác suất ngôn ngữ. Ngược lại, nếu dùng các bộ phát hiện cạnh màu sắc thuần túy để phóng đại tự động, hệ thống lại dễ bị thu hút bởi các vùng kết cấu dày đặc nhưng không mang thông tin trả lời.

Để giải quyết đồng thời hai rào cản trên mà không cần huấn luyện lại mô hình hay sử dụng bộ nhận diện chữ bên ngoài, em đề xuất phương pháp **FRSA-PBCF** — viết tắt của *Fisher–Rao Spherical Amplitude and Poisson–Bregman Chromatic Foveation*, tức khuếch đại biên độ cầu theo hình học Fisher–Rao kết hợp định vị hố trung tâm Poisson–Bregman. Tên gọi này phản ánh khung hợp nhất ban đầu giữa hai nhánh định vị quang học–từ vựng và giải mã trắc địa; qua phân tích cắt bỏ thực nghiệm, phiên bản hoàn thiện tinh giản nhánh cạnh màu nhiễu để giữ lại cấu hình thuần túy với ba đóng góp chính:
1. **Định vị từ vựng Lớp-0 chuẩn hóa Bregman kết hợp loại bỏ nhiễu quang học phi ngữ nghĩa**: Chứng minh qua thực nghiệm cắt bỏ rằng việc chỉ giữ ánh xạ căn chỉnh giữa đặc trưng các ô ảnh và vector nhúng câu hỏi đã lọc nền chỉ dẫn tại Lớp-0 giúp tập trung chính xác vào vùng văn bản mục tiêu, tránh phân tâm vào kết cấu nền.
2. **Tuyển chọn vùng con tối ưu theo phân kỳ Poisson–Bregman và cắt đa ô qua cổng Nyquist**: Sử dụng bảng tổng tích hai chiều để tìm vùng chữ nhật cực đại hóa mức độ cô đọng thông tin trong giới hạn diện tích hợp lệ, sau đó cắt đa ô khớp tỷ lệ khung hình trên ảnh gốc không làm mờ chỉ khi độ phóng đại thực tế vượt trội lưới ảnh toàn cục.
3. **Kết hợp liền mạch với giải mã tương phản trắc địa Fisher–Rao**: Bảo toàn biểu diễn ảnh toàn cục, đặt đặc trưng vùng phóng đại sát vị trí đặt câu hỏi và đối chiếu với luồng tham chiếu trung bình phẳng có cùng độ dài chuỗi nhằm triệt tiêu ảo giác ngôn ngữ.

---

## 2. Nghiên cứu Liên quan

### 2.1. Xử lý Độ phân giải Cao và Chia Lưới Động
Việc cố định kích thước ảnh đầu vào trên kiến trúc Vision Transformer gây suy giảm nghiêm trọng khả năng đọc văn bản nhỏ. *FlexiViT* (Beyer và cs., 2023) phân tích mối liên hệ giữa kích thước bản vá và giới hạn lấy mẫu Nyquist. *NaViT* (Dehghani và cs., 2023) đề xuất cơ chế đóng gói linh hoạt nhiều tỷ lệ khung hình, trong khi *UReader* (Ye và cs., 2023) và *mPLUG-DocOwl 1.5* (Hu và cs., 2024) chứng minh hiệu quả của việc phân mảnh ảnh theo tỷ lệ khớp với khung chữ. *Dragonfly* (Thapa và cs., 2024) mở rộng sang cắt nhiều vùng đa độ phân giải vượt kích thước gốc. Phương pháp trong báo cáo này kế thừa nguyên tắc tối ưu biến dạng tỷ lệ khung hình khi chia đa ô và tiêu chuẩn phóng đại Nyquist, nhưng thực hiện hoàn toàn ở thời điểm suy luận không cần huấn luyện lại.

### 2.2. Phóng đại Cục bộ Không Huấn luyện
Hướng tiếp cận mô phỏng thị giác hố trung tâm trong lúc suy luận thu hút nhiều nghiên cứu gần đây. *Zoom-Refine* (Yu và cs., 2025) và *ECP* (Lee và cs., 2025) dùng chính mô hình ngôn ngữ–thị giác ở lượt chạy đầu để tự sinh tọa độ cắt ảnh cho lượt chạy sau. *ZoomSearch* (Zhou và cs., 2025) thực hiện tìm kiếm phân cấp trên ảnh viễn thám siêu phân giải. Các nghiên cứu mới như *LLMind* (2026) áp dụng lấy mẫu không đồng nhất theo ánh xạ Möbius, *FOVEA* (2026) mô hình hóa bằng thiết kế thực nghiệm Bayes tuần tự, *GazeEarth* (2026) tái phân bổ điểm ảnh liên tục, và *WhereBits* (2026) khai thác tỷ số log chú ý qua các tầng giải mã. Phân tích quy mô lớn trong *What Does a Zoom Actually Add?* (Ge và cs., 2026) chỉ ra rằng lợi ích cốt lõi của phóng đại đến từ việc tái mã hóa vùng quan tâm ở mật độ token dày hơn và cô lập nhiễu xung quanh. Khác với các phương pháp cần chạy nhiều vòng sinh tọa độ hoặc trích xuất ma trận chú ý qua toàn bộ các tầng sâu của bộ giải mã, FRSA-PBCF định vị trực tiếp ngay tại Lớp-0 với chi phí tính toán không đáng kể.

### 2.3. Giải mã Tương phản Thị giác và Nền tảng Hình học Thông tin
Để kiềm chế ảo giác do thiên kiến ngôn ngữ lấn át bằng chứng hình ảnh, *VCD* (Leng và cs., 2023) đối chiếu phân bố xác suất từ ảnh gốc với ảnh bị làm nhiễu. *Delve into VCD* (Lee và cs., 2024) khảo sát tác động của nhiều dạng biến đổi ảnh tham chiếu, còn *CRoPS* (Anand và cs., 2026) kết hợp đa nguồn đối chiếu dọc theo quá trình sinh chuỗi. Về mặt toán học, Banerjee và cs. (2005) chứng minh trung bình số học là trọng tâm duy nhất tối thiểu hóa kỳ vọng phân kỳ Bregman bình phương, còn Duran và cs. (2016) cùng Lefkimmiatis và cs. (2013) xây dựng khung đánh giá cấu trúc cạnh màu. FRSA-PBCF kết hợp lý thuyết tâm hóa Bregman ở tầng định vị không gian với phép đo khoảng cách trắc địa trên đa tạp xác suất Fisher–Rao khi giải mã.

---

## 3. Phương pháp Đề xuất: FRSA-PBCF

FRSA-PBCF vận hành qua ba giai đoạn liên tiếp tại thời điểm suy luận trên mô hình đóng băng hoàn toàn: (i) trích xuất đặc trưng lưới toàn cục bất biến và bản đồ chú ý từ vựng tại Lớp-0, (ii) tuyển chọn vùng con tối ưu theo phân kỳ Poisson–Bregman kết hợp cắt đa ô qua cổng Nyquist, và (iii) giải mã tương phản hai luồng theo hình học thông tin. Hình 1 minh họa trực quan toàn bộ luồng xử lý trên một mẫu ảnh thực tế.

![Sơ đồ luồng vận hành phương pháp FRSA-PBCF](figures/frsa_pbcf/fig1_architecture_pipeline.png)
*Hình 1: Luồng vận hành trực quan của FRSA-PBCF từ ảnh cảnh gốc và câu hỏi tới đáp án cuối cùng, kết hợp định vị từ vựng Lớp-0, phóng đại cục bộ sắc nét và giải mã tương phản hai luồng.*

### 3.1. Biểu diễn Đặc trưng Ảnh Toàn cục và Truy vấn Câu hỏi tại Lớp-0

Cho ảnh RGB đầu vào $I \in [0, 1]^{3 \times H \times W}$ có chiều rộng $W$ và chiều cao $H$ pixel cùng câu hỏi tiếng Việt $Q$. Bộ mã hóa thị giác phân mảnh ảnh theo tỷ lệ khung hình gần nhất thành lưới $B = g_{x,\text{toàn}} \times g_{y,\text{toàn}}$ ô không gian (trong đó $g_{x,\text{toàn}}$ và $g_{y,\text{toàn}}$ là số ô theo chiều ngang và chiều dọc), kèm thêm một ảnh thu nhỏ toàn cảnh khi $B > 1$. Tổng số ô toàn cục thu được là $N_g = B + 1$ nếu $B > 1$ (hoặc $N_g = 1$ nếu $B = 1$). Mỗi ô tạo ra $p \times p$ vector đặc trưng có số chiều $D$. Sau khi nối phẳng toàn bộ các ô, ta thu được chuỗi đặc trưng toàn cục bất biến $V_g \in \mathbb{R}^{L_g \times D}$ với độ dài $L_g = N_g p^2$ token, được giữ cố định và không bị biến đổi giữa các câu hỏi trên cùng một ảnh. Riêng $B$ ô không gian đầu tiên được sắp xếp lại theo đúng thứ tự hàng–cột thành lưới hai chiều:
$$V \in \mathbb{R}^{H_g \times W_g \times D}, \qquad H_g = p\, g_{y,\text{toàn}}, \qquad W_g = p\, g_{x,\text{toàn}}$$
trong đó $H_g$ và $W_g$ lần lượt là chiều cao và chiều rộng của lưới đặc trưng không gian.

Song song với nhánh thị giác, tại Lớp-0 của bộ giải mã ngôn ngữ (tầng tra cứu từ vựng đầu vào, trước khi đi qua bất kỳ tầng biến đổi nào), chuỗi câu hỏi $Q$ gồm $K$ từ khóa được ánh xạ thành ma trận nhúng $\mathbf{e}_{\text{L0}}(Q) \in \mathbb{R}^{K \times D}$. Nhằm loại bỏ thành phần ngữ nghĩa chung lặp lại của câu lệnh hướng dẫn cố định $I_{\text{cmd}}$ đi kèm câu hỏi, em trừ đi vector trung bình của câu lệnh chỉ dẫn tại Lớp-0:
$$E_Q = \mathbf{e}_{\text{L0}}(Q) - \mathbf{1}_K \left(\frac{1}{|I_{\text{cmd}}|} \sum_{j \in I_{\text{cmd}}} \mathbf{e}_{\text{L0}}(j)\right)^{\!\top} \in \mathbb{R}^{K \times D}$$
trong đó $\mathbf{1}_K$ là vector toàn số $1$ kích thước $K$, và $|I_{\text{cmd}}|$ là số lượng từ khóa trong câu lệnh hướng dẫn. Ma trận $E_Q$ chỉ giữ lại nội dung ngữ nghĩa đặc trưng của câu hỏi cần tìm trên ảnh.

### 3.2. Phân phối Chú ý Không gian Từ vựng Chuẩn hóa Bregman

Trên tập chỉ số lưới $\Omega = \{1,\dots,H_g\} \times \{1,\dots,W_g\}$, gọi $v_u \in \mathbb{R}^D$ là vector đặc trưng tại ô lưới $u \in \Omega$ và $e_k \in \mathbb{R}^D$ là hàng thứ $k$ của $E_Q$ ($k \in \{1,\dots,K\}$). Để đảm bảo ổn định số học ở độ chính xác thực 32-bit mà vẫn giữ nguyên hướng vector, cả hai được co tỷ lệ an toàn theo chuẩn $L^\infty$:
$$\tilde{v}_u = \frac{v_u}{\max\!\big(1.0,\; \max_{w \in \Omega} \|v_w\|_\infty\big)}, \qquad \tilde{e}_k = \frac{e_k}{\max\!\big(1.0,\; \|e_k\|_\infty\big)}$$

Theo tính chất trọng tâm của phân kỳ Bregman bình phương (Banerjee và cs., 2005), vector trung bình số học $\bar{v} = \frac{1}{H_g W_g} \sum_{w \in \Omega} \tilde{v}_w$ là điểm đại diện tối thiểu hóa phương sai phân kỳ trên $\mathbb{R}^D$. Phép tâm hóa $\Delta v_u = \tilde{v}_u - \bar{v}$ giúp khử thành phần nền chung xuất hiện đồng đều khắp khung ảnh. Chuẩn hóa các vector về đơn vị với hai ngưỡng bảo vệ $\tau_v = 10^{-6}$ và $\tau_d = \tau_v\sqrt{D}$:
$$\hat{v}_u = \begin{cases} \dfrac{\Delta v_u}{\max(\|\Delta v_u\|_2,\; \tau_d)} & \text{nếu } \|\Delta v_u\|_2 > \tau_d \\ \mathbf{0} & \text{ngược lại} \end{cases}, \qquad \hat{e}_k = \begin{cases} \dfrac{\tilde{e}_k}{\max(\|\tilde{e}_k\|_2,\; \tau_v)} & \text{nếu } \|\tilde{e}_k\|_2 > \tau_v \\ \mathbf{0} & \text{ngược lại} \end{cases}$$

Mỗi ô lưới $u$ được chấm điểm tương đồng cosin cực đại với tập từ khóa truy vấn, sau đó chuẩn hóa phân phối chuẩn không gian theo trung bình $\bar{c}_q$ và độ lệch chuẩn $\sigma_q$ trên toàn lưới $\Omega$:
$$c_q(u) = \max_{k \in \{1,\dots,K\}} \langle \hat{v}_u, \hat{e}_k \rangle, \qquad z_q(u) = \begin{cases} \dfrac{c_q(u) - \bar{c}_q}{\max(\sigma_q,\; \tau_v)} & \text{nếu } \sigma_q > \tau_v \\ 0 & \text{ngược lại} \end{cases}$$
Cuối cùng, hàm Softmax chuyển đổi điểm $z_q$ thành phân phối xác suất không gian hai chiều:
$$P_{\text{lex}}(u) = \frac{\exp(z_q(u))}{\sum_{w \in \Omega} \exp(z_q(w))} \in [0, 1]^{H_g \times W_g}$$

Trong các hệ thống định vị trực quan truyền thống, bản đồ từ vựng thường được nhân ghép thêm với một phân phối độ nổi cạnh màu quang học $P_{\text{opt}}(u) \in [0, 1]^{H_g \times W_g}$ trích xuất từ tensor cấu trúc màu bậc hai trên ảnh RGB gốc, tạo thành bản đồ tổng hợp tỷ lệ với $P_{\text{opt}}(u) \cdot P_{\text{lex}}(u)$. Tuy nhiên, các vật thể nền phi ngữ nghĩa như tường gạch, song sắt cửa hay tán lá thường mang mật độ góc giao cạnh cao nên đạt giá trị $P_{\text{opt}}$ rất lớn, kéo lệch tâm chú ý ra khỏi chữ mục tiêu. Do đó, FRSA-PBCF **loại bỏ hoàn toàn nhánh $P_{\text{opt}}$** và giữ thuần túy phân phối từ vựng $P_{\text{lex}}$ làm cơ sở chọn vùng, hiệu quả này sẽ được kiểm chứng định lượng ở Mục 4.3.

Hình 2 mô phỏng trực quan cơ chế vận hành của Mục 3.1 và Mục 3.2 trên một cảnh quán cà phê ban đêm: sau khi trừ trung bình câu lệnh nền để thu truy vấn sạch $E_Q$, phép tâm hóa Bregman đẩy các ô tường gạch về hướng trực giao và làm nổi bật góc nhọn hướng tới dải chữ địa chỉ mục tiêu, giúp bản đồ từ vựng Lớp-0 $P_{\text{lex}}$ khóa đúng vùng chữ thay vì phân tán vào đèn trang trí và tường gạch như độ nổi quang học $P_{\text{opt}}$.

![Mô phỏng trực quan định vị từ vựng Lớp-0 và tâm hóa Bregman](figures/frsa_pbcf/fig2_lexical_alignment_sim.png)
*Hình 2: Mô phỏng hoạt động Mục 3.1–3.2: (a) tách lưới đặc trưng không gian và lọc nền câu lệnh chỉ dẫn; (b) phép tâm hóa Bregman khử vector nền chung để căn chỉnh góc hướng tới ô chữ mục tiêu; (c) đối chiếu bản đồ độ nổi quang học bị nhiễu đèn/tường gạch với phân phối từ vựng Lớp-0 khóa trúng dòng địa chỉ cần đọc.*

### 3.3. Tuyển chọn Vùng con Tối ưu theo Phân kỳ Poisson–Bregman

Cho phân phối $P_{\text{lex}}$ đã chuẩn hóa có tổng bằng $1$ trên lưới $\Omega$. Với mỗi vùng chữ nhật trục-song-song ứng viên $R = [i_1, i_2) \times [j_1, j_2) \subseteq \Omega$, gọi $P(R) = \sum_{(i,j)\in R} P_{\text{lex}}(i,j)$ là tổng khối lượng xác suất chú ý nằm trong $R$, và $A(R) = \frac{(i_2 - i_1)(j_2 - j_1)}{H_g W_g}$ là tỷ lệ diện tích chuẩn hóa của vùng đó so với toàn lưới.

Nhằm tìm ra vùng nhỏ gọn nhưng tập trung mật độ xác suất vượt trội so với giả thiết nền phân bố đều, em tối đa hóa **phân kỳ KL tổng quát (phân kỳ Poisson–Bregman)** giữa mật độ quan sát $P(R)$ và mật độ kỳ vọng theo diện tích $A(R)$:
$$J_{\text{Pois}}(R) = P(R) \ln\!\frac{P(R)}{A(R)} - \big(P(R) - A(R)\big)$$
Tập ứng viên hợp lệ $\mathcal{A}$ được xác định bởi hai ràng buộc hình học với ngưỡng sai số $\varepsilon_k = 10^{-6}$:
$$\mathcal{A} = \Big\{ R \subseteq \Omega \;\Big|\; P(R) > A(R) + \varepsilon_k,\;\; \varepsilon_k \le A(R) \le 0.5 \Big\}$$
Điều kiện $A(R) \le 0.5$ ngăn thuật toán chọn vùng bao quá một nửa bức ảnh (vốn làm triệt tiêu lợi ích phóng đại), còn $P(R) > A(R) + \varepsilon_k$ bảo đảm mật độ thông tin bên trong vùng thực sự cao hơn nền. Nhờ áp dụng **Bảng tổng tích hai chiều** tính trên lưới $H_g \times W_g$, giá trị $P(R)$ của toàn bộ mọi hình chữ nhật có thể có được truy xuất chính xác chỉ trong thời gian hằng số mỗi ứng viên, thu được duy nhất một vùng tối ưu $R^* = \arg\max_{R \in \mathcal{A}} J_{\text{Pois}}(R)$ với giá trị cực đại $J^* = J_{\text{Pois}}(R^*)$. Nếu $J^* \le \varepsilon_k$, hệ thống giữ nguyên ảnh toàn cục mà không cắt thêm vùng phụ nào. Việc chỉ chọn **một vùng tối ưu duy nhất** thay vì thêm hộp thứ hai giúp tránh tiêu tốn một nửa ngân sách token phóng đại vào các biển hiệu gây nhiễu bên cạnh.

### 3.4. Cắt Đa Ô Khớp Tỷ lệ Khung hình và Cổng Siêu phân giải Nyquist

Khi $J^* > \varepsilon_k$, vùng $R^*$ được ánh xạ từ tọa độ lưới về tọa độ điểm ảnh trên ảnh gốc và đệm thêm lề $15\%$ theo cả hai chiều (tối thiểu $2$ pixel theo chiều dọc) để bảo vệ hoàn toàn các dấu thanh nằm phía trên nguyên âm và phần nét chân chữ tiếng Việt. Gọi kích thước vùng sau khi đệm là $(\Delta_x, \Delta_y)$ pixel.

Nếu dùng một ô cắt vuông duy nhất cho các băng rôn ngang hoặc cột chữ dọc kéo dài, mô hình buộc phải lấy cạnh lớn hơn làm kích thước ô vuông, gây lãng phí phần lớn diện tích vào nền thừa phía trên hoặc dưới và nén nhỏ chữ viết. Do đó, hệ thống chia vùng quan tâm thành lưới $(g_x^*, g_y^*)$ gồm tối đa $3$ ô vuông sao cho mỗi ô bao phủ ít nhất $112$ pixel theo cạnh vùng (mở khóa các lưới mảnh dài $2\times 1$, $1\times 2$, $3\times 1$, $1\times 3$) theo tiêu chí tối thiểu hóa biến dạng tỷ lệ khung hình:
$$(g_x^*, g_y^*) = \arg\min_{(g_x, g_y)} \left|\ln\!\left(\frac{\Delta_x}{\Delta_y}\right) - \ln\!\left(\frac{g_x}{g_y}\right)\right|$$
Từ lưới $(g_x^*, g_y^*)$, kích thước một ô cắt cơ sở $s_{\text{ô}}$ được tính theo cạnh lớn nhất giữa hai chiều và nâng lên theo sàn tỷ lệ liên tục $s_{\text{sàn}}$ (bắt đầu từ $32$ pixel và tăng mượt theo kích thước vùng nhằm tránh phóng đại quá lố các mảng ảnh nhỏ), rồi kẹp trong kích thước ảnh gốc để thu được khung cắt đẳng hướng $(S_x, S_y)$:
$$s_{\text{ô}} = \min\!\left(\max\!\left(\frac{\Delta_x}{g_x^*},\; \frac{\Delta_y}{g_y^*},\; s_{\text{sàn}}\right),\; \frac{W}{g_x^*},\; \frac{H}{g_y^*}\right), \qquad S_x = \min(W,\, \max(\Delta_x,\, s_{\text{ô}} g_x^*)), \qquad S_y = \min(H,\, \max(\Delta_y,\, s_{\text{ô}} g_y^*))$$

Trước khi mã hóa các ô cắt, hệ thống kiểm tra **Cổng Siêu phân giải Nyquist** bằng cách so sánh mật độ lấy mẫu của vùng cắt $M_{\text{crop}}$ so với lưới ảnh toàn cục $M_{\text{glob}}$:
$$M_{\text{crop}} = \min\!\left(\frac{S_{\text{chuẩn}}\, g_x^*}{S_x},\; \frac{S_{\text{chuẩn}}\, g_y^*}{S_y}\right), \qquad M_{\text{glob}} = \min\!\left(\frac{S_{\text{chuẩn}}\, g_{x,\text{toàn}}}{W},\; \frac{S_{\text{chuẩn}}\, g_{y,\text{toàn}}}{H}\right)$$
trong đó $S_{\text{chuẩn}}$ là kích thước đầu vào tiêu chuẩn của mỗi ô trong bộ mã hóa thị giác. Chỉ khi $M_{\text{crop}} > M_{\text{glob}}$, các ô ảnh RGB gốc mới được cắt sạch không làm mờ nhân tạo và không phản chiếu biên, nội suy song bậc ba về kích thước $S_{\text{chuẩn}} \times S_{\text{chuẩn}}$ và mã hóa thành đặc trưng phóng đại $V_c \in \mathbb{R}^{(g_x^* g_y^* p^2) \times D}$. Đặc trưng $V_c$ được nối **ngay sau** đặc trưng toàn cục để tạo thành chuỗi thị giác hiệu dụng $V^* = [V_g;\, V_c] \in \mathbb{R}^{L^* \times D}$ có độ dài $L^* = L_g + g_x^* g_y^* p^2$ token; nếu không kích hoạt cắt ảnh thì $V^* = V_g$ và $L^* = L_g$. Cách đặt $V_c$ ở cuối chuỗi thị giác giúp các token chữ phóng đại nằm ngay sát câu hỏi trong cửa sổ suy giảm khoảng cách của mã hóa vị trí quay RoPE, giúp bộ giải mã ngôn ngữ truy xuất trực tiếp chi tiết chữ vừa cắt. Hình 3 mô phỏng trực quan không gian tìm kiếm phân kỳ $J_{\text{Pois}}$ cùng tác động thực tế của phép cắt đa ô khớp tỷ lệ khung hình trên biển hiệu ngang.

![Mô phỏng chọn vùng Poisson-Bregman và cắt đa ô khớp tỷ lệ](figures/frsa_pbcf/fig3_foveation_mechanics.png)
*Hình 3: Mô phỏng hoạt động Mục 3.3–3.4: (a) đường đồng mức hàm mục tiêu phân kỳ Poisson–Bregman cùng hai vùng bị loại bỏ và điểm tối ưu $R^*$; (b) đối chiếu trực tiếp trên biển hiệu ngang thực tế: cắt vuông một ô lãng phí hơn 80% diện tích vào nền, trong khi chia 3 ô liên tiếp giữ nguyên tỷ lệ và độ sắc nét của dấu tiếng Việt.*

### 3.5. Giải mã Tương phản Hai luồng theo Hình học Thông tin

Để ngăn bộ giải mã ngôn ngữ sinh ra câu trả lời theo thói quen ngôn ngữ hoặc rào đón dư thừa, FRSA-PBCF ghép trực tiếp chuỗi thị giác hiệu dụng $V^*$ với cơ chế giải mã tương phản hai luồng. Từ $V^*$, một luồng tham chiếu trung bình phẳng có **cùng độ dài $L^*$ token** được tạo bằng cách thay thế mọi token thị giác bằng vector trung bình $\mu^*$ của chuỗi đó:
$$V^0 = \mathbf{1}_{L^*}\, (\mu^*)^\top \in \mathbb{R}^{L^* \times D}, \qquad \mu^* = \frac{1}{L^*}\sum_{r=1}^{L^*} V^*_r$$
Cách thiết lập này giữ nguyên hoàn toàn cấu trúc vị trí RoPE và câu lệnh, chỉ xóa sạch thông tin chữ viết không gian để cô lập hoàn toàn thiên kiến ngôn ngữ thuần túy của mô hình.

Trong tối đa $T$ bước sinh từ tự hồi quy ($t = 1, 2, \dots, T$), tại mỗi bước $t$, hai luồng đầu vào cho hai vector logit trên toàn bộ tập từ vựng $\mathcal{V}$ là $z_t^+$ (luồng có ảnh $V^*$) và $z_t^0$ (luồng tham chiếu phẳng $V^0$), tương ứng với hai phân phối xác suất $p_t^+ = \text{Softmax}(z_t^+)$ và $p_t^0 = \text{Softmax}(z_t^0)$. Mức độ trùng lặp thông tin giữa hai phân phối trên đa tạp thống kê Fisher–Rao được đo bằng **Hệ số Bhattacharyya**:
$$BC_t = \sum_{w \in \mathcal{V}} \sqrt{p_t^+(w)\, p_t^0(w)} \in [0, 1]$$
Từ $BC_t$, hệ số khuếch đại tương phản trắc địa $\alpha_t$ và ngưỡng sàn tin cậy $\beta_t$ được tính thích nghi như sau:
$$\alpha_t = \lambda \sqrt{1 - BC_t^2} + \lambda \cdot \mathbb{I}(t = 1) \cdot BC_t, \qquad \beta_t = \beta \cdot BC_t$$
trong đó $\lambda > 0$ là hệ số cường độ tương phản cơ sở, $\beta \in (0, 1)$ là hệ số sàn tin cậy, và $\mathbb{I}(t = 1)$ bằng $1$ tại bước sinh đầu tiên và $0$ ở các bước sau. Tại bước $t = 1$, nếu phân phối có ảnh $p_1^+$ gần trùng với phân phối mù ảnh $p_1^0$ ($BC_1 \to 1$), từ sắp sinh ra không phụ thuộc vào bằng chứng thị giác mà mang tính rào đón chung chung; khi đó số hạng $\lambda\,BC_1$ chủ động đẩy mạnh phép trừ để triệt tiêu ngay phần mở đầu thừa. Ngược lại, khi sinh các thực thể văn bản bám sát ảnh ($BC_t$ nhỏ), thành phần $\lambda\sqrt{1 - BC_t^2}$ tăng cường lực khuếch đại bằng chứng thị giác. Cuối cùng, chỉ các từ vượt ngưỡng tin cậy $\mathcal{C}_t = \{w \in \mathcal{V} \mid p_t^+(w) \ge \beta_t \max_{w'} p_t^+(w')\}$ mới được giữ lại để chọn từ tiếp theo:
$$w_t^* = \arg\max_{w \in \mathcal{C}_t} \Big( z_t^+(w) + \alpha_t \big(z_t^+(w) - z_t^0(w)\big) \Big)$$

Hình 4 mô phỏng trực quan diễn biến phân phối xác suất của cơ chế này qua hai giai đoạn: tại bước mở đầu $t = 1$, hai luồng cùng gán xác suất cao cho các cụm từ rào đón nên hệ số $BC_1$ lớn, kích hoạt lực đối chiếu đẩy các từ rào đón xuống thấp để con số đáp án thật trồi lên đỉnh; từ bước $t \ge 2$ trở đi, giải mã tương phản khóa chặt các từ thực thể bám sát ảnh đồng thời ngưỡng sàn $\beta_t \max p_t^+$ loại bỏ hoàn toàn phần đuôi xác suất nhiễu.

![Mô phỏng cơ chế giải mã tương phản hình học Fisher-Rao](figures/frsa_pbcf/fig4_contrastive_decoding_sim.png)
*Hình 4: Mô phỏng hoạt động Mục 3.5: (a) tại bước $t=1$, hệ số trùng lặp $BC_1$ cao triệt tiêu nhóm từ mở đầu rào đón để ưu tiên bằng chứng thị giác; (b) từ bước $t \ge 2$, quá trình giải mã khóa chặt chữ thực thể đúng trên ảnh và loại bỏ phần đuôi nhiễu dưới ngưỡng sàn $\beta_t \max p_t^+$.*

### 3.6. Thuật toán Tổng quát

$$
\begin{array}{l}
\hline
\textbf{Thuật toán 1: Suy luận với FRSA-PBCF} \\
\hline
\textbf{Đầu vào: } \text{Ảnh } I \in [0,1]^{3\times H\times W},\; \text{câu hỏi } Q,\; \text{tham số } \lambda, \beta, \varepsilon_k, T. \\
\textbf{Đầu ra: } \text{Chuỗi câu trả lời } Y. \\
1.\;\; \text{Mã hóa ảnh toàn cục: } V_g \in \mathbb{R}^{L_g\times D},\; V \in \mathbb{R}^{H_g\times W_g\times D}. \\
2.\;\; \text{Nhúng câu hỏi Lớp-0 lọc nền: } E_Q \in \mathbb{R}^{K\times D}. \\
3.\;\; \text{Tính phân phối từ vựng chuẩn hóa Bregman: } P_{\text{lex}} \in [0,1]^{H_g\times W_g}. \\
4.\;\; \text{Tìm vùng tối ưu } R^* = \arg\max_{R \in \mathcal{A}} J_{\text{Pois}}(R) \text{ qua bảng tổng tích 2D.} \\
5.\;\; \textbf{nếu } J_{\text{Pois}}(R^*) > \varepsilon_k \textbf{ thì} \\
6.\;\;\quad \text{Đệm lề } 15\% \text{ quanh } R^*,\; \text{chọn lưới } (g_x^*, g_y^*) \text{ và tính } M_{\text{crop}}, M_{\text{glob}}. \\
7.\;\;\quad \textbf{nếu } M_{\text{crop}} > M_{\text{glob}} \textbf{ thì} \\
8.\;\;\qquad \text{Cắt RGB sạch thành } V_c;\; V^* \leftarrow [V_g;\, V_c],\; L^* \leftarrow L_g + g_x^* g_y^* p^2. \\
9.\;\;\quad \textbf{ngược lại } V^* \leftarrow V_g,\; L^* \leftarrow L_g. \\
10.\; \textbf{ngược lại } V^* \leftarrow V_g,\; L^* \leftarrow L_g. \\
11.\; \text{Tạo luồng tham chiếu phẳng: } \mu^* \leftarrow \frac{1}{L^*}\sum_{r=1}^{L^*} V_r^*,\; V^0 \leftarrow \mathbf{1}_{L^*}(\mu^*)^\top. \\
12.\; \textbf{với } t = 1, \dots, T \textbf{ thực hiện:} \\
13.\;\quad \text{Tính } z_t^+, z_t^0 \text{ từ } (V^*, Q) \text{ và } (V^0, Q);\; \text{lấy } p_t^+, p_t^0 \text{ qua Softmax.} \\
14.\;\quad \text{Tính } BC_t,\; \alpha_t,\; \beta_t \text{ và lập tập ứng viên } \mathcal{C}_t. \\
15.\;\quad w_t^* \leftarrow \arg\max_{w \in \mathcal{C}_t}\big(z_t^+(w) + \alpha_t(z_t^+(w) - z_t^0(w))\big). \\
16.\;\quad \textbf{nếu } w_t^* \text{ là ký hiệu kết thúc thì thoát vòng lặp.} \\
17.\; \textbf{Trả về } Y = (w_1^*, w_2^*, \dots). \\
\hline
\end{array}
$$

---

## 4. Thực nghiệm và Đánh giá

### 4.1. Tập Dữ liệu và Thiết lập Thực nghiệm

**Tập dữ liệu kiểm chuẩn**: Toàn bộ đánh giá thực nghiệm được tiến hành trên tập **400 ảnh ViTextVQA đã được kiểm chứng và hiệu chỉnh thủ công** cả hộp giới hạn đáp án lẫn các biến thể câu trả lời hợp lệ tiếng Việt, gồm tổng cộng **1,222 cặp câu hỏi–đáp án** (trung bình 3.055 câu hỏi mỗi ảnh, trong đó 151 vùng có bổ sung biến thể viết hoa hoặc dấu câu hợp lệ và không còn mẫu lỗi nhãn). Bảng 1 tóm tắt các thông số hình học của tập dữ liệu:

| Đặc trưng Hình học của Tập 400 Ảnh Đã kiểm chứng | Giá trị Đo trực tiếp |
| :--- | :---: |
| Tổng số ảnh / Tổng số câu hỏi và vùng đáp án | 400 ảnh / 1,222 câu hỏi |
| Kích thước ảnh gốc: Chiều rộng (Nhỏ nhất / Trung vị / Lớn nhất) | 149 / 800 / 4,624 pixel |
| Kích thước ảnh gốc: Chiều cao (Nhỏ nhất / Trung vị / Lớn nhất) | 68 / 596 / 4,608 pixel |
| Tỷ lệ diện tích hộp đáp án so với toàn ảnh (Phân vị 10% / Trung vị / 90%) | 0.324% / 1.818% / 12.789% |
| Chiều cao hộp đáp án gốc (Phân vị 10% / Trung vị / Phân vị 75%) | 21 / 53 / 99 pixel |
| Số vùng đáp án cao dưới 16 px / dưới 12 px khi thu phóng về lưới 448 × 448 | **335 (27.4%) / 168 (13.7%)** |

Để minh họa trực quan đặc thù đa dạng của tập dữ liệu này, Hình 5 giới thiệu sáu mẫu ảnh tiêu biểu rút từ 400 ảnh đã kiểm chứng kèm hộp chữ mục tiêu, câu hỏi tiếng Việt tương ứng, đáp án chuẩn và mức độ thu hẹp kích thước chữ khi đưa vào lưới chuẩn hóa.

![Mẫu ảnh tiêu biểu từ tập 400 ảnh ViTextVQA đã kiểm chứng](figures/frsa_pbcf/fig5_dataset_samples.png)
*Hình 5: Sáu mẫu ảnh đại diện trong tập 400 ảnh kiểm chứng, minh họa các thách thức phổ biến gồm chữ nhỏ ban đêm, nhiều bảng giá cạnh tranh, ảnh ghép đa khung có dấu thanh, dải số điện thoại mảnh dài, biển hiệu ánh sáng phức tạp và bảng thực đơn nén nhỏ.*

**Cấu hình thực nghiệm**: Em triển khai FRSA-PBCF trên mô hình nền đóng băng Vintern-1B-v3_5 (gồm bộ mã hóa thị giác InternViT-300M với kích thước ô chuẩn $S_{\text{chuẩn}} = 448$ pixel, $p = 16$, và bộ giải mã ngôn ngữ Qwen2.5-0.5B-Instruct gồm 24 tầng, $D = 896$). Các siêu tham số cố định xuyên suốt toàn bộ thử nghiệm gồm: $\lambda = 0.50$, $\beta = 0.05$, $\varepsilon_k = 10^{-6}$, $\tau_v = 10^{-6}$, lề đệm 15%, tối đa 3 ô cắt và ngưỡng cạnh tối thiểu 112 pixel. Quá trình đánh giá chạy hoàn toàn trên GPU NVIDIA L4 với độ dài sinh tối đa $T = 64$ token.

**Chỉ số đánh giá**: Chất lượng suy luận được đo bằng năm thước đo tiêu chuẩn trên tập đáp án đã kiểm chứng: **Token F1**, **Substring Match** (tỷ lệ dự đoán bao hàm đúng chuỗi đáp án chuẩn), **Composite** (trung bình cộng của Token F1 và Substring Match), **Exact Match (EM)** và **ANLS** (độ tương đồng dựa trên khoảng cách chỉnh sửa chuẩn hóa), kèm theo độ trễ trung bình mỗi câu hỏi.

### 4.2. Kết quả Kiểm chuẩn Tổng thể

Bảng 2 và Hình 6a so sánh hiệu năng toàn diện của phương pháp đề xuất **FRSA-PBCF** với mô hình gốc chưa điều chỉnh và giải pháp chỉ áp dụng giải mã tương phản không phóng đại trên toàn bộ 1,222 câu hỏi:

| Phương pháp | Token F1 (%) | Substring Match (%) | Composite (%) | Exact Match (%) | ANLS (%) | Độ trễ (s/câu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mô hình gốc (Baseline không can thiệp) | 48.28 | 36.80 | 42.54 | 25.37 | — | — |
| Chỉ Giải mã Tương phản (Không phóng đại) | 60.19 | 61.46 | 60.83 | 31.59 | 48.86 | **1.380** |
| **FRSA-PBCF (Đề xuất)** | **64.12** | **62.19** | **63.16** | **36.99** | **55.55** | 1.932 |
| *Chênh lệch so với Chỉ Giải mã Tương phản* | **+3.93 pp** | **+0.73 pp** | **+2.33 pp** | **+5.40 pp** | **+6.69 pp** | +0.552 s |

Trên hệ tham chiếu đáp án gốc chưa bổ sung biến thể, FRSA-PBCF vẫn đạt 61.27% Token F1, 57.53% Substring Match, 33.14% Exact Match và 53.99% ANLS. So sánh đối đầu trực tiếp từng câu hỏi giữa FRSA-PBCF và cấu hình chỉ giải mã tương phản trên toàn tập 1,222 câu cho thấy FRSA-PBCF thắng **204 câu**, chỉ thua **76 câu** và hòa **942 câu** (đạt mức thắng ròng **+128 câu**, tỷ suất thắng/thua đạt **2.68 : 1**).

Đặc biệt, mức tăng vọt ở hai chỉ số khắt khe là **Exact Match (+5.40 pp, từ 386 lên 453 câu khớp hoàn toàn)** và **ANLS (+6.69 pp)** chứng tỏ việc bổ sung trực tiếp các ô ảnh sắc nét từ vùng phóng đại giúp mô hình đọc đúng từng ký tự và dấu thanh tiếng Việt, thay vì đoán gần đúng theo ngữ cảnh.

### 4.3. Nghiên cứu Cắt bỏ Thành phần (Ablation Study)

Để chứng minh đóng góp thực chất của từng mô-đun trong FRSA-PBCF, em thực hiện thử nghiệm cắt bỏ trên một tập con phân tầng gồm 100 câu hỏi đa dạng kích thước chữ. Tập này chia làm 30 câu hiệu chuẩn quan sát và 70 câu kiểm định giữ kín hoàn toàn: điểm **Composite** được đánh giá trên 70 câu giữ kín nhằm tránh thiên lệch chọn cấu hình, đồng thời **Token F1** được báo cáo bổ sung trên toàn bộ 100 câu để kiểm tra độ ổn định chung. Các biến thể bật hoặc tắt độc lập ba thành phần định vị gồm nhánh độ nổi cạnh màu quang học $P_{\text{opt}}$, nhánh căn chỉnh từ vựng Lớp-0 $P_{\text{lex}}$ và bộ tuyển chọn vùng tối ưu Poisson–Bregman $J_{\text{Pois}}$. Kết quả định lượng và quỹ đạo sụt giảm điểm số qua từng biến thể cắt bỏ được trình bày trong Bảng 3 và biểu đồ đường ở Hình 6b:

| Biến thể Thực nghiệm | Độ nổi Quang học ($P_{\text{opt}}$) | Từ vựng Lớp-0 ($P_{\text{lex}}$) | Chọn vùng $J_{\text{Pois}}$ | Composite (70 câu độc lập) | Token F1 (100 câu phân tầng) | Phân tích Tác động |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FRSA-PBCF Đề xuất (Chỉ Từ vựng + Chọn vùng)** | **Không** | **Có** | **Có** | **40.92%** | **46.56%** | **Đạt hiệu năng cao nhất trên biểu đồ đường** |
| Thêm độ nổi quang học + Từ vựng + Chọn vùng | Có | Có | Có | 38.06% | 45.58% | Độ nổi quang học làm lệch tâm chú ý từ vựng (-2.86 pp) |
| Bỏ bước chọn vùng tối ưu (lấy toàn bộ ảnh) | — | — | Không | 37.19% | 44.17% | Không khoanh được vùng nhỏ nên quay về toàn ảnh (-3.73 pp) |
| Không phóng đại (chỉ giải mã tương phản) | — | — | — | 37.19% | 44.17% | Mức tham chiếu khi không áp dụng cắt phóng đại (-3.73 pp) |
| Bỏ Từ vựng Lớp-0 (chỉ dùng quang học + chọn vùng) | Có | Không | Có | 34.50% | 43.73% | Tụt sâu nhất dưới mức tham chiếu do cắt nhầm nền (-6.42 pp) |

Biểu đồ đường ở Hình 6b cho thấy thứ tự tầm quan trọng rõ rệt giữa các thành phần so với cấu hình đầy đủ của FRSA-PBCF:
1. **Thành phần quan trọng nhất là Từ vựng Lớp-0 $P_{\text{lex}}$**: Khi tắt nhánh căn chỉnh từ vựng và chỉ giữ lại độ nổi quang học cùng bộ chọn vùng, điểm Composite trên tập giữ kín lao dốc nghiêm trọng nhất từ 40.92% xuống chỉ còn 34.50% (tụt **-6.42 pp**, thấp hơn tới 2.69 pp so với không phóng đại), và Token F1 giảm xuống 43.73%. Điều này chứng minh căn chỉnh ngữ nghĩa Lớp-0 là bộ phận cốt lõi quyết định độ chính xác định vị văn bản mục tiêu.
2. **Thành phần quan trọng thứ hai là Tuyển chọn vùng tối ưu $J_{\text{Pois}}$ và cắt phóng đại cục bộ**: Khi bỏ qua bước tối ưu vùng chọn hoặc vô hiệu hóa hoàn toàn cơ chế phóng đại, hệ thống buộc phải suy luận trên lưới toàn cảnh cố định, làm Composite giảm **-3.73 pp** xuống 37.19% và Token F1 còn 44.17%.
3. **Thành phần gây nhiễu cần loại bỏ là Độ nổi quang học $P_{\text{opt}}$**: Trái với giả định trực giác thông thường, việc thêm bộ lọc cạnh màu phi ngữ nghĩa khiến Composite sụt giảm **-2.86 pp** xuống 38.06% và Token F1 giảm còn 45.58% do tâm chú ý bị kéo lệch sang tường gạch, song cửa hay họa tiết nền. Vì vậy, loại bỏ $P_{\text{opt}}$ để giữ thuần túy cặp thành phần $P_{\text{lex}}$ và $J_{\text{Pois}}$ giúp FRSA-PBCF đạt đỉnh 40.92% như thể hiện trên Hình 6b.

![Hiệu năng tổng thể và biểu đồ đường nghiên cứu cắt bỏ thành phần](figures/frsa_pbcf/fig6_benchmark_and_ablation.png)
*Hình 6: (a) Đối chiếu hiệu năng tổng thể giữa mô hình gốc, giải mã tương phản và FRSA-PBCF trên 400 ảnh kiểm chứng; (b) Biểu đồ đường nghiên cứu cắt bỏ thành phần minh họa độ sụt giảm điểm số từ cấu hình đầy đủ qua các biến thể, cho thấy Từ vựng Lớp-0 là thành phần quan trọng nhất (-6.42 pp khi bị loại bỏ).*

### 4.4. Phân tích theo Loại Câu hỏi, Kích thước Chữ và Phân loại Lỗi

Bảng 4 phân tích hiệu năng chi tiết của FRSA-PBCF trên 5 nhóm câu hỏi tiếng Việt trong tập 1,222 câu:

| Nhóm Câu hỏi | Số câu | Chỉ Giải mã Tương phản (F1 / Sub / ANLS / EM) | FRSA-PBCF (F1 / Sub / ANLS / EM) | Mức tăng ($\Delta\text{F1}$ / $\Delta\text{ANLS}$) |
| :--- | :---: | :---: | :---: | :---: |
| Số đếm và Số lượng | 114 | 57.38 / 65.79 / 53.04 / 38.60% | **63.13 / 67.54 / 61.30 / 44.74%** | **+5.75 / +8.26 pp** |
| Địa điểm và Vị trí | 78 | 65.04 / 56.41 / 57.25 / 37.18% | **70.38 / 57.69 / 64.58 / 43.59%** | **+5.34 / +7.33 pp** |
| Tên gọi và Sự vật | 341 | 64.36 / 63.34 / 54.76 / 38.42% | **68.38 / 63.64 / 60.23 / 42.82%** | **+4.02 / +5.47 pp** |
| Lựa chọn và Đối tượng | 320 | 57.20 / 62.19 / 42.61 / 27.81% | **60.99 / 63.12 / 49.22 / 32.81%** | **+3.79 / +6.61 pp** |
| Câu hỏi khác | 369 | 58.78 / 58.81 / 45.77 / 25.20% | **61.88 / 59.35 / 53.04 / 31.44%** | **+3.10 / +7.27 pp** |

Cả 5 nhóm câu hỏi đều cải thiện đồng bộ trên toàn bộ 4 thước đo, mạnh nhất ở nhóm **Số đếm và Số lượng** (+5.75 pp Token F1, +8.26 pp ANLS) và **Địa điểm** (+5.34 pp Token F1, vượt mốc 70.38%), vốn là những thông tin số nhà, số điện thoại, năm và địa chỉ nhỏ lẻ không thể suy đoán từ kiến thức ngôn ngữ nếu thiếu hình ảnh phóng đại. Trên riêng nhóm 30 câu hỏi có kích thước vùng chữ siêu nhỏ (chiếm chỉ 0.030%–0.262% diện tích ảnh trong tập phân tầng 100 câu), FRSA-PBCF nâng Token F1 từ 18.99% lên **25.40% (+6.41 pp)** và tăng gấp đôi tỷ lệ khớp tuyệt đối từ 3.33% lên **6.67%**, đồng thời tăng nhóm đa biển hiệu cạnh tranh (12 câu) từ 46.86% lên **52.46% (+5.60 pp)**.

Xét về chuyển dịch phân loại kết quả trên toàn bộ 1,222 câu như thống kê trong Bảng 5 và Hình 7b, FRSA-PBCF tăng số câu **Khớp chính xác** từ 386 lên **453 (+67 câu)** và kéo giảm mạnh số ca **Ảo giác do tiền nghiệm ngôn ngữ** từ 534 xuống còn **451 (-83 ca)**, trong khi vẫn duy trì tuyệt đối **0 ca lặp câu rào đón thừa**. Nhóm **Nhầm dấu hoặc ký tự** tăng nhẹ từ 291 lên 306 do một bộ phận câu từng bị đoán sai hoàn toàn nay đã định vị đúng vị trí chữ nhưng vẫn gặp khó ở các ảnh gốc có độ phân giải thấp.

| Nhóm Kết quả (Tổng 1,222 câu) | Chỉ Giải mã Tương phản | FRSA-PBCF (Đề xuất) | Chênh lệch |
| :--- | :---: | :---: | :---: |
| Khớp chính xác (trùng khớp hoàn toàn đáp án chuẩn) | 386 (31.6%) | **453 (37.1%)** | **+67 câu** |
| Ảo giác do tiền nghiệm ngôn ngữ | 534 (43.7%) | **451 (36.9%)** | **-83 ca** |
| Nhầm dấu hoặc ký tự gần đúng | 291 (23.8%) | 306 (25.0%) | +15 ca |
| Cắt cụt đáp án | 11 (0.9%) | 12 (1.0%) | +1 ca |
| Lặp câu rào đón thừa | 0 (0.0%) | **0 (0.0%)** | Không đổi (0) |

![Phân tích theo loại câu hỏi và chuyển dịch nhóm lỗi](figures/frsa_pbcf/fig7_qtypes_and_errors.png)
*Hình 7: (a) Mức tăng Token F1 của FRSA-PBCF trên cả 5 loại câu hỏi; (b) Chuyển dịch phân loại kết quả trên 1,222 câu hỏi cho thấy giảm mạnh ảo giác tiền nghiệm và tăng rõ rệt số ca khớp hoàn toàn.*

### 4.5. Phân tích Định tính trên Ảnh Thực tế

Hình 8 trình bày trực tiếp 6 ví dụ thực tế gồm ảnh gốc, vùng phóng đại và kết quả suy luận trước và sau khi áp dụng FRSA-PBCF. Ở 4 trường hợp đầu tiên, việc cô lập và phóng đại sắc nét vùng chữ nhỏ giúp mô hình đọc chuẩn xác số nhà "312", tên người viết chữ Việt "Phan Việt Chi" ở góc nhỏ dưới bìa sách (khắc phục việc đoán nhầm sang tên tác giả lớn "Gomi Taro"), nội dung dải băng rôn hẹp "Thi công gian hàng hội chợ Vietbuild", và chữ "HC" nhỏ phía trên bảng hiệu "Samsung" (tránh ảo giác ra "LG"). Hai trường hợp cuối minh họa hai hạn chế thực tế còn tồn đọng: ảnh gốc quá mờ dẫn tới nhầm chữ số 9 thành 0, hoặc biển hiệu đối thủ lớn hơn lấn át nhãn sản phẩm nhỏ cạnh bên.

![Minh họa định tính trên ảnh thực tế](figures/frsa_pbcf/fig8_qualitative_examples.png)
*Hình 8: Minh họa 4 trường hợp cải thiện điển hình và 2 trường hợp hạn chế còn tồn đọng cùng vùng ảnh được cắt phóng đại.*

### 4.6. Hiệu năng Tính toán

Trên GPU NVIDIA L4 với thiết lập xử lý song song 4 luồng, toàn bộ quy trình kiểm chuẩn 1,222 câu hỏi hoàn tất trong 678.2 giây (11.30 phút), đạt tốc độ **31.06 câu/phút** (1.932 giây/câu) với mức tiêu thụ bộ nhớ đồ họa đỉnh chỉ **2.461 GB**. So với giải pháp chỉ giải mã tương phản (1.380 giây/câu), độ trễ tăng thêm 0.552 giây/câu chủ yếu do chi phí trích xuất đặc trưng bổ sung cho tối đa 3 ô ảnh phóng đại qua cổng Nyquist, đánh đổi xứng đáng lấy mức tăng +3.93 pp Token F1 và +5.40 pp Exact Match.

---

## 5. Giới hạn và Hướng phát triển

Dù đạt bước tiến rõ rệt, FRSA-PBCF vẫn tồn tại ba giới hạn chính cần tiếp tục hoàn thiện:
1. **Phụ thuộc chất lượng ảnh gốc với chữ số và dấu thanh siêu nhỏ**: Khi vùng chữ trên ảnh gốc vốn bị nén mờ hoặc chỉ cao khoảng 10–15 pixel, phép nội suy khi phóng đại không thể tái tạo chi tiết tần số cao bị mất từ trước, gây ra phần lớn trong số 306 ca nhầm dấu hoặc ký tự tương tự (ví dụ '9' thành '0', dấu 'hỏi' thành 'huyền').
2. **Nhạy cảm của phép lấy cực đại theo từng từ khóa đơn lẻ**: Công thức lấy cực đại $c_q(u) = \max_k \langle \hat{v}_u, \hat{e}_k \rangle$ đôi khi bị chi phối bởi một danh từ chung xuất hiện trên biển hiệu cỡ lớn lân cận (chẳng hạn từ "điện thoại" kéo vùng chú ý sang biển quảng cáo lớn thay vì nhãn "Galaxy Note9" nhỏ). Thay thế phép lấy cực đại bằng cơ chế tổng hợp có trọng số theo độ đặc hiệu của từng từ khóa trong câu hỏi là hướng cải tiến trực tiếp đầy hứa hẹn.
3. **Giới hạn đơn vùng đối với câu hỏi liệt kê đa thực thể**: Việc giữ duy nhất một vùng chữ nhật $R^*$ tối ưu hóa hiệu năng tổng thể trên phần lớn câu hỏi, nhưng khó bao phủ đồng thời nhiều cửa hàng nằm rải rác trên cùng một ảnh toàn cảnh. Nghiên cứu cơ chế chọn đa vùng có điều kiện dừng theo ngưỡng tin cậy không gian sẽ giúp mở rộng khả năng xử lý các câu hỏi liệt kê phức tạp.

---

## 6. Kết luận

Trong báo cáo này, em đã đề xuất và kiểm chứng **FRSA-PBCF**, phương pháp phóng đại cục bộ hoàn toàn không huấn luyện kết hợp giải mã tương phản cho bài toán hỏi đáp văn bản cảnh tiếng Việt. Bằng cách loại bỏ nhiễu độ nổi quang học phi ngữ nghĩa để tập trung thuần túy vào phân phối chú ý từ vựng Lớp-0 chuẩn hóa Bregman, tối ưu hóa vùng chọn theo phân kỳ Poisson–Bregman trên bảng tổng tích 2 chiều, kiểm soát cắt đa ô khớp tỷ lệ qua cổng siêu phân giải Nyquist và giải mã đối chiếu hai luồng theo hình học Fisher–Rao, phương pháp đạt **64.12% Token F1**, **62.19% Substring Match**, **63.16% Composite**, **36.99% Exact Match** và **55.55% ANLS** trên tập 400 ảnh kiểm chuẩn (1,222 câu hỏi), đồng thời cắt giảm mạnh số ca ảo giác ngôn ngữ và cải thiện đồng đều trên mọi loại câu hỏi.

---

## Tài liệu Tham khảo

1. **Banerjee, A., Merugu, S., Dhillon, I. S., & Ghosh, J.** (2005). *Clustering with Bregman Divergences*. Journal of Machine Learning Research (JMLR), 6, 1705–1749.
2. **Beyer, L., Izmailov, P., Kolesnikov, A., Caron, M., Kornblith, S., Zhai, X., Minderer, M., Tschannen, M., Alabdulmohsin, I., & Pavetic, F.** (2023). *FlexiViT: One Model for All Patch Sizes*. In Proceedings of CVPR, 14496–14506. arXiv:2212.08013.
3. **Dehghani, M., Mustafa, B., Djolonga, J., Heek, J., Minderer, M., Caron, M., Steiner, A., Puigcerver, J., Geirhos, R., Alabdulmohsin, I., Oliver, A., Padlewski, P., Gritsenko, A., Lučić, M., & Houlsby, N.** (2023). *Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution*. In Advances in NeurIPS, 36, 2252–2274. arXiv:2307.06304.
4. **Ye, J., Hu, A., Xu, H., Ye, Q., Yan, M., Xu, G., Li, C., Tian, J., Qian, Q., Zhang, J., Jin, Q., He, L., Lin, X., & Huang, F.** (2023). *UReader: Universal OCR-free Visually-situated Language Understanding with Multimodal Large Language Model*. Findings of EMNLP, 2841–2858. arXiv:2310.05126.
5. **Hu, A., Xu, H., Ye, J., Yan, M., Zhang, L., Zhang, B., Li, C., Zhang, J., Jin, Q., Huang, F., & Zhou, J.** (2024). *mPLUG-DocOwl 1.5: Unified Structure Learning for OCR-free Document Understanding*. Findings of EMNLP, 14099–14120. arXiv:2403.12895.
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
