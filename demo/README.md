# FoveaProof Interactive Streamlit Demo

Ứng dụng trình diễn trực quan **FoveaProof** trên bộ dữ liệu **ViTextVQA** (`400` ảnh kiểm chứng / `1,222` câu hỏi, nền đóng băng `5CD-AI/Vintern-1B-v3_5`).

## Các trang chức năng

1. **Interactive Demo:** Minh họa 6 mẫu trình diễn tiêu biểu (`Showcase Presets`) và bộ lọc khám phá toàn bộ 1,222 câu hỏi qua cả 3 giai đoạn (`Focus Map` -> `[Input + Crop] & Mean Image Debiasing` -> `Zoom Confidence Check & Output Consensus`).
2. **Method Architecture:** Tổng quan kiến trúc 3 giai đoạn, sơ đồ chấm điểm phản thực 1 lượt forward (`KV-Cache + Teacher-Forcing`) và 4 siêu tham số khóa (`τ_sal = 0.25`, `p_ctx = 0.60`, `λ_cf = 0.35`, `τ_len = 0.15`).
3. **Benchmark Analytics:** Biểu đồ và bảng đối chứng 14 mô hình / phương pháp (1B–8B), độ ổn định phân tập (`UNSEEN_340` đạt `72.90% F1`) và chẩn đoán trực tiếp từ `results/rel_fovea/predictions.jsonl`.
4. **Live GPU Demo & Sandbox:** Nạp sẵn mô hình `Vintern-1B-v3_5` (`bf16`, giữ nguyên SDPA) để tải ảnh bất kỳ và chạy suy luận FoveaProof trực tiếp trên GPU cục bộ (~1.77 GB VRAM trên RTX 3050 Ti Laptop).

## Cách khởi chạy

Từ thư mục gốc repository:

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

Tùy chọn biến môi trường (nếu muốn trỏ tới đường dẫn dữ liệu tùy chỉnh):

- `FOVEAPROOF_PREDICTIONS`: đường dẫn tới file `predictions.jsonl` (mặc định: `results/rel_fovea/predictions.jsonl`).
- `FOVEAPROOF_IMAGES_DIR`: thư mục chứa ảnh ViTextVQA (mặc định: `data/vitextvqa/st_images`).
- `FOVEAPROOF_PIPELINE_REPO`: thư mục gốc chứa gói `experiments.rel_fovea` (mặc định: thư mục gốc repo).
