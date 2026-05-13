# CHƯƠNG III: PHÂN TÍCH BÀI TOÁN VÀ THIẾT KẾ HỆ THỐNG

Chương 3 tập trung vào việc phân tích yêu cầu của bài toán phát hiện audio
deepfake, từ đó thiết kế kiến trúc tổng thể của hệ thống ứng dụng web.
Chương được chia thành các phần chính: phân tích hệ thống bằng UML (use
case, activity, sequence, state), phân tích yêu cầu người dùng, kiến trúc
tổng thể, quy trình xử lý audio, thiết kế lưu trữ và thiết kế giao diện
người dùng. Đây là cầu nối quan trọng giữa phần lý thuyết ở chương 2 và
phần xây dựng mô hình – triển khai ở các chương tiếp theo.

## 3.1. Phân tích hệ thống

### 3.1.1. Xác định yêu cầu chức năng và phi chức năng

#### a) Yêu cầu chức năng

Hệ thống cần đáp ứng các chức năng cốt lõi sau:

- **FR1 – Tải lên file audio:** người dùng có thể chọn file âm thanh định
  dạng `.wav` hoặc `.mp3` từ máy tính và tải lên hệ thống.
- **FR2 – Kiểm tra hợp lệ file:** hệ thống kiểm tra loại file, dung lượng,
  định dạng để đảm bảo file đầu vào hợp lệ trước khi xử lý.
- **FR3 – Tiền xử lý audio:** hệ thống tự động chuẩn hóa audio (resample 16
  kHz, mono, độ dài 4 giây) trước khi đưa vào mô hình.
- **FR4 – Dự đoán Real / Fake:** hệ thống chạy mô hình AI (WavLM hoặc
  Wav2Vec2) để phân loại audio thành nhãn `real` hoặc `fake`.
- **FR5 – Hiển thị kết quả:** hệ thống hiển thị nhãn dự đoán và độ tin cậy
  (confidence) cho người dùng.
- **FR6 – Lựa chọn mô hình (mở rộng):** trong tương lai, người dùng có thể
  chọn giữa hai mô hình WavLM và Wav2Vec2 để so sánh.
- **FR7 – Lưu lịch sử suy luận (mở rộng):** lưu lại file đã tải lên cùng
  kết quả để phục vụ phân tích sau này.

#### b) Yêu cầu phi chức năng

- **NFR1 – Tốc độ phản hồi:** thời gian xử lý một file audio 4 giây không
  vượt quá 5 giây trên CPU phổ thông, hoặc dưới 1 giây trên GPU.
- **NFR2 – Độ chính xác:** mô hình đạt accuracy ≥ 95% và F1-score ≥ 95%
  trên tập kiểm thử.
- **NFR3 – Tính dễ sử dụng:** giao diện đơn giản, thao tác tối đa 2 bước
  (chọn file → bấm Analyze).
- **NFR4 – Tính ổn định:** hệ thống không bị treo khi gặp file đầu vào lỗi;
  cần có cơ chế xử lý ngoại lệ.
- **NFR5 – Khả năng mở rộng:** kiến trúc cho phép dễ dàng thêm mô hình mới
  bằng cách thay đổi biến môi trường `CHECKPOINT_PATH`.
- **NFR6 – Tính tương thích:** chạy được trên cả Windows, Linux và macOS;
  giao diện web tương thích các trình duyệt phổ biến (Chrome, Edge,
  Firefox, Safari).

![Bảng 3.1 – Tổng hợp các yêu cầu chức năng và phi chức năng](images/bang_3_1_yeu_cau_he_thong.png)

> **Bảng 3.1**: *Tổng hợp toàn bộ 7 yêu cầu chức năng (FR1–FR7) và 6 yêu
> cầu phi chức năng (NFR1–NFR6) của hệ thống phát hiện audio deepfake.
> Cột Mức ưu tiên được tô màu để dễ phân biệt: đỏ – Cao, cam – Trung bình,
> xanh – Thấp. Đây là cơ sở để triển khai các thành phần ở những chương
> tiếp theo.*

### 3.1.2. Biểu đồ Use Case

Hệ thống có **một tác nhân chính** là *Người dùng (User)* — người tải audio
lên và xem kết quả phân loại. Trong phiên bản mở rộng, *Quản trị viên
(Admin)* có thể đảm nhiệm vai trò vận hành, theo dõi log, thay đổi mô hình.

Các use case chính:

- **UC1**: Tải lên file audio.
- **UC2**: Xem kết quả phân loại.
- **UC3**: Chọn mô hình (mở rộng).
- **UC4**: Xem lịch sử suy luận (mở rộng).
- **UC5**: Quản lý mô hình AI (Admin).
- **UC6**: Theo dõi log hệ thống (Admin).

> **Hình 3.1**: *Biểu đồ Use Case của hệ thống (sinh viên vẽ sơ đồ với 2
> actor: User và Admin, kèm các use case nêu trên).*

Mã Mermaid để render (paste vào https://mermaid.live):

```mermaid
flowchart LR
    User((User))
    Admin((Admin))

    UC1[UC1: Tải file audio]
    UC2[UC2: Xem kết quả]
    UC3[UC3: Chọn mô hình]
    UC4[UC4: Xem lịch sử]
    UC5[UC5: Quản lý mô hình]
    UC6[UC6: Theo dõi log]

    User --- UC1
    User --- UC2
    User --- UC3
    User --- UC4
    Admin --- UC5
    Admin --- UC6
```

### 3.1.3. Đặc tả Use Case chính

Phần này đặc tả chi tiết các use case quan trọng nhất.

#### Use Case UC1 – Tải lên file audio

| Mục | Nội dung |
|---|---|
| Mã use case | UC1 |
| Tên | Tải lên file audio |
| Tác nhân chính | Người dùng (User) |
| Mục tiêu | Đưa file audio cần kiểm tra vào hệ thống. |
| Điều kiện vào | Người dùng đã truy cập trang chủ ứng dụng. |
| Điều kiện ra (thành công) | File audio được lưu vào server và sẵn sàng để phân loại. |
| Điều kiện ra (thất bại) | File không hợp lệ → hệ thống báo lỗi. |
| Luồng chính | 1. Người dùng bấm nút *Choose File*.<br>2. Hệ thống mở cửa sổ chọn file.<br>3. Người dùng chọn 1 file `.wav` hoặc `.mp3`.<br>4. Hệ thống hiển thị tên file đã chọn.<br>5. Người dùng bấm nút *Analyze*. |
| Luồng phụ A1 | 3a. File không đúng định dạng → hệ thống không cho phép chọn. |
| Luồng phụ A2 | 5a. File rỗng / lỗi → hệ thống hiển thị thông báo *Invalid file*. |

#### Use Case UC2 – Xem kết quả phân loại

| Mục | Nội dung |
|---|---|
| Mã use case | UC2 |
| Tên | Xem kết quả phân loại |
| Tác nhân chính | Người dùng |
| Mục tiêu | Nhận được nhãn `real` / `fake` cùng độ tin cậy. |
| Điều kiện vào | File audio đã được upload thành công. |
| Luồng chính | 1. Hệ thống tiền xử lý audio (resample, normalize, cắt/pad).<br>2. Hệ thống đưa audio qua mô hình AI.<br>3. Mô hình trả về logits → softmax → label + confidence.<br>4. Hệ thống render kết quả trên giao diện. |
| Luồng phụ | 2a. Mô hình lỗi → hiển thị `Server Error 500`. |

#### Use Case UC3 – Chọn mô hình (mở rộng)

| Mục | Nội dung |
|---|---|
| Mã use case | UC3 |
| Tên | Chọn mô hình AI |
| Tác nhân chính | Người dùng |
| Mục tiêu | Lựa chọn mô hình giữa WavLM và Wav2Vec2 trước khi phân loại. |
| Luồng chính | 1. Người dùng chọn mô hình từ dropdown.<br>2. Hệ thống cập nhật `CHECKPOINT_PATH`.<br>3. Inference engine reload checkpoint tương ứng (nếu cần). |

![Bảng 3.2 – Tóm tắt các use case còn lại (UC4–UC6)](images/bang_3_2_tom_tat_use_case.png)

> **Bảng 3.2**: *Bảng tổng hợp tóm tắt các use case còn lại của hệ thống –
> UC4 (xem lịch sử suy luận, dành cho người dùng mở rộng), UC5 (quản lý
> mô hình AI) và UC6 (theo dõi log hệ thống) dành cho Admin. Bảng trình bày
> các trường rút gọn: Mã, Tên, Tác nhân, Mục tiêu và Luồng chính. Các use
> case này không thuộc phạm vi triển khai bắt buộc của đề tài, nhưng được
> đặc tả để phục vụ giai đoạn mở rộng trong tương lai.*

### 3.1.4. Biểu đồ hoạt động (Activity Diagrams)

#### Activity 1: Quy trình phân loại audio

> **Hình 3.2**: *Biểu đồ hoạt động cho luồng phân loại audio từ lúc người
> dùng tải file đến khi nhận kết quả.*

Mã Mermaid:

```mermaid
flowchart TD
    A([Bắt đầu]) --> B[Người dùng chọn file audio]
    B --> C{File hợp lệ?}
    C -- Không --> D[Báo lỗi định dạng]
    D --> Z([Kết thúc])
    C -- Có --> E[Upload file lên server]
    E --> F[Tiền xử lý audio<br/>resample 16kHz, mono, 4s]
    F --> G[Feature Extractor]
    G --> H[Mô hình AI<br/>WavLM hoặc Wav2Vec2]
    H --> I[Softmax → Label + Confidence]
    I --> J[Trả kết quả về Frontend]
    J --> K[Hiển thị Prediction]
    K --> Z
```

#### Activity 2: Quy trình quản lý mô hình của Admin (mở rộng)

> **Hình 3.3**: *Biểu đồ hoạt động cho quy trình Admin cập nhật / thay đổi
> checkpoint của mô hình AI trong hệ thống.*

```mermaid
flowchart TD
    A([Bắt đầu]) --> B[Admin upload checkpoint .pt mới]
    B --> C{Checkpoint hợp lệ?}
    C -- Không --> D[Báo lỗi & giữ checkpoint cũ]
    D --> Z([Kết thúc])
    C -- Có --> E[Lưu vào thư mục models/]
    E --> F[Cập nhật biến CHECKPOINT_PATH]
    F --> G[Khởi động lại Flask app]
    G --> H[Kiểm tra inference mẫu]
    H --> Z
```

### 3.1.5. Biểu đồ tuần tự (Sequence Diagrams)

#### Sequence 1: Luồng phân loại 1 file audio

> **Hình 3.4**: *Biểu đồ tuần tự minh họa các thông điệp trao đổi giữa
> Client (trình duyệt), Flask Server, Inference Engine, và Mô hình AI khi
> người dùng phân loại một file audio.*

```mermaid
sequenceDiagram
    actor U as User (Browser)
    participant W as Flask Server
    participant I as Inference Engine
    participant M as Model (WavLM / Wav2Vec2)

    U->>W: POST / (multipart audio file)
    W->>W: Lưu file vào uploads/
    W->>I: infer(path)
    I->>I: preprocess() - resample, normalize, pad
    I->>M: forward(input_values)
    M-->>I: logits [B, 2]
    I->>I: softmax → label + score
    I-->>W: {label, score, probs}
    W-->>U: Render index.html với result
```

#### Sequence 2: Luồng khởi động ứng dụng

> **Hình 3.5**: *Biểu đồ tuần tự cho quá trình khởi động Flask app: load
> checkpoint, build kiến trúc mô hình và sẵn sàng phục vụ request.*

```mermaid
sequenceDiagram
    actor S as System
    participant A as app.py
    participant F as infer.py
    participant H as HuggingFace Hub
    participant CK as Checkpoint .pt

    S->>A: python app.py
    A->>F: import infer
    F->>CK: torch.load(checkpoint)
    F->>H: AutoModel.from_pretrained(backbone)
    H-->>F: backbone weights (cached)
    F->>F: load_state_dict(custom head)
    F-->>A: model ready (eval mode)
    A->>A: Flask.run(port=5000)
    A-->>S: Server listening
```

### 3.1.6. Biểu đồ trạng thái (State Diagrams)

> **Hình 3.6**: *Biểu đồ trạng thái của một phiên xử lý audio trong hệ
> thống, từ trạng thái khởi tạo đến khi trả về kết quả.*

```mermaid
stateDiagram-v2
    [*] --> Idle: Người dùng truy cập trang chủ
    Idle --> FileSelected: Chọn file audio
    FileSelected --> Uploading: Bấm Analyze
    Uploading --> Preprocessing: Upload xong
    Preprocessing --> Inferencing: Audio sẵn sàng
    Inferencing --> ShowingResult: Trả về logits
    Inferencing --> ErrorState: Model lỗi
    ShowingResult --> Idle: Người dùng phân tích tiếp
    ErrorState --> Idle: Người dùng làm lại
    Idle --> [*]: Đóng trình duyệt
```

## 3.2. Phân tích yêu cầu người dùng

Hệ thống được thiết kế phục vụ hai đối tượng chính:

### 3.2.1. Người dùng cuối (User)

Người dùng cuối là cá nhân, nhà báo, nhà sáng tạo nội dung, nhân viên ngân
hàng/bảo mật cần nhanh chóng kiểm tra một file audio xem có bị tổng hợp
nhân tạo hay không. Yêu cầu cụ thể:

- **Đơn giản, dễ dùng:** không cần kiến thức kỹ thuật, chỉ cần biết upload
  file và đọc kết quả.
- **Trực quan:** nhãn kết quả phải rõ ràng (Real hoặc Fake), có kèm độ
  tin cậy bằng số.
- **Nhanh:** thời gian phân loại ngắn (vài giây).
- **Hỗ trợ định dạng phổ biến:** `.wav`, `.mp3`.
- **Đa nền tảng:** sử dụng được trên trình duyệt máy tính và điện thoại.

### 3.2.2. Quản trị viên / Nhà nghiên cứu (Admin)

Đây là đối tượng vận hành hệ thống, thường là nhà nghiên cứu hoặc kỹ sư AI. Yêu
cầu:

- **Quản lý mô hình:** dễ dàng cập nhật, thay đổi checkpoint khi train mô
  hình mới.
- **Quan sát log:** theo dõi log inference để phát hiện sự cố.
- **Đánh giá hiệu năng:** xem các chỉ số accuracy, F1, AUC trên dữ liệu
  test, hỗ trợ chạy lại để so sánh hai mô hình WavLM và Wav2Vec2.
- **Bảo trì hệ thống:** kiểm tra dung lượng `uploads/`, dọn dẹp file cũ.

## 3.3. Kiến trúc tổng thể hệ thống

### 3.3.1. Sơ đồ kiến trúc hệ thống

Hệ thống được thiết kế theo mô hình **3 tầng (3-tier)** đơn giản, phù hợp
quy mô đề tài:

- **Tầng trình bày (Presentation Layer):** giao diện web HTML/CSS/JS.
- **Tầng ứng dụng (Application Layer):** Flask server xử lý request, gọi
  inference engine.
- **Tầng AI (Inference Layer):** Inference engine sử dụng PyTorch +
  Transformers, load mô hình WavLM/Wav2Vec2.

> **Hình 3.7**: *Sơ đồ kiến trúc tổng thể hệ thống (sinh viên vẽ block
> diagram thể hiện 3 tầng cùng các thành phần phụ trợ: filesystem để lưu
> file upload và checkpoint).*

```mermaid
flowchart TB
    subgraph Client[Client]
        BR[Trình duyệt<br/>HTML / CSS / JS]
    end

    subgraph Server[Application Layer]
        FL[Flask App<br/>app.py]
        UP[uploads/<br/>thư mục lưu audio tạm]
    end

    subgraph AI[Inference Layer]
        INF[Inference Engine<br/>infer.py]
        CK[Checkpoint<br/>models/*.pt]
        HF[Hugging Face Hub<br/>backbone weights]
    end

    BR -- HTTP POST audio --> FL
    FL -- save file --> UP
    FL -- infer(path) --> INF
    INF -- load --> CK
    INF -- load backbone --> HF
    INF -- result --> FL
    FL -- render HTML --> BR
```

### 3.3.2. Vai trò từng thành phần

- **Trình duyệt (Client):** hiển thị giao diện, cho phép người dùng tải
  file và xem kết quả. Sử dụng HTML chuẩn + CSS thuần + JS đơn giản, không
  cần framework lớn.
- **Flask App (`app.py`):** đóng vai trò Application Server. Tiếp nhận
  request HTTP, lưu file, gọi inference, render template trả về cho client.
- **Inference Engine (`infer.py`):** lớp trừu tượng giữa Flask và mô hình
  AI. Đảm nhiệm việc preprocess audio, gọi forward pass của mô hình,
  chuyển logits thành label + confidence.
- **Filesystem `uploads/`:** lưu tạm file audio người dùng upload phục vụ
  inference; có thể được dọn định kỳ.
- **Checkpoint `.pt`:** file weight của mô hình đã train trên Kaggle. Có
  thể swap giữa WavLM và Wav2Vec2 mà không cần thay đổi mã nguồn.
- **Hugging Face Hub:** cung cấp backbone pretrained (`microsoft/wavlm-base`
  hoặc `facebook/wav2vec2-base`). Lần đầu chạy sẽ download, các lần sau
  cache local.

## 3.4. Quy trình xử lý audio trên hệ thống

### 3.4.1. Luồng dữ liệu

Luồng dữ liệu của hệ thống được mô tả qua 7 bước:

1. **Người dùng chọn file** từ máy tính qua giao diện web.
2. **Trình duyệt gửi HTTP POST** kèm file audio dưới dạng
   `multipart/form-data` đến endpoint `/`.
3. **Flask nhận file**, lưu vào thư mục `uploads/`.
4. **Inference Engine đọc file** bằng `soundfile` / `torchaudio`, thực hiện
   tiền xử lý (resample 16 kHz, mono, normalize, pad/truncate 4s).
5. **Feature Extractor** chuyển waveform thành `input_values` tương thích
   với mô hình.
6. **Mô hình AI** (WavLM hoặc Wav2Vec2 + classifier head) forward để sinh
   logits, sau đó áp dụng softmax để ra xác suất hai lớp `real` / `fake`.
7. **Flask render template** `index.html` với kết quả trả về cho người
   dùng.

### 3.4.2. Quy trình sử dụng từ góc nhìn người dùng

Từ phía người dùng, toàn bộ quy trình chỉ gồm 3 thao tác đơn giản:

- **Bước 1:** Truy cập đường dẫn `http://<server>:<port>/`.
- **Bước 2:** Bấm *Choose File*, chọn file audio cần kiểm tra rồi bấm
  *Analyze*.
- **Bước 3:** Xem kết quả `Prediction: real/fake (confidence: 0.xx)` hiển
  thị ngay phía dưới khu vực upload.

![Hình 3.8 – Sơ đồ flow 3 bước sử dụng hệ thống](images/hinh_3_8_user_flow.png)

> **Hình 3.8**: *Sơ đồ flow đơn giản hóa 3 bước người dùng tương tác với hệ
> thống Fake Audio Detector. (Bước 1) Trang chủ – người dùng chọn file
> `.wav` / `.mp3` và bấm Analyze; (Bước 2) Trạng thái xử lý – hệ thống
> tiền xử lý audio và chạy mô hình AI; (Bước 3) Trang kết quả – hiển thị
> nhãn Real / Fake kèm độ tin cậy. Ảnh được sinh tự động bằng script
> `scripts/plot_user_flow.py`, sử dụng Chrome headless render thật giao
> diện từ template Flask.*

## 3.5. Thiết kế lưu trữ file âm thanh và metadata

Hệ thống ở quy mô demo không sử dụng cơ sở dữ liệu quan hệ. Thay vào đó,
sử dụng filesystem cục bộ để lưu trữ:

- **`uploads/`:** lưu tạm file audio người dùng upload. File có tên giống
  tên gốc; trong phiên bản mở rộng có thể thêm UUID + timestamp để tránh
  trùng lặp.
- **`models/`:** lưu các checkpoint `.pt` đã train. Đặt tên rõ ràng theo
  backbone, ví dụ `deepfake_wavlm.pt`, `deepfake_wav2vec2.pt`.
- **Logs (mở rộng):** trong phiên bản nâng cao, có thể lưu thêm file log
  dạng JSON / SQLite chứa các trường: `filename`, `timestamp`, `model`,
  `predicted_label`, `confidence`. Cấu trúc bảng đề xuất:

| Cột | Kiểu | Mô tả |
|---|---|---|
| id | INTEGER PRIMARY KEY | Khóa chính tự tăng |
| filename | TEXT | Tên file gốc |
| upload_at | DATETIME | Thời điểm upload |
| model_name | TEXT | Tên backbone (wavlm-base / wav2vec2-base) |
| predicted_label | TEXT | real / fake |
| confidence | REAL | xác suất [0, 1] |
| processing_ms | INTEGER | Thời gian xử lý (ms) |

> **Bảng 3.3**: *Cấu trúc bảng log inference (đề xuất cho phiên bản mở
> rộng có cơ sở dữ liệu).*

## 3.6. Thiết kế giao diện ứng dụng web

### 3.6.1. Nguyên tắc thiết kế

Giao diện được thiết kế theo 4 nguyên tắc:

- **Minimalist (tối giản):** mỗi màn hình chỉ có 1–2 hành động chính, tránh
  rối mắt.
- **Trực quan (intuitive):** sử dụng icon và màu sắc gợi nhớ (xanh = an
  toàn / real, đỏ = cảnh báo / fake).
- **Đáp ứng (responsive):** card layout co dãn theo kích thước cửa sổ, hỗ
  trợ cả desktop và mobile.
- **Phản hồi rõ ràng (feedback):** sau khi bấm Analyze, hệ thống nên hiển
  thị trạng thái xử lý hoặc kết quả ngay.

### 3.6.2. Giao diện trang chủ và trang upload

Giao diện trang chủ chính là điểm tiếp xúc đầu tiên với người dùng. Bố
cục:

- Tiêu đề lớn ở giữa: *Fake Audio Detector* kèm icon 🎙.
- Card trắng nổi bật trên background gradient.
- Hai phần tử tương tác: nút *Choose File* dạng pill, nút *Analyze* dạng
  primary button.
- Vùng hiển thị tên file sau khi chọn để tạo phản hồi tức thời.

> **Hình 3.9**: *Ảnh chụp màn hình trang chủ Fake Audio Detector (sử dụng
> Hình 2.5a đã được sinh ra ở chương 2).*

### 3.6.3. Giao diện hiển thị kết quả phân loại

Sau khi người dùng bấm Analyze, hệ thống render lại trang với khu vực
`.result` xuất hiện. Khu vực này hiển thị:

- Nhãn `Prediction: real` hoặc `Prediction: fake` chữ đậm.
- Độ tin cậy dưới dạng `confidence: 0.xxxx`.
- Trong phiên bản nâng cao, có thể bổ sung **progress bar** hai chiều cho
  hai xác suất `real` và `fake` để minh họa độ chênh lệch.

> **Hình 3.10**: *Giao diện ứng dụng sau khi đã có kết quả phân loại (sử
> dụng Hình 2.5b đã được sinh ra ở chương 2).*

### 3.6.4. Sơ đồ điều hướng (Navigation)

Vì hệ thống chỉ là ứng dụng đơn trang (single page), sơ đồ điều hướng cực
kỳ đơn giản:

```mermaid
flowchart LR
    A[Trang chủ /] -->|Submit Form| A
    A -->|GET /static/styles.css| CSS[Static CSS]
```

Tất cả tương tác đều diễn ra trên cùng URL `/` thông qua HTTP GET
(hiển thị trang) và POST (gửi file để phân loại). Điều này giảm phức tạp,
phù hợp với phạm vi demo.

## 3.7. Kết luận chương 3

Chương 3 đã trình bày toàn bộ quá trình phân tích và thiết kế hệ thống
phát hiện audio deepfake. Cụ thể, chương đã:

- Xác định 7 yêu cầu chức năng và 6 yêu cầu phi chức năng làm nền tảng
  cho việc thiết kế.
- Mô hình hóa hệ thống bằng các biểu đồ UML: use case, sequence, activity
  và state, qua đó làm rõ luồng nghiệp vụ giữa người dùng và hệ thống.
- Phân tích nhu cầu của hai đối tượng người dùng chính: người dùng cuối và quản
  trị viên / nhà nghiên cứu.
- Thiết kế kiến trúc 3 tầng đơn giản nhưng đầy đủ, gồm tầng Client, tầng
  Application (Flask) và tầng AI (Inference Engine), kèm theo cơ chế lưu
  trữ filesystem cho phép swap mô hình dễ dàng qua biến môi trường
  `CHECKPOINT_PATH`.
- Mô tả luồng dữ liệu và quy trình sử dụng theo cả góc nhìn hệ thống lẫn
  góc nhìn người dùng, kèm thiết kế giao diện trực quan, tối giản.

Trên cơ sở thiết kế này, chương 4 sẽ đi sâu vào việc xây dựng mô hình trí
tuệ, bao gồm: chuẩn bị dữ liệu từ bốn nguồn (TIMIT, ASVspoof, FlashSpeech,
Common Voice), kiến trúc backbone + pooling + classifier, chiến lược
huấn luyện, và pipeline inference được tích hợp vào hệ thống web.

---

### Phụ lục chương 3: Hướng dẫn render các biểu đồ Mermaid

Tất cả mã `mermaid` trong chương này có thể được render thành ảnh PNG/SVG
phục vụ chèn vào báo cáo Word bằng một trong các cách sau:

- **Cách 1:** Truy cập <https://mermaid.live>, dán mã, bấm *Actions →
  Download PNG*.
- **Cách 2:** Cài plugin *Markdown Preview Mermaid Support* trong VS Code
  / Cursor để xem trực tiếp trong editor.
- **Cách 3:** Cài CLI `npm install -g @mermaid-js/mermaid-cli` và chạy
  `mmdc -i diagram.mmd -o diagram.png`.

Khi nộp báo cáo Word, hãy xuất từng biểu đồ thành ảnh PNG và đặt vào các
vị trí `Hình 3.1` → `Hình 3.10` theo đúng caption đã ghi trong chương.
