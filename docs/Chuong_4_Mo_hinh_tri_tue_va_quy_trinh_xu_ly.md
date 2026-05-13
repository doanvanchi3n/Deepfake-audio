# CHƯƠNG IV: MÔ HÌNH TRÍ TUỆ VÀ QUY TRÌNH XỬ LÝ

Chương này trình bày toàn bộ pipeline từ dữ liệu thô đến mô hình phân loại
audio Real / Fake, cách huấn luyện hai backbone Wav2Vec2 và WavLM, cách
đánh giá và cách tích hợp suy luận vào hệ thống web. Nội dung được rút
gọn phù hợp phạm vi báo cáo và giới hạn độ dài chương.

## 4.1. Thu thập và chuẩn bị dữ liệu

### 4.1.1. Nguồn dữ liệu

Tôi sử dụng bốn nguồn dữ liệu công khai, bổ sung cho nhau về mặt *chất
lượng giọng thật* và *độ đa dạng của audio giả*:

- **TIMIT:** giọng nói thật, chất lượng cao, nhiều speaker và accent khác
nhau; phù hợp làm mẫu “real” sạch.
- **ASVspoof:** tập chuyên cho anti-spoofing; chứa audio giả từ Text-to-Speech
và Voice Conversion, gần với bài toán phát hiện giả mạo trong thực tế.
- **FlashSpeech:** audio synthetic từ các hệ TTS hiện đại, giúp mô hình
tiếp xúc với deepfake “thế hệ mới”.
- **Common Voice:** lượng lớn giọng nói thật đa ngữ, tăng khả năng khái
quát hóa trên miền dữ liệu rộng.

### 4.1.2. Gán nhãn và tổ chức thư mục

Bài toán được mô hình hóa dạng **phân loại nhị phân** với hai nhãn `real`
và `fake`. Các file từ TIMIT và Common Voice được gán nhãn **real**; các
file từ ASVspoof và FlashSpeech được gán nhãn **fake**. Trên Kaggle / máy
huấn luyện, dữ liệu được tổ chức theo thư mục con `real/` và `fake/` (hoặc
tương đương) để dễ đọc batch và kiểm soát cân bằng lớp.

> **Hình 4.1**: *Minh họa cấu trúc thư mục dữ liệu sau khi gộp các nguồn
> (sinh viên chụp màn hình explorer hoặc vẽ sơ đồ cây thư mục).*

### 4.1.3. Thống kê quy mô (tham chiếu báo cáo đồ án)

Theo kết quả thực nghiệm của tôi: tập huấn luyện khoảng **88.000** file
(80%), tập validation khoảng **22.000** file (20%), tập test khoảng
**5.000** file với phân bố khác train để đánh giá khái quát hóa. Con số cụ
thể có thể điều chỉnh theo log thực tế sau khi lọc trùng / loại file lỗi.

> **Bảng 4.1**: *Tóm tắt số lượng file theo nhãn và theo tập train / val /
> test (sinh viên điền số chính xác từ notebook Kaggle).*


| Tập        | Số file (ước lượng) | Ghi chú            |
| ---------- | ------------------- | ------------------ |
| Train      | ~88.000             | 80%                |
| Validation | ~22.000             | 20%                |
| Test       | ~5.000              | Phân bố khác train |


## 4.2. Chiến lược chia dữ liệu

### 4.2.1. Train / Validation / Test

- **Train:** huấn luyện tham số backbone và classifier.
- **Validation:** chọn checkpoint, điều chỉnh early stopping, theo dõi
overfitting.
- **Test:** chỉ dùng **một lần** sau khi khóa toàn bộ siêu tham số, để báo
cáo chỉ số cuối cùng (Accuracy, F1, AUC).

### 4.2.2. Kiểm soát rò rỉ dữ liệu

Để tránh đánh giá lạc quan, tôi hướng tới việc **không để cùng một speaker
hoặc cùng một nguồn sinh giả** xuất hiện đồng thời ở train và test khi có
thể (tùy metadata từng dataset). Khi metadata không đủ, tôi vẫn giữ
chia ngẫu nhiên có seed cố định để tái lập thí nghiệm.

## 4.3. Tiền xử lý tín hiệu âm thanh

Pipeline tiền xử lý thống nhất cho cả train và inference:

1. **Resample** về **16 kHz** — chuẩn của các mô hình SSL tiếng nói.
2. **Chuyển mono** nếu file đa kênh.
3. **Chuẩn hóa biên độ** (chia cho max abs + epsilon) đưa waveform về khoảng
  ổn định.
4. **Cắt hoặc pad** về đúng **4 giây** (64.000 mẫu) để đầu vào có độ dài cố
  định, thuận tiện batching và so sánh công bằng giữa hai mô hình.

Hình 4.2 – Pipeline tiền xử lý tín hiệu âm thanh

> **Hình 4.2**: *Sơ đồ khối pipeline tiền xử lý dùng chung cho huấn luyện và
> suy luận: từ file `.wav` / `.mp3` đến tensor waveform 1D độ dài cố định
> 4 giây @ 16 kHz, sẵn sàng đưa vào Feature Extractor. Ảnh được sinh bằng
> script `scripts/plot_preprocessing_ch4.py`.*

## 4.4. Trích đặc trưng bằng mô hình pretrained

### 4.4.1. Backbone và Feature Extractor

- **Wav2Vec2:** `facebook/wav2vec2-base` (hoặc biến thể tương thích) làm encoder.
- **WavLM:** `microsoft/wavlm-base` làm encoder.

`Wav2Vec2FeatureExtractor` (Hugging Face) được dùng để chuyển waveform đã
chuẩn hóa thành tensor `input_values` phù hợp với backbone tương ứng.

### 4.4.2. Đầu ra hidden states

Sau một lần forward encoder, ta nhận chuỗi hidden states có dạng **[B, T, H]**,
trong đó `B` là batch, `T` là số bước thời gian sau subsampling trong mô
hình, `H` là chiều ẩn (768 với phiên bản *base*).

## 4.5. Kiến trúc phân loại Real / Fake

### 4.5.1. Tổng quan

Kiến trúc gồm ba phần:

1. **Backbone SSL** (Wav2Vec2 hoặc WavLM) — trích biểu diễn cấp cao.
2. **Pooling theo thời gian** — gom chuỗi thành một vector cố định cho mỗi
  clip.
3. **Classifier head** — hai tầng Linear + kích hoạt và dropout.

### 4.5.2. Mean pooling và Standard deviation pooling

Từ `last_hidden_state` kích thước **[B, T, H]**, tôi tính:

- **Mean** theo trục thời gian: vector **[B, H]**.
- **Std** theo trục thời gian: vector **[B, H]**.
- **Nối (concatenate)** hai vector → **[B, 2H]** = **1536** chiều khi H = 768.

Cách pooling này giúp tận dụng cả **mức độ trung bình** và **độ biến thiên**
của biểu diễn theo thời gian, thường hiệu quả cho phân loại clip ngắn.

### 4.5.3. Classifier head

Hai tầng tuyến tính:

- `Linear(1536 → 256)` + **ReLU** + **Dropout 0.3**
- `Linear(256 → 2)` — logits cho hai lớp `real` / `fake`.

Hình 4.3 – Kiến trúc Backbone → Mean+Std → Classifier

> **Hình 4.3**: *Sơ đồ kiến trúc tổng thể mô hình phân loại Real/Fake: đầu
> vào waveform 4 giây → backbone SSL (Wav2Vec2 hoặc WavLM) sinh
> `last_hidden_state` dạng [B, T, H] → pooling Mean và Std theo trục thời
> gian → nối thành vector 1536 chiều → classifier hai tầng (1536→256→2) →
> softmax và nhãn dự đoán. Ảnh được sinh bằng `scripts/plot_architecture_ch4.py`.*

## 4.6. Quy trình huấn luyện mô hình (Training Pipeline)

### 4.6.1. Hàm mất mát và cân bằng lớp

Tôi sử dụng **CrossEntropyLoss** với **class weighting** để giảm thiên lệch
khi tỷ lệ real/fake không hoàn toàn đều nhau.

### 4.6.2. Tối ưu hóa và learning rate

- **Optimizer:** AdamW.
- **Differential learning rate:** backbone fine-tune với **1e-5**, phần
classifier head với **1e-4** — giúp backbone thay đổi chậm, ổn định hơn
so với head mới khởi tạo.

### 4.6.3. Chống overfitting

- **Dropout 0.3** trong classifier.
- **Early stopping** với **patience = 3** dựa trên metric trên tập validation.
- Huấn luyện tối đa **8 epoch**, **batch size = 8** (có thể điều chỉnh theo
GPU Kaggle).

> **Bảng 4.2**: *Tóm tắt siêu tham số huấn luyện (điền lại đúng số từ log
> Kaggle nếu khác).*


| Thành phần     | Giá trị                      |
| -------------- | ---------------------------- |
| Loss           | CrossEntropy + class weights |
| Optimizer      | AdamW                        |
| LR backbone    | 1e-5                         |
| LR head        | 1e-4                         |
| Dropout        | 0.3                          |
| Early stopping | patience = 3                 |
| Epoch tối đa   | 8                            |
| Batch size     | 8                            |


### 4.6.4. Môi trường huấn luyện

Huấn luyện thực hiện trên **Kaggle Notebook** với GPU (T4 / P100), tận dụng
dataset đính kèm sẵn và khả năng lưu checkpoint vào `/kaggle/working/`.

> **Hình 4.4**: *Ảnh chụp màn hình notebook Kaggle hiển thị loss/accuracy
> theo epoch (sinh viên chèn từ TensorBoard hoặc matplotlib).*

## 4.7. Quy trình suy luận (Inference) trong hệ thống web

### 4.7.1. Lưu checkpoint và tải về máy local

Sau khi huấn luyện, tôi lưu checkpoint dạng `.pt` chứa ít nhất:

- `state_dict` của mô hình (backbone + classifier),
- `backbone_name` (ví dụ `microsoft/wavlm-base`),
- `id2label` (ánh xạ 0/1 → `real` / `fake`).

File được đặt trong thư mục `models/` của project và trỏ bằng biến môi
trường `CHECKPOINT_PATH` khi chạy Flask.

### 4.7.2. Pipeline inference cho một file upload

Luồng suy luận trùng với tiền xử lý huấn luyện: đọc file → mono → resample
16 kHz → normalize → pad/cắt 4 giây → feature extractor → forward → softmax
→ nhãn + confidence. Module `infer.py` đóng vai trò tách biệt khỏi giao diện,
giúp tái sử dụng khi triển khai API hoặc CLI.

![Hình 4.5 – Sơ đồ sequence inference: Browser → Flask → infer → model](images/hinh_4_5_sequence_inference.png)

> **Hình 4.5**: *Sơ đồ sequence inference: Browser → Flask → infer → model
> (POST upload, gọi `infer(path)`, forward mô hình, trả dict kết quả, render HTML).*

## 4.8. So sánh và đánh giá hai mô hình

### 4.8.1. Chỉ số đánh giá

Tôi báo cáo **Accuracy**, **F1-score** và **AUC** trên tập test để phản ánh
cả độ chính xác tổng thể và khả năng phân tách hai lớp theo xác suất.

### 4.8.2. Kết quả tham chiếu (theo báo cáo đồ án)

Theo số liệu tôi đã trình bày trong phần kết quả:

- **Wav2Vec2:** Accuracy ≈ **0.9791**, F1 ≈ **0.9785**, AUC ≈ **0.9744**.
- **WavLM:** Accuracy ≈ **0.9992**, F1 ≈ **0.9992**, AUC ≈ **0.9997**.

WavLM cho hiệu năng cao hơn rõ rệt trên cùng pipeline và cùng chiến lược
huấn luyện, phù hợp với nhận định lý thuyết về khả năng học biểu diễn tổng
quát và chống nhiễu tốt hơn.

> **Bảng 4.3**: *Bảng so sánh kết quả test giữa Wav2Vec2 và WavLM.*


| Mô hình  | Accuracy | F1-score | AUC    |
| -------- | -------- | -------- | ------ |
| Wav2Vec2 | 0.9791   | 0.9785   | 0.9744 |
| WavLM    | 0.9992   | 0.9992   | 0.9997 |


### 4.8.3. Confusion matrix

#### Vì sao cần ma trận nhầm lẫn?

**Accuracy**, **F1** và **AUC** cho biết mô hình “tốt chung” đến đâu, nhưng
**không nói rõ lỗi nằm ở loại mẫu nào**. **Confusion matrix** (ma trận nhầm
lẫn) trả lời câu hỏi: *trong số các file thật, bao nhiêu bị đoán nhầm? Trong
số các file fake, bao nhiêu bị đoán nhầm?* — rất hữu ích khi triển khai thực
tế vì hai loại nhầm có **hậu quả khác nhau** (phiền nhiễu người dùng thật so với
để lọt audio giả).

#### Cách đọc nhanh (bài toán 2 lớp: real / fake)

Theo cách vẽ thông dụng khi đánh giá bằng thư viện như scikit-learn:

- **Hàng** = nhãn **thật** trên tập test (ground truth).
- **Cột** = nhãn **mô hình dự đoán**.

> **Bảng 4.4**: *Ma trận 2×2 (real / fake): **hàng** là nhãn thật, **cột** là nhãn
> dự đoán. Các ô mô tả **ý nghĩa**, không phải số liệu đo được trong thực nghiệm của tôi.*

| Nhãn thật (hàng) | Dự đoán: **real** | Dự đoán: **fake** |
| --- | --- | --- |
| Thật là **real** | Đúng (thật → thật) | Sai: thật bị báo nhầm là fake |
| Thật là **fake** | Sai: fake bị coi là thật | Đúng (fake → fake) |

**Ghi nhớ một dòng:** hai ô trên **đường chéo** (real→real và fake→fake) là
**đoán đúng**; hai ô **còn lại** là **đoán sai**, mỗi ô là một kiểu nhầm khác
nhau.

> **Bảng 4.5**: *Hai ô sai và gợi ý hệ quả khi triển khai (diễn giải khái niệm).*

| Ô sai (thật → dự đoán) | Ý nghĩa ngắn gọn | Gợi ý khi đánh giá hệ thống |
| --- | --- | --- |
| **real** → **fake** | Báo động nhầm lên audio thật | Dễ làm phiền người dùng hợp lệ, tăng kiểm tra thủ công |
| **fake** → **real** | Bỏ sót audio giả | Rủi ro “để lọt” mẫu đáng ngờ nếu cần bắt deepfake |

#### So sánh Wav2Vec2 và WavLM

Khi trình bày, tôi nên:

1. Dùng **cùng tập test** và **cùng pipeline** tiền xử lý cho cả hai mô hình.
2. Vẽ **hai ma trận cạnh nhau** (Wav2Vec2 | WavLM), cùng thứ tự nhãn và cùng
   cách tô màu / chuẩn hóa để độc giả soi trực tiếp.
3. Nếu số mẫu hai lớp không cân bằng, có thể thêm phiên bản **chuẩn hóa theo
   hàng** (mỗi hàng cộng 100%) để dễ so sánh *tỉ lệ* lỗi trên từng lớp thật.

Từ ma trận có thể suy ra **Precision / Recall** theo từng lớp và đối chiếu lại
**F1** đã nêu ở mục 4.8.2. Với số liệu tham chiếu trong đề tài, **WavLM** có xu
hướng tập trung gần như toàn bộ mẫu trên **đường chéo** (lỗi rất thưa), còn
**Wav2Vec2** thường còn thấy rõ một lượng nhỏ mẫu rơi vào **hai ô sai** — điều
này khớp với việc Accuracy / F1 / AUC của Wav2Vec2 thấp hơn một chút so với
WavLM.

> **Hình 4.6** và **Hình 4.7** (khi hoàn thiện báo cáo): confusion matrix trên
> tập test cho Wav2Vec2 và WavLM; nên giữ cùng layout và quy ước hàng/cột như
> **Bảng 4.4** để độc giả không phải “xoay đầu” khi đọc.

## 4.9. Kết chương 4

Chương 4 đã mô tả trọn vẹn pipeline dữ liệu → tiền xử lý → backbone SSL →
pooling → classifier → huấn luyện → đánh giá → suy luận trong ứng dụng.
Hai mô hình Wav2Vec2 và WavLM được huấn luyện trong cùng điều kiện; kết quả
cho thấy **WavLM vượt trội** trên các chỉ số đã chọn. Chương 5 sẽ trình bày
triển khai ứng dụng, demo giao diện và đánh giá hiệu năng hệ thống thực
nghiệm (thời gian phản hồi, giới hạn triển khai).