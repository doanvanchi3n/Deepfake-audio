# CHƯƠNG II: CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG

Chương này trình bày những kiến thức nền tảng cần thiết để hiểu và xây dựng
hệ thống phát hiện audio deepfake. Trước hết, đề tài giới thiệu về ngôn ngữ
lập trình Python và các đặc điểm khiến nó trở thành lựa chọn hàng đầu cho
các bài toán học sâu. Tiếp theo, chương trình bày tổng quan về tín hiệu âm
thanh số, bài toán phát hiện audio deepfake, và đặc biệt là hai mô hình
Self-Supervised Learning – Wav2Vec2 và WavLM – sẽ được sử dụng làm backbone
trong hệ thống. Cuối cùng, các công nghệ và thư viện hỗ trợ triển khai hệ
thống cũng được giới thiệu chi tiết.

## 2.1. Giới thiệu về ngôn ngữ lập trình Python

### 2.1.1. Tổng quan về Python

Python là một ngôn ngữ lập trình bậc cao, đa mục đích, được Guido van Rossum
phát triển và công bố lần đầu vào năm 1991. Python được thiết kế với triết lý
nhấn mạnh tính dễ đọc của mã nguồn, cú pháp ngắn gọn và rõ ràng, giúp lập
trình viên có thể tập trung vào việc giải quyết vấn đề thay vì các chi tiết
kỹ thuật của ngôn ngữ.

Hiện nay, Python là một trong những ngôn ngữ phổ biến nhất thế giới, đặc biệt
trong các lĩnh vực khoa học dữ liệu, trí tuệ nhân tạo, học máy, học sâu và xử
lý ngôn ngữ tự nhiên. Theo các bảng xếp hạng của TIOBE và IEEE Spectrum,
Python liên tục đứng trong nhóm đầu về mức độ sử dụng trong nhiều năm liền.

> **Hình 2.1**: *Xếp hạng các ngôn ngữ lập trình phổ biến theo TIOBE (ảnh
> minh họa từ trang chủ TIOBE Index – sinh viên chèn ảnh chụp màn hình.)*

### 2.1.2. Các đặc điểm nổi bật

Python sở hữu một số đặc điểm nổi bật khiến nó phù hợp với các bài toán
nghiên cứu và phát triển trong lĩnh vực AI:

- **Cú pháp đơn giản, dễ học:** sử dụng thụt lề (indentation) thay vì dấu
  ngoặc, mã nguồn ngắn gọn và gần với ngôn ngữ tự nhiên.
- **Tính đa nền tảng:** chạy được trên Windows, Linux, macOS mà không cần
  thay đổi mã nguồn.
- **Hệ sinh thái thư viện phong phú:** có hàng nghìn thư viện chuyên dụng
  cho khoa học dữ liệu (NumPy, Pandas), học máy (scikit-learn), học sâu
  (PyTorch, TensorFlow), xử lý âm thanh (librosa, torchaudio), và web
  framework (Flask, Django, FastAPI).
- **Cộng đồng lớn mạnh:** đông đảo nhà phát triển, dễ tìm tài liệu, ví dụ
  và sự hỗ trợ.
- **Tích hợp tốt với các công cụ nghiên cứu:** Jupyter Notebook, Google
  Colab, Kaggle Notebook đều dựa trên Python, hỗ trợ trực quan kết quả và
  chia sẻ thí nghiệm thuận tiện.

### 2.1.3. Vai trò của Python trong xử lý tín hiệu âm thanh và Deep Learning

Trong lĩnh vực xử lý tín hiệu âm thanh và học sâu, Python đóng vai trò trung
tâm nhờ kết hợp được nhiều thành phần quan trọng trong cùng một ngôn ngữ:

- Các thư viện xử lý số liệu hiệu năng cao (NumPy, SciPy) viết bằng C/C++
  nhưng cung cấp giao diện Python tiện dụng.
- Các thư viện học sâu như PyTorch và TensorFlow cho phép định nghĩa mạng
  nơ-ron, huấn luyện trên GPU và triển khai mô hình một cách dễ dàng.
- Các thư viện xử lý âm thanh chuyên biệt như `torchaudio`, `librosa`,
  `soundfile` hỗ trợ đọc/ghi audio, resample, tính spectrogram, MFCC, v.v.
- Khả năng kết nối Python với các framework triển khai web (Flask, FastAPI)
  giúp đưa mô hình AI từ phòng thí nghiệm ra sản phẩm thực tế chỉ với một
  vài chục dòng code.

### 2.1.4. Ứng dụng của Python trong đề tài

Trong đề tài, Python được sử dụng xuyên suốt từ giai đoạn nghiên cứu đến
triển khai:

- Tiền xử lý audio (resample, normalize, cắt/pad).
- Huấn luyện hai mô hình Wav2Vec2 và WavLM trên Kaggle Notebook.
- Đánh giá mô hình bằng các chỉ số Accuracy, F1-score, AUC.
- Xây dựng module suy luận (`infer.py`) và server web (`app.py`) bằng Flask.
- Trả về kết quả phân loại Real / Fake trên giao diện người dùng.

## 2.2. Tổng quan về xử lý tín hiệu âm thanh (Audio Processing)

### 2.2.1. Khái niệm waveform, sample rate, kênh âm thanh

Tín hiệu âm thanh trong máy tính được biểu diễn dưới dạng **waveform** – một
chuỗi các giá trị số rời rạc thể hiện biên độ sóng âm theo thời gian. Ba khái
niệm quan trọng nhất khi làm việc với audio số bao gồm:

- **Sample rate (tần số lấy mẫu):** số mẫu được lấy trong mỗi giây, đơn vị
  Hz. Các giá trị phổ biến là 8 kHz (điện thoại), 16 kHz (chuẩn cho các mô
  hình tiếng nói), 22.05 kHz, 44.1 kHz (chất lượng CD), 48 kHz (chuẩn studio).
- **Bit depth (độ sâu bit):** số bit dùng để biểu diễn mỗi mẫu (thường 16
  bit hoặc 32 bit float).
- **Channel (kênh):** số luồng tín hiệu. Mono là 1 kênh, stereo là 2 kênh,
  ngoài ra còn có multi-channel như 5.1 surround.

![Hình 2.2 – So sánh waveform giữa audio thật và audio deepfake](images/hinh_2_2_waveform_real_vs_fake.png)

> **Hình 2.2**: *Biểu diễn waveform của một audio thật (Real) và một audio
> deepfake (Fake) sau khi chuẩn hóa biên độ và resample về 16 kHz, độ dài
> 4 giây. Trục hoành biểu diễn thời gian (giây), trục tung biểu diễn biên
> độ tín hiệu trong khoảng [-1, 1]. Ảnh được sinh ra bằng script
> `scripts/plot_waveform.py` từ hai file mẫu `uploads/real.wav` và
> `uploads/fake.wav`.*

### 2.2.2. Các bước tiền xử lý tín hiệu âm thanh

Để đảm bảo audio đầu vào tương thích với mô hình huấn luyện, đề tài áp dụng
một quy trình tiền xử lý thống nhất gồm các bước:

1. **Đọc file audio:** sử dụng `torchaudio.load()` để đọc file `.wav` hoặc
   `.mp3` thành tensor 2 chiều `[channels, time]`.
2. **Chuyển stereo → mono:** lấy trung bình theo trục kênh nếu file có nhiều
   kênh.
3. **Resample:** chuyển sample rate về 16 kHz – giá trị chuẩn cho các mô
   hình Wav2Vec2 và WavLM.
4. **Normalize:** chia toàn bộ waveform cho giá trị tuyệt đối lớn nhất để
   đưa biên độ về khoảng `[-1, 1]`, tránh trường hợp file thu quá to hoặc
   quá nhỏ ảnh hưởng tới mô hình.
5. **Cắt/pad độ dài:** chuẩn hóa về đúng 4 giây (64.000 samples). File quá
   dài sẽ bị cắt, file quá ngắn sẽ được pad bằng 0.

### 2.2.3. Đặc trưng âm thanh: spectrogram, MFCC, embedding

Trước khi các mô hình hiện đại ra đời, các hệ thống xử lý tiếng nói thường
dựa trên các đặc trưng âm thanh được thiết kế thủ công:

- **Spectrogram:** biểu diễn năng lượng tín hiệu theo trục thời gian và tần
  số, thường được tính qua biến đổi Fourier ngắn hạn (STFT).
- **Mel-Spectrogram:** spectrogram được ánh xạ sang thang Mel – thang gần
  với cảm nhận tần số của tai người.
- **MFCC (Mel-Frequency Cepstral Coefficients):** hệ số phổ biến trong
  nhận dạng giọng nói truyền thống.

Với sự phát triển của Deep Learning, các đặc trưng thủ công này dần được
thay thế bằng **embedding** – vector đặc trưng được sinh ra bởi mô hình học
sâu. Các mô hình SSL như Wav2Vec2 và WavLM có thể nhận trực tiếp waveform
thô và tự học đặc trưng phù hợp cho bài toán.

![Hình 2.3 – Pipeline Waveform → Mel-Spectrogram → Embedding](images/hinh_2_3_pipeline.png)

> **Hình 2.3**: *Minh họa quy trình chuyển đổi từ waveform → spectrogram →
> embedding trên một file audio thật. (a) Waveform thô sau khi resample về
> 16 kHz và chuẩn hóa biên độ về [-1, 1]; (b) Mel-Spectrogram (80 mel bins,
> n_fft = 1024, hop = 256) thể hiện năng lượng tín hiệu theo thời gian và
> tần số; (c) Hidden states embedding (T × H) được trích từ mô hình WavLM-
> base, mỗi cột là một time step, mỗi hàng là một chiều của hidden state.
> Ảnh được sinh tự động bằng script `scripts/plot_pipeline.py`.*

## 2.3. Bài toán phát hiện Audio Deepfake (Audio Anti-Spoofing)

### 2.3.1. Khái niệm audio deepfake và các kỹ thuật sinh giả

**Audio deepfake** là thuật ngữ chỉ các đoạn audio được tạo ra bởi các hệ
thống trí tuệ nhân tạo nhằm mô phỏng giọng nói của một người thật hoặc tạo
ra giọng nói không có thật. Audio deepfake có thể được sinh ra từ nhiều kỹ
thuật khác nhau:

- **Text-to-Speech (TTS):** chuyển văn bản thành giọng nói. Các hệ thống
  hiện đại như VITS, FastSpeech, FlashSpeech, VALL-E, Tortoise có thể tạo
  ra giọng nói rất tự nhiên.
- **Voice Conversion (VC):** chuyển giọng nói của một người sang giọng của
  người khác trong khi giữ nguyên nội dung phát ngôn.
- **Voice Cloning:** học giọng của một người chỉ từ vài giây audio mẫu (ví
  dụ ElevenLabs, Resemble AI).
- **Re-synthesis:** sinh lại audio thông qua vocoder, có thể được lợi dụng
  để tạo audio nhân tạo từ tín hiệu trung gian.

### 2.3.2. Bài toán phân loại nhị phân Real / Fake

Trong khuôn khổ đề tài, bài toán được phát biểu như sau:

> *Cho một đoạn audio đầu vào, hãy xác định audio đó là **Real** (do người
> thật phát ra) hay **Fake** (do hệ thống AI sinh ra).*

Đây là bài toán **phân loại nhị phân (binary classification)**, trong đó:

- **Đầu vào (input):** waveform audio thô sau khi đã chuẩn hóa.
- **Đầu ra (output):** nhãn dự đoán `Real` hoặc `Fake`, kèm theo độ tin cậy
  (confidence) dưới dạng xác suất.

### 2.3.3. Các hướng tiếp cận phổ biến

Trong cộng đồng nghiên cứu, có hai hướng tiếp cận chính cho bài toán anti-
spoofing:

- **Hướng truyền thống – đặc trưng thủ công:** sử dụng các đặc trưng như
  CQCC, LFCC, MFCC kết hợp với các bộ phân loại GMM, SVM, Random Forest.
  Hướng này dễ triển khai nhưng hiệu năng giảm rõ rệt khi gặp các phương
  pháp tổng hợp audio mới.
- **Hướng học sâu end-to-end:** sử dụng các kiến trúc CNN, RNN, Transformer
  để học trực tiếp từ waveform. Đặc biệt, các mô hình SSL như Wav2Vec2,
  WavLM, HuBERT cho hiệu năng vượt trội nhờ tận dụng tri thức từ hàng nghìn
  giờ audio không nhãn.

![Bảng 2.1 – So sánh hand-crafted features vs Self-Supervised Learning](images/bang_2_1_so_sanh_huong_tiep_can.png)

> **Bảng 2.1**: *So sánh hai hướng tiếp cận chính trong bài toán phát hiện
> audio deepfake theo 5 tiêu chí: độ chính xác, khả năng khái quát, chi phí
> huấn luyện, khả năng chống lại deepfake mới và tính linh hoạt. Kết quả cho
> thấy hướng Self-Supervised Learning (Wav2Vec2 / WavLM) chiếm ưu thế rõ rệt
> ở hầu hết các tiêu chí quan trọng, là lý do tôi lựa chọn hướng tiếp cận
> này làm nền tảng cho hệ thống.*

## 2.4. Mô hình Self-Supervised Learning trong âm thanh

### 2.4.1. Kiến trúc Transformer trong xử lý âm thanh

**Transformer**, được Vaswani et al. giới thiệu năm 2017, là kiến trúc nền
tảng của hầu hết các mô hình ngôn ngữ và âm thanh hiện đại. Điểm cốt lõi của
Transformer là cơ chế **Self-Attention**, cho phép mỗi token (hoặc khung
thời gian audio) chú ý đến toàn bộ chuỗi đầu vào, qua đó học được các phụ
thuộc xa mà các kiến trúc RNN truyền thống khó nắm bắt.

Trong xử lý âm thanh, Transformer thường được sử dụng theo cấu trúc
*encoder*: đầu vào là waveform sau khi đi qua một mạng CNN trích đặc trưng,
rồi được nạp vào một chuỗi các khối Transformer để học biểu diễn ngữ cảnh.

![Hình 2.4 – Kiến trúc Transformer Encoder](images/hinh_2_4_transformer_encoder.png)

> **Hình 2.4**: *Sơ đồ kiến trúc Transformer Encoder với đầy đủ các thành
> phần chính: Input Embedding, Positional Encoding, Multi-Head Self-Attention,
> Feed-Forward Network và hai khối Layer Normalization kèm kết nối residual
> (skip connection). Toàn bộ khối được lặp lại N lần (N×) để tạo thành stack
> encoder hoàn chỉnh, đầu ra là chuỗi hidden states có shape `[B, T, H]`.
> Ảnh được vẽ bằng script `scripts/plot_transformer_encoder.py`, dựa trên
> kiến trúc gốc trong paper "Attention is All You Need" (Vaswani et al., 2017).*

### 2.4.2. Wav2Vec2: contrastive learning + masking

**Wav2Vec2** (Baevski et al., 2020 – Facebook AI Research) là một mô hình
SSL nổi bật trong lĩnh vực tiếng nói. Kiến trúc gồm 3 thành phần chính:

1. **Feature encoder (CNN):** chuyển waveform thô thành các vector đặc
   trưng có độ phân giải thấp hơn.
2. **Context network (Transformer):** nhận vector đặc trưng và sinh ra
   biểu diễn ngữ cảnh.
3. **Quantization module:** chuyển vector đặc trưng thành các đơn vị rời
   rạc (codebook) để phục vụ huấn luyện contrastive.

Wav2Vec2 được huấn luyện theo phương pháp **contrastive learning**: một
phần biểu diễn được che (mask) đi, mô hình phải dự đoán đúng vector
codebook tại vị trí bị che giữa các candidate. Sau giai đoạn pre-training
này, Wav2Vec2 có thể được fine-tune cho nhiều bài toán xuôi như nhận dạng
giọng nói, phân loại cảm xúc, và trong đề tài này là phân loại audio Real
/ Fake.

### 2.4.3. WavLM: masked speech modeling + denoising

**WavLM** (Chen et al., 2021 – Microsoft) là phiên bản cải tiến của
Wav2Vec2, được thiết kế nhằm phục vụ nhiều bài toán xử lý tiếng nói cùng
lúc (full-stack speech processing). Hai cải tiến quan trọng:

- **Masked Speech Modeling:** thay vì chỉ học bằng contrastive, WavLM còn
  học cách khôi phục biểu diễn bị che, giống ý tưởng của BERT trong NLP.
- **Speech Denoising Modeling:** trong quá trình huấn luyện, WavLM được
  cung cấp audio đã trộn nhiễu hoặc lồng ghép với audio khác (utterance
  mixing), và phải khôi phục biểu diễn của audio gốc. Cơ chế này giúp
  WavLM học được biểu diễn **robust hơn** trước môi trường có nhiễu hoặc
  có nhiều người nói cùng lúc.

Nhờ thiết kế này, WavLM đạt kết quả state-of-the-art trên hàng loạt
benchmark, vượt qua Wav2Vec2 trong nhiều bài toán, đặc biệt là các bài
toán không phải nhận dạng âm vị, ví dụ như phân loại người nói, phát hiện
sự kiện âm thanh, và phát hiện deepfake.

### 2.4.4. So sánh Wav2Vec2 và WavLM

![Bảng 2.2 – So sánh Wav2Vec2 và WavLM](images/bang_2_2_so_sanh_wav2vec2_wavlm.png)

> **Bảng 2.2**: *So sánh hai mô hình Self-Supervised Learning Wav2Vec2 và
> WavLM theo các tiêu chí: phương pháp huấn luyện, dữ liệu pre-training, số
> tham số, khả năng chống nhiễu, hiệu năng trên SUPERB benchmark, và mức độ
> phù hợp với bài toán phát hiện audio deepfake của đề tài. Kết quả cho
> thấy WavLM có lợi thế rõ rệt ở khả năng chống nhiễu và độ tổng quát hóa,
> dẫn đến hiệu năng vượt trội trong thực nghiệm của đề tài.*

Tổng quan, cả hai mô hình đều có khả năng học biểu diễn tốt từ audio thô.
Tuy nhiên, WavLM thường vượt trội nhờ chiến lược pre-training tổng quát
hơn, giúp mô hình hoạt động ổn định trên nhiều miền dữ liệu khác nhau –
điều rất phù hợp với bài toán phát hiện audio deepfake, nơi mà audio giả
có thể đến từ nhiều phương pháp tổng hợp khác nhau.

## 2.5. Các công nghệ và công cụ sử dụng trong hệ thống

### 2.5.1. Backend dịch vụ AI: Flask (Python)

**Flask** là một micro web framework viết bằng Python, có ưu điểm nhẹ, dễ
học, dễ tích hợp với các mô hình AI. Trong đề tài, Flask đảm nhiệm vai trò:

- Cung cấp giao diện web để người dùng tải file audio.
- Nhận request từ phía client, lưu file tạm vào thư mục `uploads/`.
- Gọi module `infer.py` để chạy mô hình và trả kết quả phân loại.
- Hiển thị kết quả trên trang HTML qua template engine Jinja2.

### 2.5.2. Frontend giao diện web (HTML/CSS/JS)

Giao diện được xây dựng đơn giản nhằm tập trung vào trải nghiệm sử dụng:

- **HTML** để định nghĩa cấu trúc trang.
- **CSS** (`static/styles.css`) để tạo phong cách hiện đại, gradient
  background, card layout cho khu vực upload.
- **JavaScript** xử lý sự kiện chọn file, hiển thị tên file người dùng
  vừa chọn.

![Hình 2.5a – Giao diện trang chủ ứng dụng Fake Audio Detector](images/hinh_2_5a_giao_dien.png)

> **Hình 2.5a**: *Ảnh chụp giao diện trang chủ ứng dụng Fake Audio Detector
> ở trạng thái khởi tạo. Card trung tâm gồm tiêu đề, nút **Choose File**
> để chọn file audio (`.wav`, `.mp3`) và nút **Analyze** để gửi yêu cầu
> phân loại. Background sử dụng gradient hiện đại nhằm tăng tính trực quan
> cho người dùng.*

![Hình 2.5b – Giao diện ứng dụng sau khi có kết quả dự đoán](images/hinh_2_5b_giao_dien_co_ket_qua.png)

> **Hình 2.5b**: *Giao diện ứng dụng sau khi người dùng tải lên file audio
> và bấm Analyze. Hệ thống hiển thị kết quả phân loại của mô hình WavLM
> dưới dạng `Prediction: <label> (confidence: <score>)` ngay phía dưới
> khu vực upload. Ảnh được sinh tự động bằng script
> `scripts/capture_ui.py`.*

### 2.5.3. Thư viện Deep Learning: PyTorch, Transformers (HuggingFace)

- **PyTorch** là framework học sâu phát triển bởi Meta, hỗ trợ tensor
  computation trên GPU và xây dựng đồ thị tính toán động. PyTorch là nền
  tảng để định nghĩa kiến trúc mạng, huấn luyện và load checkpoint.
- **Transformers (HuggingFace)** cung cấp các mô hình SSL đã pre-train
  như Wav2Vec2, WavLM, kèm theo `FeatureExtractor` tương ứng. Việc nạp mô
  hình chỉ cần một dòng `AutoModel.from_pretrained(...)`, giúp tiết kiệm
  thời gian thiết lập đáng kể.

### 2.5.4. Thư viện xử lý âm thanh: torchaudio, librosa, soundfile

- **torchaudio:** thư viện chính thức của PyTorch để đọc/ghi audio,
  resample, áp dụng các biến đổi tín hiệu.
- **librosa:** thư viện mạnh trong phân tích âm thanh, hỗ trợ MFCC,
  spectrogram, beat tracking. Trong đề tài chủ yếu sử dụng cho khâu phân
  tích trực quan.
- **soundfile:** xử lý đọc/ghi định dạng âm thanh phổ biến, đặc biệt là
  `.wav`.

### 2.5.5. Môi trường huấn luyện: Kaggle Notebook (GPU T4/P100)

Việc huấn luyện hai mô hình SSL trên dữ liệu hàng chục nghìn file audio
đòi hỏi tài nguyên GPU lớn. Đề tài lựa chọn **Kaggle Notebook** vì các lý
do:

- Cung cấp **GPU miễn phí** (T4 hoặc P100) với thời lượng đủ dùng cho
  việc fine-tune mô hình base.
- Dataset có sẵn trên Kaggle, không cần tải về cục bộ.
- Tích hợp sẵn các thư viện PyTorch, Transformers, scikit-learn.
- Có thể lưu output (checkpoint, log) và tải xuống dễ dàng để tích hợp
  vào hệ thống web local.

## 2.6. Kết chương 2

Chương 2 đã trình bày những nền tảng lý thuyết và công nghệ quan trọng
nhất phục vụ cho đề tài, bao gồm: ngôn ngữ Python, các khái niệm cơ bản
về xử lý tín hiệu âm thanh số, bài toán phát hiện audio deepfake, hai mô
hình Self-Supervised Learning là Wav2Vec2 và WavLM, cũng như bộ công cụ
triển khai gồm Flask, PyTorch, Transformers và Kaggle Notebook. Đây là
những cơ sở thiết yếu để chương 3 đi sâu vào phân tích bài toán và thiết
kế hệ thống, cũng như chương 4 trình bày cụ thể về mô hình trí tuệ và
quy trình xử lý dữ liệu.
