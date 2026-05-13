# CHƯƠNG V: TRIỂN KHAI ỨNG DỤNG VÀ ĐÁNH GIÁ HỆ THỐNG

Chương 5 trình bày phần triển khai ứng dụng phát hiện audio deepfake trên môi
trường thực tế, quy trình chạy thử từ giao diện web, và cách đánh giá hiệu năng
hệ thống theo các tiêu chí đã đặt ra ở Chương 3. Nội dung tập trung vào khả
năng vận hành end-to-end: từ upload file audio, tiền xử lý, suy luận mô hình
đến trả kết quả cho người dùng.

## 5.1. Mục tiêu triển khai

Sau khi hoàn thiện mô hình ở Chương 4, giai đoạn triển khai nhằm kiểm chứng ba
vấn đề chính:

- **Tính đúng đắn chức năng:** hệ thống nhận file hợp lệ, chạy được pipeline
  inference, trả về nhãn `real/fake` và độ tin cậy.
- **Tính đáp ứng:** thời gian phản hồi đủ nhanh cho tình huống sử dụng thực tế.
- **Tính ổn định và dễ vận hành:** dễ cấu hình mô hình, dễ thay checkpoint, xử
  lý được các tình huống lỗi phổ biến.

## 5.2. Môi trường triển khai và cấu hình hệ thống

### 5.2.1. Thành phần phần mềm

Hệ thống được triển khai theo kiến trúc 3 lớp đã thiết kế:

1. **Client layer:** trình duyệt web để tải file và xem kết quả.
2. **Application layer:** Flask (`app.py`) xử lý request/response.
3. **AI layer:** module suy luận (`infer.py`) gồm tiền xử lý + mô hình.

### 5.2.2. Công nghệ sử dụng

| Thành phần | Công nghệ |
| --- | --- |
| Backend web | Flask + Jinja2 |
| AI inference | PyTorch, Transformers, Torchaudio |
| Tiền xử lý audio | Torchaudio (load/resample), chuẩn hóa waveform |
| Mô hình | Wav2Vec2 / WavLM + classifier head |
| Môi trường chạy | Python 3.10+ (khuyến nghị dùng virtual environment) |

### 5.2.3. Cấu hình biến môi trường

Để hệ thống linh hoạt khi đổi mô hình, các tham số chính được tách ra biến môi
trường:

- `CHECKPOINT_PATH`: đường dẫn tới file `.pt` đã huấn luyện.
- `BACKBONE_NAME`: tên backbone mặc định nếu checkpoint không lưu metadata.
- `PORT`: cổng chạy Flask (mặc định `5000`).

## 5.3. Quy trình triển khai và chạy ứng dụng

### 5.3.1. Chuẩn bị môi trường

Các bước triển khai cục bộ:

1. Tạo môi trường ảo Python.
2. Cài thư viện từ `requirements.txt`.
3. Đặt checkpoint vào thư mục `models/`.
4. Cấu hình `CHECKPOINT_PATH` (nếu khác mặc định).
5. Chạy `app.py` để khởi động web server.

Ví dụ lệnh chạy trên Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export CHECKPOINT_PATH=models/deepfake_wavlm.pt
export PORT=5000
python app.py
```

### 5.3.2. Luồng xử lý end-to-end

Khi người dùng thao tác trên giao diện:

1. Chọn file audio (`.wav`/`.mp3`) và gửi lên server.
2. Flask lưu file vào thư mục `uploads/`.
3. Flask gọi `infer(path)` để chạy pipeline suy luận:
   - đọc waveform,
   - chuyển mono, resample 16 kHz,
   - chuẩn hóa biên độ,
   - cắt/pad về 4 giây,
   - feature extraction,
   - forward qua mô hình,
   - softmax lấy nhãn và confidence.
4. Kết quả được render lại lên giao diện dưới dạng:
   `Prediction: <label> (confidence: <score>)`.

### 5.3.3. Kiểm thử chức năng cơ bản

Để xác nhận hệ thống chạy đúng nghiệp vụ, có thể kiểm tra nhanh:

- **TC1:** upload file hợp lệ -> trả kết quả dự đoán.
- **TC2:** đổi checkpoint Wav2Vec2/WavLM -> hệ thống vẫn chạy không sửa code.
- **TC3:** upload file ngắn/dài hơn 4 giây -> hệ thống vẫn suy luận do có bước
  cắt/pad.
- **TC4:** gửi file lỗi hoặc không đúng định dạng -> hệ thống không sập, báo lỗi
  phù hợp (cần bổ sung thông báo thân thiện nếu chưa có).

## 5.4. Đánh giá hiệu năng hệ thống

### 5.4.1. Chỉ số đánh giá vận hành

Ngoài Accuracy/F1/AUC của mô hình, khi triển khai cần theo dõi thêm:

- **Latency end-to-end:** thời gian từ lúc bấm Analyze đến lúc trả kết quả.
- **Thời gian suy luận thuần:** chỉ tính đoạn `infer.py`.
- **Dung lượng bộ nhớ sử dụng:** đặc biệt khi chạy trên CPU.
- **Tỷ lệ request lỗi:** số request thất bại trên tổng request.

### 5.4.2. Kết quả thực nghiệm trích từ log huấn luyện

Do chưa ghi log benchmark latency ở tầng web, phần này sử dụng trực tiếp kết
quả từ log train/validation của hai mô hình để so sánh chất lượng phân loại.
Kết quả được lấy theo **epoch dùng để báo cáo** từ log validation.

| Mô hình | Epoch dùng báo cáo (val) | Loss | Accuracy | F1 | AUC | Confusion Matrix (TP/FP/TN/FN) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Wav2Vec2 | Epoch 1 | 0.1240 | 0.9800 | 0.9795 | 0.9953 | 10562 / 3 / 11131 / 439 |
| WavLM | Epoch 3 | 0.0081 | 0.9982 | 0.9982 | 0.9991 | 10978 / 17 / 11117 / 23 |

> **Bảng 5.1**: *So sánh kết quả validation được chọn để báo cáo của Wav2Vec2 và WavLM,
> trích từ log huấn luyện.*

Nhận xét:

- **WavLM vượt trội** trên toàn bộ chỉ số chính (Accuracy, F1, AUC) so với
  Wav2Vec2.
- Với Wav2Vec2, các epoch sau epoch 1 có dấu hiệu suy giảm mạnh, do đó báo cáo
  sử dụng checkpoint best-val ở epoch 1 để đánh giá.
- WavLM giữ được độ ổn định cao qua nhiều epoch, sai số ngoài đường chéo của
  confusion matrix thấp hơn rõ rệt.

> Lưu ý: Bảng 5.1 phản ánh **chất lượng mô hình** từ log huấn luyện/validation,
> chưa phản ánh đầy đủ **hiệu năng vận hành** (latency, RAM, tỷ lệ lỗi request)
> khi chạy ứng dụng web thực tế.

### 5.4.3. Đối chiếu với yêu cầu phi chức năng

Dựa vào NFR ở Chương 3, kết quả triển khai nên được đối chiếu theo checklist:

- **NFR1 (tốc độ):** đạt/không đạt mục tiêu thời gian phản hồi.
- **NFR2 (độ chính xác):** bám sát kết quả đánh giá ở Chương 4.
- **NFR3 (dễ dùng):** thao tác đơn giản, ít bước.
- **NFR4 (ổn định):** không crash với input bất thường.
- **NFR5 (mở rộng):** thay mô hình bằng đổi checkpoint.
- **NFR6 (tương thích):** chạy ổn trên các hệ điều hành/trình duyệt phổ biến.

## 5.5. Thảo luận triển khai: điểm mạnh, hạn chế, hướng cải tiến

### 5.5.1. Điểm mạnh của phiên bản hiện tại

- Pipeline rõ ràng, dễ theo dõi từ giao diện đến AI inference.
- Tách biệt `app.py` và `infer.py`, thuận lợi cho bảo trì hoặc mở rộng API.
- Có thể đổi mô hình qua checkpoint mà không phải sửa nhiều mã nguồn.
- Giao diện tối giản, phù hợp cho người dùng không chuyên kỹ thuật.

### 5.5.2. Hạn chế

- Chưa có cơ chế hàng đợi khi nhiều request đồng thời.
- Chưa có logging/monitoring chi tiết ở mức production.
- Chưa có lớp xác thực người dùng hoặc phân quyền quản trị.
- Mới hỗ trợ bài toán phân loại nhị phân, chưa giải thích sâu nguyên nhân mô
  hình quyết định (explainability).

### 5.5.3. Hướng phát triển

- Đóng gói thành API service độc lập (REST) để tích hợp hệ thống lớn.
- Bổ sung lưu lịch sử suy luận và dashboard theo dõi chất lượng.
- Thêm cơ chế cảnh báo theo ngưỡng confidence.
- Tối ưu suy luận bằng ONNX/TensorRT hoặc quantization khi cần realtime cao.
- Mở rộng tập dữ liệu và đánh giá độ bền vững trên miền audio mới (nhiễu, codec
  nén mạnh, giọng nhiều vùng miền).

## 5.6. Kết chương 5

Chương 5 đã trình bày cách đưa mô hình phát hiện audio deepfake vào ứng dụng
web vận hành thực tế, từ khâu cấu hình môi trường, chạy suy luận end-to-end đến
đánh giá hiệu năng triển khai. Kết quả cho thấy hệ thống có nền tảng kỹ thuật
đủ tốt để demo và tiếp tục nâng cấp theo hướng production. Trên cơ sở này,
phần kết luận của báo cáo có thể tổng hợp đóng góp chính, giới hạn còn tồn tại
và kế hoạch phát triển tiếp theo.
