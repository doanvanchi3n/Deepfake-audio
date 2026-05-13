# CHƯƠNG VI: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Chương 6 tổng hợp các kết quả chính của đề tài, đánh giá mức độ hoàn thành mục
tiêu đã đặt ra, đồng thời nêu những hạn chế còn tồn tại và định hướng phát
triển trong giai đoạn tiếp theo.

## 6.1. Kết luận chung

Đề tài đã xây dựng được một hệ thống phát hiện audio deepfake theo hướng
end-to-end, bao gồm cả phần mô hình AI và ứng dụng web phục vụ suy luận thực
tế. Toàn bộ quy trình đã được triển khai nhất quán từ thu thập dữ liệu, tiền xử
lý, huấn luyện, đánh giá đến tích hợp vào giao diện sử dụng.

Trên tập kết quả đã báo cáo, cả hai mô hình Wav2Vec2 và WavLM đều đạt hiệu năng
cao trong bài toán phân loại nhị phân `real/fake`. Trong đó, WavLM cho kết quả
ổn định và vượt trội hơn trên các chỉ số Accuracy, F1-score và AUC. Kết quả này
phù hợp với cơ sở lý thuyết ở Chương 2 về khả năng học biểu diễn mạnh và độ bền
vững nhiễu của WavLM.

## 6.2. Mức độ hoàn thành mục tiêu đề tài

Dựa trên mục tiêu đặt ra ở Chương 1, đề tài đã hoàn thành các nội dung cốt lõi:

- Xây dựng được pipeline xử lý audio thống nhất cho huấn luyện và suy luận
  (resample 16 kHz, mono, chuẩn hóa, cắt/pad 4 giây).
- Triển khai và đánh giá hai backbone SSL tiêu biểu là Wav2Vec2 và WavLM.
- Thiết kế classifier head theo hướng mean+std pooling và tối ưu huấn luyện bằng
  chiến lược fine-tuning phù hợp.
- Xây dựng ứng dụng web Flask cho phép upload audio và trả kết quả dự đoán kèm
  độ tin cậy.
- Hoàn thiện tài liệu phân tích, thiết kế, thực nghiệm và đánh giá theo cấu trúc
  luận văn kỹ thuật.

Như vậy, mục tiêu nghiên cứu – xây dựng – thử nghiệm hệ thống phát hiện audio
deepfake đã được đáp ứng.

## 6.3. Đóng góp chính của đề tài

Các đóng góp chính có thể tóm tắt như sau:

1. **Về mặt ứng dụng:** xây dựng được một prototype hoạt động thực tế, có thể
   dùng để demo quy trình phát hiện audio giả mạo.
2. **Về mặt kỹ thuật mô hình:** áp dụng hiệu quả SSL backbone (Wav2Vec2/WavLM)
   kết hợp pooling thống kê (mean+std) cho bài toán deepfake audio.
3. **Về mặt triển khai:** tách biệt rõ tầng web (`app.py`) và tầng suy luận
   (`infer.py`), giúp dễ bảo trì và mở rộng.
4. **Về mặt báo cáo thực nghiệm:** cung cấp so sánh định lượng giữa hai mô hình
   trên cùng pipeline, tạo cơ sở lựa chọn mô hình cho triển khai thực tế.

## 6.4. Hạn chế của đề tài

Bên cạnh các kết quả đạt được, đề tài vẫn còn một số giới hạn:

- Chưa mở rộng đánh giá trên nhiều miền dữ liệu ngoài tập đã sử dụng (khác ngôn
  ngữ, khác môi trường thu âm, codec nén mạnh).
- Chưa có benchmark triển khai đầy đủ ở mức production (throughput cao, tải đồng
  thời nhiều người dùng, giám sát dài hạn).
- Chưa tích hợp cơ chế giải thích quyết định mô hình (explainability) để hỗ trợ
  phân tích nguyên nhân dự đoán sai.
- Chưa xây dựng pipeline MLOps đầy đủ (version dữ liệu/mô hình, tự động hóa
  retrain, canary rollout, drift monitoring).
- Mới dừng ở bài toán phân loại nhị phân, chưa tách theo kiểu giả mạo (TTS, VC,
  replay, hybrid attacks...).

## 6.5. Hướng phát triển trong tương lai

Trong giai đoạn tiếp theo, có thể mở rộng đề tài theo các hướng sau:

### 6.5.1. Mở rộng dữ liệu và đánh giá độ bền vững

- Bổ sung dữ liệu đa ngôn ngữ, đa miền thiết bị thu âm, đa mức nhiễu.
- Đánh giá robustness trước các phép biến đổi như nén MP3 mạnh, cắt ghép, thêm
  nhiễu nền, biến đổi pitch/speed.
- Thiết lập bộ test OOD (out-of-distribution) để đo khả năng khái quát hóa.

### 6.5.2. Nâng cấp mô hình và tối ưu suy luận

- Thử nghiệm thêm các backbone SSL mới hoặc mô hình lai CNN-Transformer.
- Tối ưu inference bằng quantization, ONNX Runtime hoặc TensorRT để giảm
  latency và tiết kiệm tài nguyên.
- Nghiên cứu cơ chế ensemble hoặc calibration xác suất để tăng độ tin cậy.

### 6.5.3. Hoàn thiện hệ thống ở mức sản phẩm

- Triển khai API service độc lập, hỗ trợ tích hợp với các hệ thống kiểm duyệt.
- Bổ sung xác thực người dùng, phân quyền quản trị và lưu lịch sử suy luận.
- Tích hợp logging/monitoring và cảnh báo tự động khi chất lượng mô hình suy
  giảm theo thời gian.

## 6.6. Kết luận chương 6

Đề tài đã chứng minh tính khả thi của việc ứng dụng các mô hình
Self-Supervised Learning trong phát hiện audio deepfake, đồng thời cho thấy khả
năng hiện thực hóa thành một hệ thống web có thể vận hành và trình diễn thực tế.
Kết quả đạt được là nền tảng để tiếp tục phát triển theo hướng hệ thống tin cậy,
khả năng mở rộng cao và sẵn sàng hơn cho môi trường triển khai thực.
