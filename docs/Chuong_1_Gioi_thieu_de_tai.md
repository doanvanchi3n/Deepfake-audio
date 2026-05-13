# CHƯƠNG I: GIỚI THIỆU ĐỀ TÀI

## 1.1. Lý do chọn đề tài

Trong những năm gần đây, sự bùng nổ của các mô hình trí tuệ nhân tạo tạo sinh
(Generative AI) đã tạo ra một bước ngoặt lớn trong lĩnh vực xử lý tiếng nói.
Chỉ với một vài giây audio mẫu, các hệ thống Text-to-Speech (TTS) và Voice
Conversion (VC) hiện đại như VALL-E, Tortoise, ElevenLabs hay FlashSpeech đã có
thể sinh ra giọng nói nhân tạo gần như không thể phân biệt với giọng nói thật
của con người. Công nghệ này được gọi chung là **audio deepfake**, và đang được
ứng dụng vào nhiều lĩnh vực hợp pháp như sản xuất phim, lồng tiếng, chatbot,
trợ lý ảo và giáo dục.

Tuy nhiên, mặt trái của công nghệ này cũng đặt ra những nguy cơ nghiêm trọng
đối với an ninh thông tin và niềm tin của xã hội. Trên thực tế, đã xuất hiện
ngày càng nhiều vụ lừa đảo sử dụng giọng nói giả mạo người thân, lãnh đạo
doanh nghiệp hoặc người nổi tiếng để chiếm đoạt tài sản, phát tán tin giả,
thao túng dư luận và tấn công các hệ thống xác thực sinh trắc học bằng giọng
nói (Automatic Speaker Verification – ASV). Bằng tai thường, người nghe gần
như không thể phân biệt được audio thật và audio deepfake, đặc biệt khi chất
lượng tổng hợp ngày càng được cải thiện. Điều này khiến cho việc xây dựng các
hệ thống tự động có khả năng phát hiện audio giả trở thành một yêu cầu cấp
thiết, mang tính thời sự cao.

Bên cạnh đó, trong lĩnh vực nghiên cứu, các mô hình tự học biểu diễn âm thanh
(Self-Supervised Learning – SSL) như **Wav2Vec2** và **WavLM** đã chứng minh
hiệu quả vượt trội trong nhiều bài toán xử lý tiếng nói: nhận dạng giọng nói,
phân loại cảm xúc, nhận dạng người nói. Việc khai thác các mô hình này cho bài
toán phát hiện audio deepfake là một hướng tiếp cận hiện đại, có cơ sở khoa
học rõ ràng, đồng thời giúp tận dụng được tri thức đã học từ hàng nghìn giờ
audio không nhãn.

Xuất phát từ ý nghĩa thực tiễn và tiềm năng khoa học nêu trên, tôi thực hiện
đề tài *“Xây dựng hệ thống phát hiện audio deepfake sử dụng mô hình
Self-Supervised Learning Wav2Vec2 và WavLM”* nhằm nghiên cứu, triển khai và
đánh giá một giải pháp tự động có khả năng phân biệt audio thật và audio giả,
hướng tới việc ứng dụng vào các bài toán thực tế trong đời sống.

## 1.2. Mục tiêu

### 1.2.1. Mục tiêu tổng quát

Mục tiêu tổng quát của đề tài là **xây dựng một hệ thống phát hiện audio
deepfake** dựa trên các mô hình học sâu hiện đại, có khả năng nhận đầu vào là
một đoạn audio bất kỳ và đưa ra dự đoán nhị phân: audio đó là **thật (Real)**
hay **giả mạo (Fake)**. Hệ thống được thiết kế dưới dạng một ứng dụng web hoàn
chỉnh, cho phép người dùng dễ dàng tải lên file audio và nhận kết quả phân
loại kèm độ tin cậy của mô hình.

### 1.2.2. Mục tiêu cụ thể

Để hiện thực hóa mục tiêu tổng quát, đề tài tập trung vào các mục tiêu cụ thể
sau:

- **Nghiên cứu lý thuyết:** tìm hiểu cơ sở lý thuyết của bài toán phát hiện
  audio deepfake, các kỹ thuật sinh audio giả phổ biến (TTS, VC, Voice
  Cloning) và các hướng tiếp cận trong nghiên cứu hiện nay.
- **Khảo sát mô hình:** tìm hiểu kiến trúc và cơ chế hoạt động của hai mô hình
  Self-Supervised Learning là Wav2Vec2 và WavLM, từ đó lựa chọn làm backbone
  cho hệ thống phân loại.
- **Chuẩn bị dữ liệu:** thu thập và kết hợp nhiều nguồn dữ liệu khác nhau
  (TIMIT, ASVspoof, FlashSpeech, Common Voice) để đảm bảo mô hình có khả năng
  khái quát hóa tốt trên audio đến từ nhiều phương pháp tổng hợp khác nhau.
- **Thiết kế và huấn luyện mô hình:** xây dựng kiến trúc phân loại nhị phân
  gồm backbone pretrained, lớp pooling và classifier head; huấn luyện mô hình
  với các kỹ thuật tối ưu hiện đại (differential learning rate, class
  weighting, early stopping) để đạt độ chính xác cao.
- **Đánh giá và so sánh:** đánh giá hiệu năng của hai mô hình Wav2Vec2 và
  WavLM trên cùng tập dữ liệu thử nghiệm thông qua các chỉ số Accuracy,
  F1-score và AUC, từ đó rút ra mô hình phù hợp nhất cho bài toán.
- **Triển khai hệ thống:** xây dựng một ứng dụng web sử dụng Flask cho phép
  người dùng tải lên file audio, gọi mô hình suy luận và hiển thị kết quả
  phân loại (Real/Fake) cùng độ tin cậy một cách trực quan.

## 1.3. Phạm vi đề tài

Phạm vi của đề tài được giới hạn rõ ràng để đảm bảo tính khả thi trong điều
kiện thời gian và tài nguyên nghiên cứu:

- **Về bài toán:** đề tài chỉ tập trung vào bài toán phân loại nhị phân *Real
  / Fake*, không xử lý bài toán xác định cụ thể loại deepfake hay nguồn gốc
  sinh audio.
- **Về dữ liệu:** đề tài sử dụng bốn nguồn dữ liệu công khai gồm TIMIT,
  ASVspoof, FlashSpeech và Common Voice. Dữ liệu chủ yếu là tiếng Anh, có
  chất lượng đa dạng nhưng chưa bao phủ hết tất cả các loại deepfake mới nhất
  cũng như các ngôn ngữ khác.
- **Về mô hình:** đề tài tập trung vào hai mô hình SSL phổ biến là Wav2Vec2
  và WavLM ở phiên bản *base*; các phiên bản lớn hơn như WavLM-Large hay
  HuBERT, Whisper được đề xuất trong phần hướng phát triển.
- **Về triển khai:** hệ thống được triển khai dưới dạng ứng dụng web đơn giản
  ở quy mô demo, chạy trên một máy chủ duy nhất, chưa tối ưu cho môi trường
  sản xuất quy mô lớn (load balancing, scaling, GPU server, real-time
  streaming).
- **Về đầu vào:** hệ thống nhận file audio định dạng phổ biến (`.wav`,
  `.mp3`), tiền xử lý về 16 kHz, mono, độ dài chuẩn hóa 4 giây.

## 1.4. Đóng góp của đề tài

Trong phạm vi nghiên cứu, đề tài có một số đóng góp đáng chú ý:

- **Về mặt lý thuyết:** đề tài đã hệ thống hóa các kiến thức cơ bản về bài
  toán phát hiện audio deepfake, mô hình Transformer, và hai kiến trúc SSL
  hiện đại là Wav2Vec2 và WavLM.
- **Về mặt thực nghiệm:** đề tài đã huấn luyện thành công hai mô hình phân
  loại trên cùng một pipeline thống nhất, đạt độ chính xác cao trên tập kiểm
  thử và đưa ra so sánh khách quan giữa hai backbone phổ biến hiện nay.
- **Về mặt ứng dụng:** đề tài đã hiện thực hóa kết quả nghiên cứu thành một
  ứng dụng web có thể sử dụng được, cho phép người dùng cuối kiểm tra audio
  một cách trực quan và nhanh chóng, mở ra khả năng tích hợp vào các hệ thống
  bảo mật và truyền thông trong tương lai.

## 1.5. Kết chương 1

Chương 1 đã trình bày bối cảnh ra đời, lý do chọn đề tài, mục tiêu tổng quát
và mục tiêu cụ thể, phạm vi cũng như những đóng góp chính của đề tài. Bài toán
phát hiện audio deepfake là một bài toán có tính cấp thiết cao trong xã hội
hiện đại và phù hợp với xu thế phát triển của các mô hình học sâu cho âm
thanh. Trên cơ sở đó, các chương tiếp theo sẽ đi sâu vào cơ sở lý thuyết
(Chương 2), phân tích và thiết kế hệ thống (Chương 3), xây dựng mô hình trí
tuệ và quy trình xử lý dữ liệu (Chương 4), trước khi trình bày kết quả triển
khai và thực nghiệm (Chương 5) và các ý nghĩa, hạn chế, hướng phát triển trong
tương lai (Chương 6).
