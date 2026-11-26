# BÁO CÁO KỸ THUẬT TỔNG QUAN & KẾ HOẠCH TRIỂN KHAI
## Đề Tài: Vietnamese Social Listening NLP Engine
### Brand-Conditioned Sentiment Analysis & Single-Label Topic Classification

> **Ghi chú thuyết trình:** Tài liệu này là kịch bản slide (Slide Deck Outline & Speaker Notes) đi kèm file trình chiếu PowerPoint [Vietnamese_Social_Listening_Overview.pptx](file:///d:/VSF/Sentiment_Topic_Classification/presentation/Vietnamese_Social_Listening_Overview.pptx). 
> **Phạm vi báo cáo:** Báo cáo tổng quan dự án (Kick-off / Proposal), tập trung 100% vào định nghĩa bài toán, phương pháp luận tiền xử lý bảo toàn, kiến trúc hệ thống và kế hoạch 8 thí nghiệm (hoàn toàn không đưa các kết quả thử nghiệm sơ bộ vào báo cáo).

---

## MỤC LỤC BỘ TRÌNH CHIẾU (14 SLIDES)

1. [Slide 1: Tiêu Đề & Khởi Động Dự Án](#slide-1-tiêu-đề--khởi-động-dự-án)
2. [Slide 2: Mục Tiêu & Tổng Quan 2 Nhiệm Vụ Cốt Lõi](#slide-2-mục-tiêu--tổng-quan-2-nhiệm-vụ-cốt-lõi)
3. [Slide 3: Cấu Trúc Dữ Liệu 2 Cấp & Chống Rò Rỉ (Leakage)](#slide-3-cấu-trúc-dữ-liệu-2-cấp--chống-rò-rỉ-leakage)
4. [Slide 4: Phương Pháp Bóc Tách Trường Thông Tin (Info Parsing)](#slide-4-phương-pháp-bóc-tách-trường-thông-tin-info-parsing)
5. [Slide 5: Hệ Thống 13 Chủ Đề Nghiệp Vụ (Topic Taxonomy T01–T13)](#slide-5-hệ-thống-13-chủ-đề-nghiệp-vụ-topic-taxonomy-t01t13)
6. [Slide 6: Triết Lý Tiền Xử Lý Bảo Toàn (Conservative vs. Destructive)](#slide-6-triết-lý-tiền-xử-lý-bảo-toàn-conservative-vs-destructive)
7. [Slide 7: Chiến Lược Phân Đoạn Từ Tương Thích Kiến Trúc Mô Hình](#slide-7-chiến-lược-phân-đoạn-từ-tương-thích-kiến-trúc-mô-hình)
8. [Slide 8: Quy Chuẩn Định Dạng Chuỗi Đầu Vào (Task Input Formatting)](#slide-8-quy-chuẩn-định-dạng-chuỗi-đầu-vào-task-input-formatting)
9. [Slide 9: Kiến Trúc Baseline 1: Cross-Encoder (BERT-Pair)](#slide-9-kiến-trúc-baseline-1-cross-encoder-bert-pair)
10. [Slide 10: Kiến Trúc Nâng Cao 2: Hierarchical Multi-Task Learning (MTL)](#slide-10-kiến-trúc-nâng-cao-2-hierarchical-multi-task-learning-mtl)
11. [Slide 11: Lộ Trình Thực Nghiệm: 8 Thí Nghiệm Đối Sánh Chuẩn Hóa](#slide-11-lộ-trình-thực-nghiệm-8-thí-nghiệm-đối-sánh-chuẩn-hóa)
12. [Slide 12: Giao Thức Đánh Giá Đa Chiều & Tiêu Chí Lựa Chọn Mô Hình](#slide-12-giao-thức-đánh-giá-đa-chiều--tiêu-chí-lựa-chọn-mô-hình)
13. [Slide 13: Ma Trận Nhận Diện Rủi Ro Kỹ Thuật & Giải Pháp Phòng Ngừa](#slide-13-ma-trận-nhận-diện-rủi-ro-kỹ-thuật--giải-pháp-phòng-ngừa)
14. [Slide 14: Kế Hoạch Triển Khai & Các Mốc Công Việc Sắp Tới](#slide-14-kế-hoạch-triển-khai--các-mốc-công-việc-sắp-tới)

---

### Slide 1: Tiêu Đề & Khởi Động Dự Án
* **Theme:** Dark Mode (`#0F172A`)
* **Badge:** `VIETNAMESE SOCIAL LISTENING NLP ENGINE`
* **Tiêu đề lớn:** BÁO CÁO KỸ THUẬT TỔNG QUAN & KẾ HOẠCH TRIỂN KHAI
* **Tiêu đề phụ:** Brand-Conditioned Sentiment Analysis & Single-Label Topic Classification
* **Nội dung tóm lược:**
  * Báo cáo kick-off xác lập nền móng kỹ thuật, chuẩn hóa luồng dữ liệu và thiết kế kiến trúc AI cho hệ thống Social Listening tiếng Việt ngành xe điện/ô tô.
  * Định hướng công việc: Thiết kế giải pháp kỹ thuật, quy chuẩn tiền xử lý, kiến trúc mô hình và lộ trình thử nghiệm có kiểm soát.
* **Speaker Notes:**
  > *"Chào quý anh/chị, hôm nay chúng tôi xin báo cáo tổng quan về kiến trúc và kế hoạch triển khai của Dự án Xây dựng NLP Engine cho Social Listening tiếng Việt. Mục tiêu của buổi báo cáo này là thống nhất phương pháp luận, tiêu chuẩn dữ liệu, kiến trúc mô hình và lộ trình 8 thí nghiệm cốt lõi trước khi bước vào giai đoạn huấn luyện chính thức."*

---

### Slide 2: Mục Tiêu & Tổng Quan 2 Nhiệm Vụ Cốt Lõi
* **Theme:** Light Mode (`#F8FAFC`) | Layout: 2 Cột so sánh
* **Nội dung:**
  * **Cột 1 - Task 1: Brand-Conditioned Sentiment Analysis:**
    * *Đơn vị dự đoán:* Cặp `(comment_id, brand)`.
    * *Số lớp:* 3 lớp cảm xúc phân cực (`0 = Tiêu cực`, `1 = Tích cực`, `2 = Trung lập`).
    * *Bản chất:* Target-dependent Sentiment. Một bình luận có thể nhắc tới nhiều hãng xe với cảm xúc trái ngược (ví dụ khen VinFast nhưng chê Toyota).
    * *Hàm loss:* 3 logits + Softmax + Cross Entropy.
  * **Cột 2 - Task 2: Single-Label Topic Classification:**
    * *Đơn vị dự đoán:* Mã định danh `comment_id`.
    * *Số lớp:* 13 nhóm chủ đề nghiệp vụ chuyên sâu (`T01` – `T13`).
    * *Bản chất:* Phân loại đơn nhãn đa lớp. Mỗi bình luận phản ánh một mối quan tâm chủ đạo chi phối.
    * *Hàm loss:* 13 logits + Softmax + Cross Entropy.
* **Speaker Notes:**
  > *"Hệ thống giải quyết đồng thời hai bài toán nghiệp vụ trọng yếu. Điểm đặc biệt cần nhấn mạnh là đơn vị dự đoán của 2 bài toán hoàn toàn khác nhau: Topic thuộc cấp độ Comment (mỗi bình luận có duy nhất 1 chủ đề), trong khi Sentiment thuộc cấp độ Comment–Brand (mỗi thương hiệu xuất hiện trong bình luận sẽ có một nhãn cảm xúc riêng biệt)."*

---

### Slide 3: Cấu Trúc Dữ Liệu 2 Cấp & Chống Rò Rỉ (Leakage)
* **Theme:** Light Mode | Layout: 2 Card đối xứng
* **Nội dung:**
  * **Cấu trúc Dữ liệu Logic 2 cấp:**
    * Cấp bình luận (`comment_id`): Chứa thread metadata, chuỗi phân tách `target`, `context` và nhãn `topic`.
    * Cấp bình luận - thương hiệu (`comment_id, brand`): Chứa từng thương hiệu cụ thể và nhãn `sentiment`.
    * Nguyên tắc bất biến: Khi xử lý dữ liệu Topic, phải deduplicate theo `comment_id`, tuyệt đối không nhân bản dòng theo số lượng brand để tránh làm sai lệch phân phối nhãn.
  * **Chiến lược Chống Rò Rỉ Dữ Liệu (Data Leakage Control):**
    * *Nguy cơ:* Các bình luận trong cùng một bài đăng (`thread_id`) có từ vựng và ngữ cảnh thảo luận rất giống nhau.
    * *Giải pháp:* Áp dụng cơ chế **GroupKFold Split theo `thread_id`**. Mọi bình luận thuộc cùng một luồng bài viết chỉ được nằm ở một tập duy nhất (Train, Val hoặc Test).
* **Speaker Notes:**
  > *"Để ngăn chặn rủi ro mô hình 'học vẹt' bối cảnh thảo luận, hệ thống áp dụng cơ chế phân chia GroupKFold chặt chẽ theo thread_id. Điều này đảm bảo điểm số đánh giá trên tập kiểm thử phản ánh đúng năng lực tổng quát hóa trên các luồng thông tin mới trong tương lai."*

---

### Slide 4: Phương Pháp Bóc Tách Trường Thông Tin (Info Parsing)
* **Theme:** Light Mode | Layout: 3 Cột chức năng
* **Nội dung:**
  * **1. TARGET (Nòng cốt):** Nội dung trực tiếp của bình luận mang cảm xúc hoặc chủ đề. Bắt buộc luôn luôn phải có mặt trong chuỗi input của cả hai mô hình.
  * **2. CONTEXT (Bổ trợ):** Bình luận cha hoặc câu hỏi dẫn đề. Chỉ đưa vào chuỗi khi tồn tại ngữ cảnh hợp lệ; dùng để giải nghĩa các đại từ thay thế khi `target` quá ngắn; tuyệt đối không thay thế `target`.
  * **3. THREAD_INFO (Metadata):** Tiêu đề hoặc nội dung bài đăng mở đầu luồng thảo luận. Mặc định **LOẠI BỎ** khỏi input mô hình để tránh hiện tượng rò rỉ chủ đề (Topic Spurious Correlation).
* **Speaker Notes:**
  > *"Trường info ban đầu chứa nhiều tầng dữ liệu. Qua khảo sát, việc đưa tiêu đề bài viết vào mô hình phân loại Topic sẽ khiến mô hình lười đọc bình luận của người dùng mà chỉ dự đoán theo tiêu đề. Do đó, chúng tôi bóc tách riêng biệt và chỉ sử dụng Target làm trọng tâm, bổ sung Context khi cần thiết."*

---

### Slide 5: Hệ Thống 13 Chủ Đề Nghiệp Vụ (Topic Taxonomy T01–T13)
* **Theme:** Light Mode | Layout: 3 Cụm thẻ chủ đề
* **Nội dung:**
  * **Cụm 1: Hạ tầng & Năng lượng xe điện:**
    * `T01`: Pin & Sạc (Công nghệ pin, dung lượng, tốc độ sạc chung).
    * `T02`: Chất lượng hạ tầng Trạm Sạc / Đổi Pin (Độ phủ, tình trạng hoạt động tại trạm).
    * `T13`: Chi phí & Chính sách sạc (Giá điện sạc, gói cước thuê pin, biểu phí).
  * **Cụm 2: Hệ thống Xưởng Dịch Vụ (XDV):**
    * `T05`: Mạng lưới xưởng dịch vụ (Địa điểm, phân bố xưởng, cơ sở vật chất).
    * `T06`: Chất lượng dịch vụ xưởng (Kỹ thuật bảo dưỡng, kết quả khắc phục lỗi).
    * `T07`: Nhân sự & Thái độ nhân viên (Tác phong, năng lực chuyên môn cố vấn dịch vụ).
    * `T08`: Chi phí sửa chữa & Phụ tùng (Bảng giá công thợ, giá linh kiện thay thế).
  * **Cụm 3: Hậu Mãi & Dịch Vụ Khách Hàng:**
    * `T03`: Chính sách hậu mãi (Quyền lợi bảo hành, quy định cam kết).
    * `T04`: Quy trình đặt hẹn dịch vụ (Đặt lịch qua App, điều phối tiếp nhận).
    * `T09`: Cứu hộ khẩn cấp (Dịch vụ hỗ trợ sự cố trên đường 24/7).
    * `T10`: Tổng đài CSKH (Trải nghiệm liên hệ tổng đài, tốc độ giải đáp).
    * `T11`: Dịch vụ sửa chữa tại nhà (Mobile Service lưu động).
    * `T12`: Đề cập chung (Thảo luận xe và thương hiệu ngoài các topic trên).
* **Speaker Notes:**
  > *"13 chủ đề này bao quát toàn diện chuỗi hành trình trải nghiệm dịch vụ ô tô/xe điện. Mô hình sẽ sử dụng tầng Softmax 13 lớp để chọn ra đúng một chủ đề có xác suất cao nhất."*

---

### Slide 6: Triết Lý Tiền Xử Lý Bảo Toàn (Conservative vs. Destructive)
* **Theme:** Light Mode | Layout: Đối sánh Đỏ ❌ vs. Xanh ✅
* **Nội dung:**
  * **❌ Destructive Cleaning (Phương pháp cũ - Gây hại):**
    * *Xóa Emoji:* Làm mất tín hiệu cảm xúc trực tiếp (nghiên cứu ViGoEmotions EACL 2026 chứng minh xóa emoji làm sụt giảm Macro-F1).
    * *Hạ chữ thường toàn bộ (`lower`):* Mất nhận diện Thực thể thương hiệu (`VinFast`, `BYD`) và từ viết tắt kỹ thuật (`XDV`, `PIN`).
    * *Xóa toàn bộ dấu câu:* Mất ngữ khí mỉa mai, bức xúc (`?!`, `...`).
    * *Bỏ dấu tiếng Việt (`unidecode`):* Làm biến đổi hoàn toàn nghĩa từ ngữ.
  * **✅ Conservative Preprocessing (Quy chuẩn của dự án):**
    * Giữ nguyên 100% Emoji nguyên bản.
    * Giữ nguyên Case (Cased representation) cho Transformer.
    * Giữ nguyên dấu câu tự nhiên; chỉ loại bỏ ký tự điều khiển rác và chuẩn hóa khoảng trắng thừa.
    * Đồng bộ chuẩn Unicode UTF-8 NFC (chống xung đột Unikey/EVKey).
* **Speaker Notes:**
  > *"Khác với văn bản hành chính, văn bản mạng xã hội biểu đạt cảm xúc rất nhiều qua icon và dấu câu. Do đó, dự án kiên quyết áp dụng triết lý tiền xử lý bảo toàn thông tin, không dùng các bộ lọc phá hủy dữ liệu."*

---

### Slide 7: Chiến Lược Phân Đoạn Từ Tương Thích Kiến Trúc Mô Hình
* **Theme:** Light Mode | Layout: 3 Thẻ kiến trúc
* **Nội dung:**
  * **1. ViSoBERT / XLM-R / Decoder LLM:**
    * *Chiến lược:* **Raw text tự nhiên** – TUYỆT ĐỐI KHÔNG dùng Word Segmentation.
    * *Lý do:* Tokenizer subword (Byte-level BPE) tự xử lý văn bản thô. Nếu nối gạch dưới (`xe_điện`), tokenizer sẽ bị bẻ gãy thành `['xe', '_', 'điện']`, gây OOV giả tạo.
  * **2. PhoBERT-base-v2:**
    * *Chiến lược:* **Bắt buộc phân đoạn từ bằng thư viện `pyvi`**.
    * *Lý do:* PhoBERT được pretrain trên tập ngữ liệu VnCoreNLP có dấu gạch dưới nối từ ghép. PyVi chạy nhanh, nhẹ và tương thích hoàn toàn chuẩn từ điển này.
  * **3. Baseline TF-IDF + Linear SVM:**
    * *Chiến lược:* **FeatureUnion song song**.
    * *Thành phần:* Word n-grams (1, 2) tự động gom từ ghép 2 âm tiết + Char-wb n-grams (3, 5) bắt gốc từ, biến thể teencode và từ viết tắt.
* **Speaker Notes:**
  > *"Không có một công thức tách từ chung cho mọi mô hình. Chúng tôi thiết lập cơ chế tokenization tương thích chuẩn xác với cấu trúc pretrained của từng họ mạng: thô cho ViSoBERT/LLM, gạch dưới PyVi cho PhoBERT, và FeatureUnion cho TF-IDF."*

---

### Slide 8: Quy Chuẩn Định Dạng Chuỗi Đầu Vào (Task Input Formatting)
* **Theme:** Light Mode | Layout: 2 Hộp Code + 1 Thẻ LLM Chat Template
* **Nội dung:**
  * **Brand-Conditioned Sentiment Template:**
    ```text
    Brand: {brand} [SEP] Target: {target} [SEP] Context: {context}
    ```
    *(Nếu context rỗng, phần `[SEP] Context: ...` tự động được lược bỏ).*
  * **Topic Classification Template:**
    ```text
    Target: {target} [SEP] Context: {context}
    ```
    *(Không đưa Brand vào Topic để tránh thiên kiến).*
  * **Qwen3.5-4B LoRA Chat Template:**
    * Phân định vai trò `System` (quy định rõ danh mục nhãn hợp lệ: `0/1/2` hoặc `T01–T13`).
    * Phân định vai trò `User` (task prefix + input text).
    * Áp dụng Decoding xác định (Greedy search, temperature=0.0) triệt tiêu hoàn toàn hallucination.
* **Speaker Notes:**
  > *"Định dạng chuỗi đầu vào được chuẩn hóa thống nhất giúp các mô hình dễ dàng học được vai trò của từng thành phần thông qua các token phân cách đặc biệt."*

---

### Slide 9: Kiến Trúc Baseline 1: Cross-Encoder (BERT-Pair)
* **Theme:** Light Mode | Layout: Sơ đồ ASCII + Phân tích kỹ thuật
* **Nội dung:**
  * **Cấu trúc:** Chuỗi `Brand + [SEP] + Target (+ [SEP] Context)` đi qua Vietnamese Transformer (ViSoBERT / PhoBERT) $\rightarrow$ Pooling Vector $\rightarrow$ Dropout $\rightarrow$ Linear Classification Head $\rightarrow$ Softmax.
  * **Ưu điểm lớn:** Cơ chế Self-Attention token-level cho phép thương hiệu tương tác trực tiếp với từng từ ngữ biểu cảm trong bình luận, rất nhạy bén với Target-conditioned Sentiment.
  * **Hạn chế:** Cần encode $K$ lần nếu bình luận nhắc tới $K$ thương hiệu.
* **Speaker Notes:**
  > *"Mô hình Cross-Encoder đóng vai trò là mốc chuẩn mực (strong baseline). Với khả năng cross-attention trực tiếp giữa thương hiệu và câu từ, đây là mô hình có độ nhạy cảm xúc cao nhất đối với từng thương hiệu cụ thể."*

---

### Slide 10: Kiến Trúc Nâng Cao 2: Hierarchical Multi-Task Learning (MTL)
* **Theme:** Light Mode | Layout: Sơ đồ nhánh đa nhiệm + Công thức toán
* **Nội dung:**
  * **Cấu trúc:** Một Shared Vietnamese Encoder duy nhất $\rightarrow$ sinh ra Comment Vector $h_c$:
    * *Nhánh 1 (Topic Head):* $h_c \rightarrow$ 13 logits phân loại chủ đề (tính loss 1 lần trên mỗi `comment_id`).
    * *Nhánh 2 (Brand Fusion Sentiment Head):* Kết hợp $h_c$ với Brand Embedding $h_b$ thông qua phép biến đổi phi tuyến:
      $$h_f = [h_c; h_b; |h_c - h_b|; h_c \odot h_b] \rightarrow \text{Sentiment Head (3 logits)}$$
  * **Hàm tổn thất kết hợp:**
    $$L = L_{\text{sentiment}} + \lambda L_{\text{topic}}$$
  * **Mục tiêu:** Tiết kiệm chi phí GPU khi chạy inference song song cả 2 nhiệm vụ.
* **Speaker Notes:**
  > *"Kiến trúc Multi-task Learning cho phép encode nội dung một lần duy nhất rồi phân nhánh cho cả 2 tác vụ. Chúng tôi sẽ theo dõi sát sao tập validation để xem liệu việc học chung này mang lại lợi ích cộng hưởng hay gây ra hiện tượng xung đột nhiệm vụ (Negative Transfer)."*

---

### Slide 11: Lộ Trình Thực Nghiệm: 8 Thí Nghiệm Đối Sánh Chuẩn Hóa
* **Theme:** Light Mode | Layout: Bảng danh mục 8 thí nghiệm (E01 – E08)
* **Nội dung:**
  | Mã | Bài toán | Mô hình | Cấu hình Input | Mục tiêu thực nghiệm |
  |---|---|---|---|---|
  | **E01** | Sentiment | TF-IDF + Linear SVM | Brand + Target (+ Context) | Baseline học máy cổ điển |
  | **E02** | Sentiment | ViSoBERT | Brand + Target (+ Context) | Transformer mạng xã hội |
  | **E03** | Sentiment | PhoBERT-base-v2 | Brand + Target (+ Context) (PyVi) | Transformer tiếng Việt chuẩn |
  | **E04** | Topic | TF-IDF + Linear SVM | Target (+ Context), 13 lớp | Baseline cổ điển Topic |
  | **E05** | Topic | ViSoBERT | Target (+ Context), 13 logits | Transformer mạng xã hội |
  | **E06** | Topic | PhoBERT-base-v2 | Target (+ Context) (PyVi) | Transformer tiếng Việt chuẩn |
  | **E07** | Joint (MTL) | Shared ViSoBERT | Target+Context & Brand Fusion | Đo lường hiệu quả Multi-task |
  | **E08** | Challenger | Qwen3.5-4B LoRA SFT | Task prefix + Chat Prompt | Đánh giá thế hệ SLM Open-weight |
* **Speaker Notes:**
  > *"Đây là kế hoạch 8 thí nghiệm đối sánh có kiểm soát. Chúng tôi đi từ mô hình cổ điển TF-IDF, đến các pretrained encoder chuyên ngữ tiếng Việt, mô hình học đa nhiệm và mô hình ngôn ngữ nhỏ SLM thế hệ mới."*

---

### Slide 12: Giao Thức Đánh Giá Đa Chiều & Tiêu Chí Lựa Chọn Mô Hình
* **Theme:** Light Mode | Layout: 2 Cột tiêu chuẩn
* **Nội dung:**
  * **Cột 1: Hệ thống Chỉ số Đánh giá (Metrics):**
    * *Macro-F1 (Chỉ số quyết định):* Phản ánh công bằng chất lượng phân loại trên toàn bộ các lớp trong điều kiện dữ liệu mạng xã hội mất cân bằng.
    * *Per-class / Per-topic F1:* Theo dõi chặt chẽ nhãn Tiêu cực (Negative F1) để cảnh báo sớm khủng hoảng truyền thông; kiểm soát các chủ đề ít mẫu (T09, T11).
    * *Confusion Matrix:* Phân tích chuyên sâu các cặp nhầm lẫn phổ biến.
  * **Cột 2: Tiêu chí Lựa chọn Mô hình Triển khai:**
    * *Chất lượng:* Macro-F1 cao nhất và độ ổn định qua các random seeds.
    * *Hiệu năng vận hành:* Độ trễ P95 latency < 50ms, thông lượng (throughput) cao.
    * *Chi phí hạ tầng:* Mức tiêu hao VRAM/RAM tối ưu.
    * *Giấy phép mã nguồn mở:* Đầy đủ điều kiện pháp lý phục vụ thương mại.
* **Speaker Notes:**
  > *"Việc chọn mô hình đưa vào sản xuất không chỉ nhìn vào một con số F1 duy nhất mà là sự cân bằng giữa độ chính xác, tốc độ xử lý thời gian thực, chi phí máy chủ và tính sẵn sàng vận hành."*

---

### Slide 13: Ma Trận Nhận Diện Rủi Ro Kỹ Thuật & Giải Pháp Phòng Ngừa
* **Theme:** Light Mode | Layout: Bảng phân tích rủi ro & giải pháp
* **Nội dung:**
  1. *Mất cân bằng 13 chủ đề:* Sử dụng Weighted Cross Entropy & Focal Loss; theo dõi per-topic F1.
  2. *Rò rỉ luồng thảo luận (Thread Leakage):* Ngăn chặn triệt để bằng GroupKFold Split theo `thread_id`.
  3. *Rò rỉ ngữ cảnh (Context Leakage):* Thiết lập các bài kiểm thử khuyết trường (Ablation Test) để bảo đảm mô hình không bỏ quên Target.
  4. *Học vẹt thương hiệu (Brand Memorization):* Kiểm thử tráo đổi thương hiệu (Brand-Swap Test) kiểm chứng tính nhạy bén ngữ cảnh.
  5. *Xung đột nhiệm vụ trong MTL (Negative Transfer):* Đối chiếu trực tiếp với các mô hình đơn nhiệm; chỉ sử dụng MTL nếu cả hai tác vụ cùng duy trì hoặc tăng chất lượng.
* **Speaker Notes:**
  > *"Mọi rủi ro tiềm ẩn trong quá trình huấn luyện và vận hành mô hình đã được nhận diện trước và gắn liền với các chốt chặn kỹ thuật kiểm soát cụ thể."*

---

### Slide 14: Kế Hoạch Triển Khai & Các Mốc Công Việc Sắp Tới
* **Theme:** Dark Mode (`#0F172A`) | Layout: 4 Cột lộ trình (Giai đoạn 1 $\rightarrow$ 4)
* **Nội dung:**
  * **Giai đoạn 1: Chuẩn hóa Dữ liệu & Pipeline (Tuần 1):**
    * Hoàn thiện Text Normalizer chuẩn NFC và PyVi Word Segmenter.
    * Thiết lập Data Loader Group Split theo `thread_id`.
    * Xây dựng bộ Unit Test tự động (`tests/`).
  * **Giai đoạn 2: Huấn luyện Single-Task Baselines (Tuần 2):**
    * Huấn luyện TF-IDF + Linear SVM (E01, E04).
    * Huấn luyện các mô hình ViSoBERT & PhoBERT đơn nhiệm (E02, E03, E05, E06).
  * **Giai đoạn 3: MTL & Nâng cao với SLM LoRA (Tuần 3):**
    * Phát triển mô hình Multi-Task Joint Shared Encoder (E07).
    * Triển khai thử nghiệm LoRA Fine-Tuning Qwen3.5-4B (E08).
  * **Giai đoạn 4: Đóng gói Inference & Nghiệm thu (Tuần 4):**
    * Tích hợp Unified Inference Engine (xử lý đa thương hiệu, confidence threshold).
    * Đo lường P95 latency, throughput và VRAM tiêu thụ.
    * Tổng hợp báo cáo nghiệm thu kỹ thuật hoàn chỉnh.
* **Speaker Notes:**
  > *"Lộ trình triển khai được chia làm 4 giai đoạn rõ ràng, bảo đảm tính bài bản từ khâu chuẩn hóa dữ liệu, thiết lập baseline vững chắc, thử nghiệm chuyên sâu đến đóng gói phục vụ sản xuất. Xin trân trọng cảm ơn quý anh/chị!"*

---

## HƯỚNG DẪN SỬ DỤNG FILE TRÌNH CHIẾU

* **File PowerPoint chính:** [Vietnamese_Social_Listening_Overview.pptx](file:///d:/VSF/Sentiment_Topic_Classification/presentation/Vietnamese_Social_Listening_Overview.pptx)
* **Tỷ lệ hiển thị:** Chuẩn màn hình rộng 16:9 Widescreen (13.333" x 7.5"), tối ưu cho máy chiếu hội nghị, màn hình TV LED và chia sẻ màn hình qua MS Teams / Zoom / Google Meet.
* **Font chữ áp dụng:** `Segoe UI` và `Consolas`, hiển thị tiếng Việt có dấu sắc nét, không bị lỗi font hay vỡ layout.
* **Tái tạo slide:** Để chỉnh sửa hoặc cập nhật tự động toàn bộ slide, chạy lệnh:
  ```bash
  python presentation/generate_deck.py
  ```
