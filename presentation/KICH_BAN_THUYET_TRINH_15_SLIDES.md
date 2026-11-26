# Kịch bản Thuyết trình Trọn bộ & Cẩm nang Hiểu Sâu Kỹ thuật (15 Slides — Chuẩn `S0 → S4`)

> **Tệp slide đồng bộ:** [BERT_Twitter_Topic_Modeling_Evaluation.pptx](file:///D:/VSF/Sentiment_Topic_Classification/presentation/BERT_Twitter_Topic_Modeling_Evaluation.pptx)  
> **Báo cáo kỹ thuật gốc:** [MASTER_DEEP_LEARNING_REPORT.md](file:///D:/VSF/Sentiment_Topic_Classification/doc/MASTER_DEEP_LEARNING_REPORT.md)  
> **Cách dùng hiệu quả nhất trước khi trình bày:**  
> 1. Đọc lướt **Phần I (Từ điển Bỏ túi 25 Thuật ngữ)** trong 3 phút để nắm chắc mọi chữ in trên slide.  
> 2. Đọc to **Phần II (Kịch bản Slide 1 → 15)** 1–2 lượt — lời văn đã được viết theo đúng nhịp nói tự nhiên, câu ngắn gọn, có giải thích khái niệm lồng sẵn.  
> 3. Xem qua **Phần III (8 Câu hỏi Phản biện nhanh)** để sẵn sàng trả lời gọn gàng trong 20–30 giây khi giảng viên hỏi.

---

## MỤC LỤC

- [PHẦN I — TỪ ĐIỂN BỎ TÚI 25 THUẬT NGỮ TRÊN SLIDE](#phần-i--từ-điển-bỏ-túi-25-thuật-ngữ-trên-slide)
- [PHẦN II — KỊCH BẢN ĐỌC THUYẾT TRÌNH TỰ NHIÊN, DỄ NÓI (SLIDE 1 → SLIDE 15)](#phần-ii--kịch-bản-đọc-thuyết-trình-tự-nhiên-dễ-nói-slide-1--slide-15)
  - [Bảng phân bổ thời lượng (Tổng ~12–13 phút)](#bảng-phân-bổ-thời-lượng-15-slides--tổng-1213-phút)
  - [Slide 1 → Slide 15](#slide-1--trang-bìa-040)
- [PHẦN III — 8 CÂU HỎI HỘI ĐỒNG HAY HỎI NHẤT & CÂU TRẢ LỜI NHANH 25 GIÂY](#phần-iii--8-câu-hỏi-hội-đồng-hay-hỏi-nhất--câu-trả-lời-nhanh-25-giây)

---

# PHẦN I — TỪ ĐIỂN BỎ TÚI 25 THUẬT NGỮ TRÊN SLIDE

Mục này giải nghĩa bằng tiếng Việt đời thường toàn bộ các từ tiếng Anh và ký hiệu xuất hiện trên 15 slide của bạn.

### Nhóm 1 — Dữ liệu & Đặc thù Bài toán (Slide 1–2)
1. **Đa nhãn (*Multi-label*):** Một tweet có thể mang **nhiều chủ đề cùng lúc** (ví dụ vừa `music` vừa `celebrity`), khác với đơn nhãn (chỉ được chọn 1 trong 19).
2. **`LC = 1.708` (*Label Cardinality*):** Số chủ đề trung bình trên mỗi tweet. Con số `1.708` cho thấy hơn một nửa dữ liệu (**`51.78%` tweet**) có từ **2 chủ đề trở lên**.
3. **`Temporal Split 2020 → 2021`:** Huấn luyện mô hình trên dữ liệu năm **2020**, nhưng đem kiểm tra trên dữ liệu tương lai năm **2021** (mô phỏng đúng bài toán triển khai thực tế).
4. **Dịch chuyển thời gian (*Temporal Drift*, `d_JS = 0.1377`):** Chủ đề bàn luận và từ ngữ năm 2021 thay đổi so với năm 2020 (ví dụ hết cao điểm bầu cử Mỹ 2020). `d_JS` là độ lệch thống kê giữa hai phân phối (`0` là giống hệt, càng cao càng lệch).
5. **`WordPiece` & `[UNK]`:** Bộ tách từ của BERT (cắt câu thành các mảnh từ dựa trên từ điển 30,522 từ). Ký tự hoặc Emoji lạ không có trong từ điển bị biến thành token mù **`[UNK]` (*Unknown*)**.
6. **`BMP / Emoji` & `#camelCase`:** Các ký tự biểu tượng đặc biệt hay biến thành `[UNK]`; còn `#camelCase` là hashtag viết dính nhiều từ ghép (`#SmallYouTuberArmy`), cần tách khoảng trắng để BERT nhận ra từng từ tiếng Anh.

### Nhóm 2 — Kiến trúc Mô hình `S0 → S3` (Slide 2–4)
7. **`Backbone` vs. `Head`:**
   - **`Backbone`** là 12 tầng BERT đã học sẵn tiếng Anh (~110 triệu tham số — giống *"bộ não hiểu ngôn ngữ"*).
   - **`Head`** là lớp phân loại gắn thêm ở cuối (mới tinh, khởi tạo ngẫu nhiên — giống *"bảng quy tắc chia 19 chủ đề"*).
8. **`[CLS]` & `tanh pooler`:** `[CLS]` là token đại diện đặt ở đầu câu. `tanh pooler` là lớp nén hàm `tanh` mặc định của HuggingFace sau `[CLS]`; vì $\tanh'(z) \le 1$ dễ làm yếu tín hiệu sửa lỗi truyền ngược, nên bước `S1` loại bỏ lớp này.
9. **`Differential LR` (`lr_head = 5e-4`, gấp `25×`):** Tách 2 tốc độ học riêng biệt trong `AdamW`: giữ `Backbone` học chậm (`2e-5`) để không quên kiến thức tiếng Anh cũ, còn cho `Head` mới học nhanh gấp 25 lần (`5e-4`) để kịp bắt được các lớp hiếm.
10. **`Hybrid Pool` (`ResidualHybridPooling`):** Thay vì chỉ nhìn duy nhất token `[CLS]`, ta hợp nhất song song **3 nhánh**: `[CLS]` (giữ cấu trúc câu) + `Masked Mean` (trung bình cộng các token thật, bỏ phần đệm `[PAD]`) + `Additive Attention` (mạng nhỏ `768 → 256 → 1` tự động dò tìm và phóng đại các từ khóa chủ đề phụ nằm rải rác trong câu).
11. **`LayerNorm` (*Layer Normalization*):** Lớp chuẩn hóa biên độ của vector tổng 768 chiều sau khi cộng 3 nhánh lại, tránh trường hợp độ lớn vector tăng quá cao làm bão hòa hàm `sigmoid` và giúp quá trình học ổn định khi `Head` có bước học lớn `5e-4`.
12. **`Multi-Sample Dropout` (`MSD`, `K = 5, p = 0.2`):** Khi huấn luyện, cho vector qua **5 mặt nạ Dropout (`p = 0.2`) khác nhau nhưng dùng chung 1 lớp Linear** rồi lấy trung bình lỗi để chống học vẹt từ khóa. Khi dự đoán thật, Dropout tắt hoàn toàn nên chỉ chạy đúng 1 lượt (`0 ms` phụ trội).

### Nhóm 3 — Huấn luyện, Hàm Mất mát & Ngưỡng `S4` (Slide 5–6, 9)
13. **`Epoch` & `Early Stopping (patience = 3)`:** `1 Epoch` = 1 lượt mô hình đọc hết tập huấn luyện. `Early Stopping (patience = 3)` = cho phép chạy tối đa 10 lượt, nếu **3 lượt liên tiếp** điểm validation không tăng thêm thì tự dừng và lấy lại bản tốt nhất.
14. **Hàm mất mát `BCE` vs. `Naive W-BCE` vs. `Damped W-BCE (S4)`:**
    - `BCE` chuẩn: phạt sai ở nhãn `1` và nhãn `0` ngang nhau $\to$ vì `91.01%` ô nhãn bằng `0`, gradient âm áp đảo khiến các lớp hiếm bị kéo tụt xác suất.
    - `Naive W-BCE (w = 30)`: gán trọng số phạt trực tiếp theo tỷ lệ âm/dương lên tới `30×` (`[2.07, 30.00]`) $\to$ quá gắt, làm bất ổn định gradient ở Epoch 1 và đẩy ngưỡng lệch lên `0.80`.
    - **`Damped W-BCE (S4)` (`p = 0.5, w_max = 6.0`):** Lấy căn bậc hai (`p = 0.5`) và chặn trần `6.0` để nén dải trọng số về mức an toàn **`[1.44, 6.00]`** $\to$ vừa đủ kéo lớp hiếm lên gấp 4 lần, vừa giữ nền âm rất thấp.
15. **`Focal Loss (g = 2)` & `Asymmetric Loss — ASL (g- = 2, m = 0.05)`:** Hai hàm mất mát đối chứng nổi tiếng:
    - `g` ($\gamma$): số mũ giảm phạt cho các mẫu đoán đúng quá dễ. `Focal (g=2)` giảm phạt đều cả nhánh `1` lẫn nhánh `0`, nhưng không bù theo tần suất lớp hiếm $\to$ `Macro` chỉ đạt `0.565`.
    - `ASL`: đặt `g+ = 0` (giữ nguyên 100% phạt ở nhánh `1`), dùng `g- = 2` và khoảng lề miễn phạt **`m = 0.05`** ở nhánh `0` (đoán dưới `5%` thì phạt = `0`). Nhược điểm đo được: nén nhánh `0` nhẹ tay quá làm xác suất mẫu âm trôi lên **`0.132`** (`gấp 4.1× S4`).
16. **Xác suất mẫu Dương (`p_pos`) vs. Xác suất mẫu Âm (`p_neg` — Slide 5):**
    - `p_pos` (chấm xanh): Xác suất trung bình BERT đoán trên các nhãn **thực sự đúng (`y = 1`)** $\to$ càng gần `1.0` càng tốt (`S4` đạt **`0.547`** ở nhóm 6 lớp hiếm).
    - `p_neg` (chấm đỏ): Xác suất trung bình BERT đoán trên các nhãn **không phải chủ đề đó (`y = 0`)** $\to$ càng gần `0.0` càng sạch (`S4` giữ ở **`0.032`**).
17. **Ngưỡng `τ = 0.60` (*Global Threshold*) & Quá khớp Validation (*Overfitting*):** Mức xác suất cắt quyết định ($\hat{p}_c \ge 0.60$ thì gán nhãn `1`). *Quá khớp ngưỡng Validation* xảy ra khi tối ưu ngưỡng riêng cho từng lớp trên tập validation nhỏ (`N = 573`): điểm Validation tăng giả tạo lên `0.6773`, nhưng ra tập kiểm thử 2021 lại tụt xuống `0.5730`. Dùng 1 ngưỡng toàn cục `τ = 0.60` trên `S4` tránh được lỗi này.

### Nhóm 4 — Đánh giá & Phân tích Lỗi (Slide 7–15)
18. **`6/19 → 0/19` lớp có `F1 = 0`:** Trong 19 chủ đề, mô hình gốc `S0 @ 0.50` có tới **6 chủ đề hiếm luôn bị đoán bằng `0`** (`F1 = 0`). Sau cải tiến từ `S1 → S4`, số lớp bị bỏ rơi giảm về **`0/19`** (cả 19 chủ đề đều được nhận diện).
19. **`TP`, `FP`, `FN`:** `TP` = đoán đúng nhãn có thật; `FP` (*Dương tính giả*) = đoán nhầm nhãn không có; `FN` (*Âm tính giả*) = bỏ sót nhãn có thật.
20. **`Micro-F1` vs. `Macro-F1`:** `Micro-F1` gộp mọi quyết định của 19 lớp tính chung (phản ánh độ chính xác tổng thể); `Macro-F1` tính `F1` từng lớp rồi chia trung bình cho 19 (lớp hiếm quan trọng ngang lớp đông).
21. **`Exact Match (45.32%)`:** Tỷ lệ số tweet mà mô hình dự đoán **trùng khớp 100% tập chủ đề thật** (không thừa, không thiếu nhãn nào).
22. **`Head` vs. `Tail`:** `Head` là 6 lớp phổ biến nhất; `Tail` (Đuôi dài) là 6 lớp hiếm nhất.
23. **Độ lệch chuẩn 3 Seed (`σ ≤ 0.0066`):** Chạy lại toàn bộ quá trình huấn luyện trên **3 mã ngẫu nhiên độc lập (`42, 1337, 2024`)**; độ lệch chuẩn `σ ≤ 0.0066` chứng minh kết quả ổn định, tái lập được.
24. **Phân bố `Pareto` lỗi & Trần Bayes (*Bayes Ceiling*):** `Pareto` là hiện tượng số ít lớp tạo ra phần lớn lỗi (`celebrity 190 FP + film_tv 90 FP = 37.2%` tổng `FP` ở `S4`). *Trần Bayes* là giới hạn tự nhiên của dữ liệu văn bản khi bị ẩn liên kết `{{URL}}` hay thiếu ảnh đính kèm.
25. **`Baseline`, `SOTA (COLING 2022)`, Đối chứng (*Ablation*):** `Baseline` là mốc cơ sở (`TF-IDF`, `S0`); `SOTA` là mốc tốt nhất của nghiên cứu gốc `Antypas et al. (2022)`; *Đối chứng* là thí nghiệm giữ nguyên kiến trúc `S3` rồi thay từng hàm mất mát hoặc từng chiến lược ngưỡng để kiểm chứng.

---

# PHẦN II — KỊCH BẢN ĐỌC THUYẾT TRÌNH TỰ NHIÊN, DỄ NÓI (SLIDE 1 → SLIDE 15)

## Bảng Phân bổ Thời lượng (15 Slides — Tổng ~12–13 phút)

| Nhóm Slide | Nội dung chính | Thời lượng |
| :--- | :--- | :---: |
| **Slide 1 – 2** | Mở đầu & Tóm tắt chiến lược 5 bước `S0 → S4` từ phân tích dữ liệu EDA | 1 phút 20 giây |
| **Slide 3 – 6** | **Phần 4 (Mô hình hóa):** `S1` (Differential LR), `S2` (TweetTextCleaner), `S3` (`Hybrid Pool + MSD`), `S4` (`Damped W-BCE + τ=0.60`), chiến lược 10 Epochs + Early Stopping | 3 phút 40 giây |
| **Slide 7 – 10** | **Phần 5 (Đánh giá):** Khái quát hóa 2020→2021, Bảng tổng kết & Triển khai `S4`, Đối chứng 5 hàm loss & Quá khớp ngưỡng, Ổn định qua 3 hạt giống | 3 phút 00 giây |
| **Slide 11 – 14** | **Phân tích Lỗi & 10 Ví dụ Thực tế `test_2021`** (Pareto `FP`, 19 chủ đề `S0→S4`, 10 tweet minh họa trực tiếp) | 3 phút 30 giây |
| **Slide 15** | Lộ trình nâng cấp tiếp theo & 3 kết luận cốt lõi | 0 phút 50 giây |

---

### SLIDE 1 — Trang bìa (~0:35)
> `[Thao tác: Giữ giọng bình tĩnh, rõ ràng, nhìn bao quát hội đồng.]`

"Kính thưa thầy/cô và các bạn, hôm nay em xin trình bày báo cáo dự án môn học về chủ đề: **Phân loại Chủ đề Đa nhãn trên Twitter bằng mô hình BERT**.

Trong báo cáo này, tụi em sử dụng một kiến trúc xương sống thống nhất là `bert-base-uncased` với 110 triệu tham số trên bộ dữ liệu chuẩn gồm 19 chủ đề của Twitter, huấn luyện ở năm 2020 và đánh giá trực tiếp khả năng khái quát hóa sang dữ liệu tương lai năm 2021. Thay vì trình bày rời rạc nhiều mô hình, phần trình bày tập trung vào **Phần 4 (Mô hình hóa)** và **Phần 5 (Đánh giá)**: giải thích cách tụi em chẩn đoán lỗi của BERT mặc định và cải tiến từng bước cho đến phiên bản hoàn chỉnh cuối cùng."

---

### SLIDE 2 — Chiến lược Mô hình hóa `S0 → S4` (~0:45)
> `[Chỉ qua 2 ô trên cùng bên trái, rồi lướt theo 5 thẻ S0 → S4 bên dưới.]`

"Toàn bộ thiết kế mô hình hóa ở Phần 4 đều xuất phát từ **3 đặc thù khó của dữ liệu** mà bước khám phá EDA đã chỉ ra:
- Thứ nhất, dữ liệu **mất cân bằng rất nặng**: hơn `91%` ô nhãn bằng `0` (tỷ lệ lệch `20.18 : 1`), nên mô hình dễ bỏ qua các chủ đề hiếm.
- Thứ hai, **mật độ đa nhãn cao**: `51.78%` tweet mang từ 2 chủ đề trở lên, nghĩa là từ khóa chủ đề nằm rải rác trong câu.
- Và thứ ba là sự **dịch chuyển phân phối thời gian** từ năm 2020 sang năm 2021, cộng thêm các thẻ mặt nạ như `{{USERNAME}}`, `{@Entity@}` và 741 ký tự Emoji dễ bị tách lỗi.

Để biết chính xác cải tiến nào thực sự có tác dụng, tụi em thiết kế lộ trình thực nghiệm gồm **5 bước kế tiếp nhau từ `S0` đến `S4`**, mỗi bước chỉ thay đổi đúng một yếu tố: bắt đầu từ BERT mặc định `S0`, sang `S1` mở khóa tốc độ học cho lớp đầu ra, `S2` chuẩn hóa văn bản cho bộ tách từ WordPiece, `S3` nâng cấp kiến trúc gộp đặc trưng `Hybrid Pool`, và chốt lại ở `S4` với hàm mất mát cân bằng `Damped W-BCE` cùng ngưỡng `τ = 0.60`."

---

### SLIDE 3 — Kiến trúc Tổng thể (`S1 → S2`) (~1:00)
> `[Chỉ vào hình so sánh 2 cột S0 (trái) và S1 → S4 (phải) ở nửa trái slide.]`

"Nhìn vào sơ đồ đối chiếu ở bên trái, câu hỏi đầu tiên là: *Tại sao mô hình BERT mặc định `S0` lại đạt kết quả kém, thậm chí có tới `6/19` chủ đề hiếm bị đoán bằng `0` hoàn toàn?*

Lý do nằm ở cấu trúc mặc định của HuggingFace: `S0` đặt thêm một lớp nén phi tuyến `tanh` lên đầu vector `[CLS]` và ép cả **Backbone** (12 tầng BERT đã học sẵn tiếng Anh) lẫn **Head** (lớp phân loại 19 chủ đề mới khởi tạo ngẫu nhiên) học chung một tốc độ rất nhỏ là `2e-5`. Dưới áp lực của 91% nhãn âm, lớp Head học quá chậm và hàm `tanh` làm yếu tín hiệu truyền ngược, khiến các chủ đề ít dữ liệu chưa kịp học đã bị kéo tụt về `0`.

Ở bước **`S1`**, tụi em loại bỏ lớp `tanh pooler`, nối thẳng đầu ra 768 chiều vào lớp phân loại, đồng thời tách đôi tốc độ học: giữ Backbone ở mức `2e-5` để bảo toàn tri thức ngôn ngữ, nhưng tăng tốc độ học của Head lên **`5e-4` (gấp 25 lần)**. Chỉ thay đổi này đã đưa số lớp bị `F1 = 0` từ `6/19` về **`0/19`** và nâng `Macro-F1` trên tập 2021 thêm `+11.63` điểm.

Sang bước **`S2`**, tụi em đưa vào bộ làm sạch **`TweetTextCleaner`** thiết kế riêng cho WordPiece: không xóa từ nối gây đứt mạch ngữ pháp của BERT, mà chỉ bóc cặp ngoặc nhọn nhiễu `{@Entity@}` thành `@ Entity`, đổi `{{URL}}` thành cụm từ giữ ngữ cảnh chia sẻ `http link`, tách các hashtag viết dính `#camelCase` và chuyển toàn bộ 741 ký hiệu Emoji sang chữ để số token lỗi `[UNK]` bằng **`0`**. Nhờ đó, `S2` giảm ngay `67` ca đoán nhầm Dương tính giả trên tập 2021.

Tuy nhiên, điểm yếu còn lại của `S1–S2` là vẫn chỉ đọc duy nhất token `[CLS]` ở đầu câu, nên ở nhóm tweet phức tạp 3+ nhãn, hiệu năng mới đạt `0.6735`. Đó là động lực để tụi em làm bước `S3`."

---

### SLIDE 4 — `S3`: `Attention Pooling` & `Multi-Sample Dropout` (~0:55)
> `[Chỉ vào sơ đồ 3 nhánh Pooling (trái) và 5 nhánh Dropout (phải).]`

"Để giải quyết giới hạn của vector `[CLS]` đơn lẻ trên các tweet nhiều chủ đề, bước **`S3`** bổ sung kiến trúc **`Hybrid Pool` (Gộp Lai Phần dư)** chỉ tốn thêm khoảng 199 nghìn tham số — tức chưa tới `0.2%` tổng kích thước BERT.

Thay vì chỉ lấy một điểm đầu câu, mô hình kết hợp song song **3 nhánh**:
1. Giữ nguyên vector **`[CLS]`** làm trục ổn định;
2. Cộng thêm **trung bình toàn câu (`Masked Mean`)** trên các token thật, bỏ qua phần đệm `[PAD]`;
3. Và đặc biệt là nhánh **chú ý cộng (`Additive Attention Pooling`)** để tự động rọi đèn và gán trọng số cao cho những từ khóa chủ đề phụ nằm rải rác ở bất kỳ đâu trong tweet. Sau khi cộng 3 nhánh theo trọng số tự học, lớp **`LayerNorm`** sẽ chuẩn hóa biên độ vector để tránh bão hòa `sigmoid` trước khi phân loại.

Bên phải là kỹ thuật **`Multi-Sample Dropout`**: khi huấn luyện, vector sau gộp đi qua **5 mặt nạ Dropout (`p = 0.2`) khác nhau nhưng chia sẻ chung một ma trận trọng số Linear**, giúp mô hình học chắc chắn hơn thay vì dựa vào một vài từ khóa dễ học vẹt của năm 2020. Lúc suy luận thực tế, Dropout tắt đi nên vẫn chỉ chạy 1 lượt duy nhất, không tăng độ trễ. Nhờ `S3`, mô hình thu hồi thêm `+62 True Positives` và đẩy nhóm tweet **`3+` nhãn tăng `+3.65` điểm**."

---

### SLIDE 5 — `S4`: `Damped W-BCE` & Ngưỡng Toàn cục `τ = 0.60` (~0:55)
> `[Chỉ vào công thức S4 bên trái trên, bảng ngưỡng ở trái dưới, rồi chỉ vào biểu đồ hai chấm bên phải.]`

"Sau khi hoàn thiện kiến trúc đặc trưng ở `S3`, bước **`S4`** giải quyết bài toán mất cân bằng nhãn và chọn ngưỡng quyết định.

Trong bài toán lệch lớp `91%` số `0`, nếu ta lấy tỷ lệ gốc $\frac{\text{số âm}}{\text{số dương}}$ làm trọng số phạt (`Naive W-BCE`), các lớp cực hiếm sẽ bị nhân trọng số lên tới **30 lần (`[2.07, 30]`)** — mức phạt quá mạnh này làm gradient bị bất ổn định ở Epoch đầu và đẩy ngưỡng dự đoán lệch lên tận `0.80`. Vì vậy, tụi em sử dụng **`Damped W-BCE` (trọng số giảm chấn)** bằng cách lấy căn bậc hai (`p = 0.5`) và chặn trần `w_max = 6.0`, nén toàn bộ trọng số 19 lớp gọn trong dải **`[1.44, 6.00]`**.

Biểu đồ bên phải cho thấy trực giác rất rõ: chấm đỏ là xác suất đoán trung bình trên nhãn sai (`y = 0`, càng gần `0` càng sạch), chấm xanh là xác suất trung bình trên nhãn đúng (`y = 1`, càng tiến về `1` càng tốt). Ở nhóm 6 lớp hiếm bên phải, mô hình gốc `S0` bị đè chấm xanh xuống chỉ còn `0.140`. Hàm đối chứng `ASL` nâng được chấm xanh lên nhưng lại làm chấm đỏ bị trôi lên tận `0.132` (gấp `4.1` lần `S4`). Riêng **`S4 Damped W-BCE`** vừa nâng chấm xanh lên gấp 4 lần (`0.547`) vừa giữ chấm đỏ rất sạch ở mức **`0.032`**.

Và vì phân phối xác suất đã được cân bằng sẵn, ở bảng bên trái dưới, chỉ cần dùng **một ngưỡng toàn cục duy nhất `τ = 0.60`** là đạt hiệu năng khái quát hóa cao nhất trên tập 2021 (**`0.7186 / 0.5808`**), tránh được rủi ro quá khớp khi cố tinh chỉnh ngưỡng riêng cho từng lớp trên tập validation nhỏ chỉ có 573 câu."

---

### SLIDE 6 — Động lực học Huấn luyện (`10 Epochs + Early Stopping`) (~0:50)
> `[Chỉ vào 2 đồ thị theo Epoch và 3 ô giải thích bên phải.]`

"Sang Slide 6 là lý do tụi em chọn chạy tối đa **10 Epochs kết hợp Early Stopping (`patience = 3`)**, thay vì cắt cứng ở 4 epochs như nhiều hướng dẫn fine-tune BERT thông thường.

Nhìn vào đường cong Validation Macro-F1 bên phải: mô hình mặc định `S0` ở Epoch 4 mới chỉ đạt `0.417` và phải chạy tới **Epoch 8/10** mới lên đỉnh `0.547`. Nếu dừng cứng ở 4 epoch thì đánh giá `S0` sẽ thiếu công bằng. Ở thái cực ngược lại, bộ khung **`S3` và `S4`** nhờ có `Hybrid Pool` và `Multi-Sample Dropout` đã hội tụ đỉnh ngay tại **Epoch 3**, rồi sớm dừng an toàn tại Epoch 6 khi mất mát huấn luyện tiếp tục giảm sâu. Nhờ cơ chế dừng sớm này, mô hình khóa lại được trạng thái tổng quát hóa tốt nhất trước khi bị quá khớp vào từ khóa năm 2020."

---

### SLIDE 7 — Khái quát hóa Thời gian (`2020 → 2021`) (~0:45)
> `[Chỉ vào 2 đồ thị test_2020 (trái) và test_2021 (phải).]`

"Bắt đầu từ **Phần 5 (Đánh giá)**, biểu đồ Slide 7 chỉ ra một điểm rất thú vị giữa hai mốc thời gian.

Nếu chỉ nhìn tập cùng thời điểm `test_2020` bên trái, hai bước `S1` và `S2` trông có vẻ cao nhất (`0.750–0.753 Micro-F1`). Nhưng khi đưa sang dữ liệu tương lai `test_2021` bên phải, `S1` và `S2` lại bị suy giảm mạnh từ `-4.33` đến `-4.40` điểm phần trăm vì đã khớp quá sát vào các sự kiện năm 2020.

Ngược lại, tổ hợp **`S3 → S4`** tuy nhường nhẹ `1.4` điểm ở năm 2020 nhưng thu hẹp mức suy giảm sang năm 2021 xuống chỉ còn **`-1.74` điểm — tức giảm được `60%` độ trôi dạt** — để vươn lên đứng đầu cả `Micro-F1` (`0.7186`) lẫn `Macro-F1` (`0.5808`) trên tập kiểm thử tương lai. Tổng cộng từ mô hình mặc định `S0 @ 0.50` lên `S4`, mô hình tăng **`+4.81` điểm Micro-F1**, **`+26.57` điểm Macro-F1** và thu hồi thêm **`+75` nhãn đúng**."

---

### SLIDE 8 — Bảng Tổng kết So sánh & Khuyến nghị Triển khai (~0:45)
> `[Chỉ qua bảng Leaderboard bên trái và 3 thẻ nổi bật bên phải.]`

"Bảng tổng kết này đặt hệ thống `S0 → S4` cạnh Baseline từ vựng (`TF-IDF + Logistic Regression`) và nghiên cứu chuẩn gốc **Antypas et al. (COLING 2022)** dùng `RoBERTa` và `TimeLMs` tiền huấn luyện riêng trên 58 triệu tweet.

Điểm đáng chú ý là dù `bert-base-uncased` chỉ học từ văn bản phổ thông chứ không tiền huấn luyện trước trên Twitter, quy trình 4 bước của dự án tại **`S4`** vẫn vượt mốc `TimeLMs-2020` tới **`+6.36` điểm Micro-F1** và **`+12.98` điểm Macro-F1** trên `test_2021`, đồng thời có độ ổn định theo thời gian gấp hơn **4 lần** so với `TF-IDF` (`-1.74` so với `-7.36`). Tỷ lệ **Exact Match** — tức đoán khớp hoàn toàn 100% tập chủ đề trên một tweet — cũng đạt đỉnh **`45.32%`**, nghĩa là gần một nửa số tweet tương lai được đoán đúng tuyệt đối, và sẵn sàng triển khai thực tế với **1 ngưỡng gọn nhẹ `τ = 0.60`**."

---

### SLIDE 9 — Thí nghiệm Đối chứng: Hàm Loss & Ngưỡng Validation (~0:45)
> `[Chỉ sang Panel A bên trái rồi sang Panel B bên phải.]`

"Slide 9 là phần kiểm chứng lại hai quyết định ở bước `S4`:
- Ở **biểu đồ A (bên trái)**, trên cùng một kiến trúc `S3`, hàm **`Damped W-BCE (S4)`** đạt `Macro-F1` cao nhất (`0.581`), vượt cả `BCE chuẩn`, `Focal Loss` (`0.565`), `Naive W-BCE w=30` (bị lệch ngưỡng lên `0.80` làm tăng `FN` lên `817`) và `ASL` (`0.580`, vốn bị tăng nhiễu xác suất âm như đã phân tích ở Slide 5).
- Ở **biểu đồ B (bên phải)**, lý giải trực tiếp vì sao tụi em **chọn 1 ngưỡng toàn cục `τ = 0.60`** thay vì tối ưu ngưỡng riêng cho từng lớp: khi thử tối ưu ngưỡng theo từng lớp trên 573 mẫu validation, `Val Macro-F1` đạt tới `0.677` trông rất cao, nhưng mang sang `test_2021` lại suy giảm thẳng **`-10.4` điểm** xuống còn `0.573` — thua cả ngưỡng cố định `0.50` (`0.578`). Điều này chứng minh dữ liệu validation nhỏ rất dễ gây **quá khớp ngưỡng**, và giữ ngưỡng toàn cục `τ = 0.60` trên `S4` là phương án khái quát hóa tốt nhất."

---

### SLIDE 10 — Độ ổn định Đa Hạt giống (~0:40)
> `[Chỉ vào biểu đồ trung bình ±Std (trái), biểu đồ từng Seed (phải) và bảng bên dưới.]`

"Để chắc chắn kết quả `S4` không phụ thuộc vào một lần chia hạt giống ngẫu nhiên, tụi em chạy lặp lại mô hình trên **3 hạt giống độc lập (`42, 1337, 2024`)**.

Số liệu trên bảng và hai biểu đồ cho thấy cả 3 lần chạy đều vượt sâu mốc `COLING 2022` từ `+5.0` đến `+6.4` điểm Micro và `+11.7` đến `+13.2` điểm Macro trên `test_2021`. Độ lệch chuẩn trên toàn bộ chỉ số rất nhỏ (**`σ ≤ 0.0066`** trên `test_2021` và **`≤ 0.0061`** trên `test_2020`), khẳng định quy trình cải tiến của dự án có tính tái lập cao."

---

### SLIDE 11 — Phân tích Lỗi Đa chiều (1/4): Pareto FP & Tweet Đa nhãn (~0:45)
> `[Chỉ lần lượt qua Panel A (trái), Panel B (giữa), Panel C (phải).]`

"Từ Slide 11 trở đi là **Phân tích Lỗi Đa chiều** trên `test_2021` của mô hình cuối `S4`:
1. **Ở biểu đồ A (Phân bố Pareto lỗi):** Trong `752` ca Dương tính giả của cả 19 lớp, riêng hai lớp dễ gây liên tưởng là **`celebrity` (`190 FP`) và `film_tv` (`90 FP`) đã chiếm tới `280/752 = 37.2%`** tổng lỗi đoán nhầm — trong khi lớp đời sống `diaries` đã giảm mạnh xuống chỉ còn `67 FP`. Đây là điểm tập trung rõ nhất để cải thiện ở giai đoạn sau.
2. **Ở biểu đồ B:** Qua từng bước `S0 → S4`, `True Positives` tăng đều lên `1,882`, `False Positives` giảm từ `862 → 752` và tỷ lệ tweet bị trả về tập rỗng `[]` giảm gần một nửa từ `2.3%` xuống `1.3%`.
3. **Ở biểu đồ C:** Phân tách theo độ phức tạp nhãn, mô hình `S4` giữ đỉnh `0.7663` ở tweet 1 nhãn và tăng thêm **`+3.73` điểm** trên nhóm **tweet `3+` nhãn phức tạp** (`0.6726 → 0.7099`)."

---

### SLIDE 12 — Phân tích Lỗi Đa chiều (2/4): 19 Chủ đề & Cặp Nhầm lẫn (~0:45)
> `[Chỉ vào biểu đồ từng lớp bên trái, hộp biến động bên phải trên và bảng bên phải dưới.]`

"Nhìn trên **toàn bộ 19 chủ đề** ở biểu đồ bên trái, bước chuyển từ `S0` (chấm đỏ) sang `S4` (chấm xanh) giúp các lớp hiếm từng yếu kém phục hồi đồng loạt: `fashion` tăng `+44.9` điểm, `travel` và `learning` cùng tăng `+33.3` điểm, `arts` tăng `+22.5` điểm.

Ở bảng phân tích biến động `2020 → 2021` bên phải trên: không phải mọi chủ đề đều giảm khi sang năm mới — thực tế có tới **`9/19` chủ đề vẫn duy trì hoặc tăng điểm F1 ở năm 2021** (như `business +5.1`, `arts +4.9`, `other_hobbies +4.8`). Phần suy giảm `Macro` chủ yếu tập trung vào **dịch chuyển nội dung chính trị ở lớp `news` (`-17.1` điểm)** khi năm 2021 không còn cao điểm bầu cử Mỹ 2020. Đồng thời, bảng dưới xác nhận các cặp nhầm lẫn phổ biến ở `S1` như `music → news` (`18 → 4`) và `sports → diaries` (`12 → 3`) đều đã được **`S2–S4` phân tách rõ ràng**."

---

### SLIDE 13 — Bằng chứng Thực tế `test_2021` (1/2): Minh họa Cải thiện `S0 → S4` (~1:00)
> `[Chỉ lần lượt từ thẻ trên xuống thẻ dưới theo đúng 5 ca thực tế trên Slide 13.]`

"Để nhìn thấy trực tiếp từng bước kỹ thuật hoạt động thế nào trên câu chữ thật của năm 2021, Slide 13 đưa ra **5 tweet điển hình ứng với 5 bước nâng cấp `S0 → S4`**:
1. **Ca `Idx 48` (`[diaries, travel]` — bước `S0 → S1`):** Câu tweet kể về chuyến đi dịp nghỉ lễ với loạt hashtag `#offroad #vanlife #overland #adventure`. Mô hình gốc `S0` bỏ sót hoàn toàn `travel` (`p = 0.07`), nhưng ngay khi tăng tốc độ học của Head lên 25 lần ở `S1`, xác suất `travel` vọt lên **`0.93–0.96`** và đoán chính xác 100% từ `S1` tới `S4`.
2. **Ca `Idx 51` (`[fashion, sports]` — bước `S0 → S1`):** Câu quảng cáo áo sơ mi thể thao `Jansport ... Short Sleeve Shirt`. Tương tự, `S0` chỉ bắt được `sports` (bỏ sót `fashion = 0.05`), và Differential LR ở `S1–S4` phục hồi chuẩn xác cả hai nhãn (`0.91–0.92`).
3. **Ca `Idx 141` (`[sports]` — bước `S1 → S2`):** Câu bình luận bóng bầu dục có gắn cặp thẻ thô `{@Philadelphia Eagles@} {@Nick Foles@}`. Cặp ngoặc `{@ @}` từng làm `S1` đoán nhầm thêm nhãn `celebrity` (`0.54`). Khi `TweetTextCleaner` chuẩn hóa thành `@ Philadelphia Eagles @ Nick Foles`, nhãn nhiễu `celebrity` bị cắt ngay về `0.07–0.16`, chỉ giữ lại đúng `[sports]`.
4. **Ca `Idx 46` (`[business, news]` — bước `S2 → S3`):** Tweet về mã chứng khoán `$TSLA` trên Wall Street. Từ `S0` đến `S2` vẫn bỏ sót `business` (`0.04–0.38`) và nhầm sang `diaries` (`0.51`). Nhờ `Hybrid Pool` ở `S3` bắt trúng cụm từ khóa `$TSLA Wall Street`, `S3–S4` đạt **`0.93–0.99`** và đúng 100%.
5. **Ca `Idx 200` (`[celebrity, music]` — bước `S3 → S4`):** Bài kêu gọi bầu chọn cho `#BTS` với từ khóa `"VOTE"`. Vì có chữ `"VOTE"`, từ `S0` đến `S3` đều nhầm sang chủ đề chính trị `news` (`0.86–1.00`) và bỏ sót `music`. Đến `S4`, hàm `Damped W-BCE` cùng ngưỡng `τ = 0.60` đã hạ nhiễu `news` xuống `0.40` và đẩy `music` lên **`0.87`**, trả về đúng `[celebrity, music]`."

---

### SLIDE 14 — Bằng chứng Thực tế `test_2021` (2/2): Ca Phức tạp & Giới hạn Còn lại (~1:00)
> `[Chỉ từ trên xuống: 3 thẻ xanh cải thiện thành công, rồi nhấn mạnh 2 thẻ đỏ/cam là giới hạn còn lại.]`

"Slide 14 phân tích tiếp 3 trường hợp thành công ấn tượng và **2 giới hạn thực tế còn sót** để giữ góc nhìn trung thực của dự án:
1. **Ca `Idx 608` (`[celebrity, film_tv, music]`):** Tweet tổng hợp lượt nghe bài hát *drivers license* của `{@Olivia Rodrigo@}` mang cùng lúc 3 chủ đề. Mô hình `S0–S1` đoán sai hoàn toàn sang `[diaries]`; `S2` tìm được 2 nhãn nhưng vẫn sót `film_tv` (`0.35`); cuối cùng **`S3–S4` khôi phục trọn vẹn cả 3/3 chủ đề** với độ tự tin cao (`0.88 / 0.77 / 0.93`).
2. **Ca `Idx 172` (`[arts, learning]`):** Tweet ngắn về cấu trúc kể chuyện `#storytelling` bị `S0` bỏ trống hoàn toàn `[]`, còn `S2–S3` lại dư Dương tính giả `film_tv` (`0.44`). Nhờ ngưỡng `τ = 0.60` ở `S4`, mô hình chặn gọn `film_tv` (`0.56 < 0.60`) và dự đoán chuẩn xác 100% `[arts, learning]`.
3. **Ca `Idx 159` (`[news, science]`):** Trong câu nhắc biến đổi khí hậu `"climate change"`, `S0` và `S2` đều bỏ sót nhãn `science` (`0.25–0.26`), và chính `Attention Pooling + Damped W-BCE` đã kéo xác suất `science` lên **`0.96`** ở `S4`.

Bên dưới là **2 giới hạn trung thực** trên `S4`:
- **Ca `Idx 8` (Giới hạn Dữ liệu):** Tweet *"I just earned the God Save the Queen (Level 7) badge on `{{USERNAME}}` ! `{{URL}}`"* bị đoán thành `[gaming]` (`0.99`) vì nội dung thật nằm sau liên kết `{{URL}}` đã bị tập dữ liệu ẩn đi, chỉ còn cụm `"Level 7 / badge"` rất giống thuật ngữ trò chơi.
- **Ca `Idx 11` (Giới hạn Từ vựng Miền):** Trong tweet về nữ diễn viên `{@Viola Davis@}`, `S4` đã lọc bỏ được nhiễu `news` của `S1` (`0.67 → 0.11`), nhưng vì `bert-base-uncased` không có tri thức về tên viết tắt hai bộ phim truyền hình Mỹ `#HTGAWM` và `#PowerGhost`, mô hình vẫn bị sót nhãn `film_tv` (`0.18`)."

---

### SLIDE 15 — Hướng Phát triển & 3 Kết luận Cốt lõi (~0:50)
> `[Chỉ bảng lộ trình bên trái rồi tóm gọn 3 mục tổng kết ở khung xanh bên phải.]`

"Từ những lỗi đã đo đạc cụ thể ở các slide trước, bảng bên trái cho thấy **3 hướng nâng cấp trực tiếp cho giai đoạn tiếp theo** thay vì thử nghiệm mò mẫm:
1. Để xử lý các từ viết tắt chuyên biệt như `#HTGAWM`, có thể giữ nguyên khung kiến trúc `S1–S4` và thay xương sống sang mô hình chuyên Twitter bị khóa thời gian như `twitter-roberta-dec2020`.
2. Để giảm cụm `37.2%` Dương tính giả tại `celebrity` và `film_tv`, bổ sung nhánh mô hình hóa quan hệ đồng xuất hiện nhãn ở đầu ra.
3. Và mở rộng hiệu chuẩn chéo 5-Fold Out-of-Fold trên toàn bộ `4,585` mẫu huấn luyện nếu cần ước lượng ngưỡng sâu hơn cho nhóm lớp hiếm.

Tóm lại, dự án đã hoàn thành trọn vẹn 3 mục tiêu cốt lõi: vượt sâu mốc **COLING 2022** trên `test_2021` (`0.7186` Micro / `0.5808` Macro / `45.32%` Exact Match); chứng minh độ ổn định vượt trội `TF-IDF` gấp hơn **4 lần** trước dịch chuyển thời gian; và sẵn sàng vận hành với **một ngưỡng toàn cục gọn nhẹ `τ = 0.60`**, `0/19` lớp bị bỏ rơi và tái lập ổn định qua 3 hạt giống độc lập.

Em xin cảm ơn thầy/cô và các bạn đã lắng nghe. Rất mong nhận được các câu hỏi góp ý từ thầy/cô và các bạn ạ!"

---

# PHẦN III — 8 CÂU HỎI HỘI ĐỒNG HAY HỎI NHẤT & CÂU TRẢ LỜI NHANH 25 GIÂY

### Câu 1: *Backbone khác gì với Head, và tại sao thay đổi tốc độ học riêng cho hai phần được?*
> **Trả lời nhanh:**  
> "Dạ thưa thầy/cô, **Backbone** là 12 tầng BERT (~110 triệu tham số) đã được tiền huấn luyện sẵn kiến thức tiếng Anh nên chỉ cần bước học nhỏ `2e-5` để tinh chỉnh nhẹ mà không làm hỏng cấu trúc ngôn ngữ gốc. Còn **Head** (lớp gộp đặc trưng và lớp Linear 19 chủ đề) mới được khởi tạo ngẫu nhiên từ con số 0 và phải chịu áp lực của `91%` nhãn âm, nên cần tốc độ học lớn gấp 25 lần (`5e-4`) để định hình nhanh ranh giới cho các lớp hiếm. Về kỹ thuật, trong PyTorch bộ tối ưu `AdamW` cho phép tách các lớp thành nhiều **Parameter Groups** độc lập, nên ta gán mỗi nhóm một `learning rate` riêng hoàn toàn tự nhiên ạ."

### Câu 2: *Con số `6/19` và `0/19` trên bảng nghĩa là gì?*
> **Trả lời nhanh:**  
> "Dạ mẫu số `19` là 19 chủ đề của bài toán. Ở mô hình BERT gốc `S0` tại ngưỡng mặc định `0.50`, có tới **`6/19` chủ đề hiếm bị tê liệt hoàn toàn (`F1 = 0`)** vì xác suất dự đoán của nhóm này bị kéo tụt xuống mức trung bình `0.140 < 0.50`. Sau khi bỏ lớp `tanh` và tăng tốc độ học của Head từ `S1` trở đi, toàn bộ 19 lớp đều được mô hình nhận diện, đưa số lớp có `F1 = 0` về **`0/19`** ạ."

### Câu 3: *Tại sao phải thêm `ResidualHybridPooling` (`Hybrid Pool`) và `LayerNorm` ở bước `S3`?*
> **Trả lời nhanh:**  
> "Dạ vì hơn một nửa dữ liệu (`51.78%` tweet) có từ 2 chủ đề trở lên, nằm ở các vị trí khác nhau trong câu nên nếu chỉ đọc duy nhất token `[CLS]` thì chủ đề phụ dễ bị lu mờ. `Hybrid Pool` ghép song song `[CLS]`, trung bình các từ thật (`Masked Mean`) và `Additive Attention` để tự bắt đúng các từ khóa chủ đề phụ — giúp nhóm tweet `3+` nhãn tăng `+3.65` điểm. Còn **`LayerNorm`** đặt ngay sau phép cộng 3 nhánh có tác dụng chuẩn hóa lại độ lớn của vector tổng 768 chiều, chống bão hòa `sigmoid` và giữ quá trình học ổn định ở tốc độ `5e-4` ạ."

### Câu 4: *Tại sao `Damped W-BCE` lại dùng căn bậc hai (`p = 0.5`) và chặn trần `6.0`?*
> **Trả lời nhanh:**  
> "Dạ vì nếu lấy trực tiếp tỷ lệ âm/dương (`Naive W-BCE`, dải trọng số `[2.07, 30]`), việc phạt lớp hiếm tới 30 lần làm bất ổn định gradient ngay Epoch 1 và đẩy ngưỡng lệch lên `0.80`, gây bỏ sót tới `817 FN`. Khi lấy căn bậc hai (`p = 0.5`) và chặn trần `6.0`, dải trọng số được làm dịu về **`[1.44, 6.00]`** — vừa đủ nâng xác suất nhóm lớp hiếm lên gấp 4 lần (`0.140 → 0.547`) mà vẫn giữ nền âm rất sạch (`0.032`) ạ."

### Câu 5: *Focal Loss (`g = 2`) và Asymmetric Loss (`g- = 2, m = 0.05`) khác gì nhau và sao thua `Damped W-BCE`?*
> **Trả lời nhanh:**  
> "Dạ ký hiệu `g` ($\gamma$) là số mũ giảm phạt cho mẫu dễ: **Focal Loss (`g = 2`)** bình phương để giảm phạt cho cả nhãn `1` lẫn nhãn `0` khi đoán dễ, nhưng không bù theo tần suất lớp hiếm nên `Macro-F1` chỉ đạt `0.565`. Còn **ASL (`g- = 2, m = 0.05`)** giữ nguyên 100% lực kéo ở nhãn `1` (`g+ = 0`), và chỉ giảm phạt ở nhãn `0` bằng mũ `2` kèm khoảng miễn phạt `m = 0.05` (đoán dưới 5% thì phạt bằng 0). Nhược điểm là nén nhãn `0` nhẹ quá khiến xác suất trung bình trên nhãn sai bị trôi lên **`0.132`** (gấp `4.1` lần `S4`), dễ gây báo nhiễu ạ."

### Câu 6: *Xác suất mẫu Dương (`y=1`) và xác suất mẫu Âm (`y=0`) ở Slide 5 hiểu như thế nào?*
> **Trả lời nhanh:**  
> "Dạ hai chữ Dương và Âm là nói về đáp án thật chứ không phải xác suất bị mang dấu trừ ạ. **Chấm xanh (mẫu Dương, `y = 1`)** là xác suất trung bình mô hình đoán cho các câu thực sự đúng chủ đề đó — càng gần `1.0` càng tốt. **Chấm đỏ (mẫu Âm, `y = 0`)** là xác suất trung bình đoán cho các câu không thuộc chủ đề đó — càng gần `0.0` càng ít nhiễu. `S4` tốt nhất vì khoảng cách giữa chấm đỏ (`0.032`) và chấm xanh (`0.547`) rộng và tách bạch nhất ạ."

### Câu 7: *Tại sao chỉ dùng 1 ngưỡng toàn cục `τ = 0.60` mà không tối ưu ngưỡng riêng từng lớp?*
> **Trả lời nhanh:**  
> "Dạ như kết quả thực nghiệm ở Slide 9 Panel B, tập validation 2020 chỉ có `573` mẫu nên một số lớp hiếm chỉ có 12–15 mẫu dương. Khi tối ưu ngưỡng riêng cho từng lớp, điểm trên validation tăng giả tạo lên `0.677` nhưng mang sang `test_2021` lại suy giảm thẳng **`-10.4` điểm** xuống `0.573` (thua cả ngưỡng mặc định `0.50`). Vì vậy `S4` dùng **1 ngưỡng toàn cục `τ = 0.60`** giúp tránh hiện tượng quá khớp này và đạt khái quát hóa tốt nhất ạ."

### Câu 8: *Tại sao không dùng `twitter-roberta` ngay từ đầu thay cho `bert-base-uncased`?*
> **Trả lời nhanh:**  
> "Dạ chọn `bert-base-uncased` là chủ đích thiết kế thí nghiệm có kiểm soát của nhóm để tách bạch đóng góp thuần túy của kỹ thuật làm sạch văn bản, kiến trúc `Hybrid Pool`, hàm loss `Damped W-BCE` và ngưỡng `τ = 0.60`, không dựa vào lợi thế từ vựng Twitter có sẵn. Kết quả là dù xuất phát từ BERT phổ thông, `S4` vẫn vượt mốc `TimeLMs-2020` của COLING 2022 tới `+6.36` điểm Micro và `+12.98` điểm Macro. Ở giai đoạn tiếp theo tại Slide 15, việc thay xương sống sang `twitter-roberta-dec2020` sẽ giúp giải quyết tiếp các ca viết tắt mới như `#HTGAWM` ạ."
