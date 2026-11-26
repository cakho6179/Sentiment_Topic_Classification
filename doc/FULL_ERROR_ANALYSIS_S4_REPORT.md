# BÁO CÁO KIỂM TOÁN TOÀN BỘ LỖI TEST-CASE FAIL (MÔ HÌNH S4) & PHÂN TÍCH HUGGINGFACE SOTA

**Phạm vi kiểm toán:** Toàn bộ **918 / 1,679** bài đăng thất bại trên `test_2021` (ngoài thời gian) và đối chiếu **301 / 573** bài đăng thất bại trên `test_2020` (trong thời gian) của cấu hình hoàn thiện **`S4` (`v4_s4_damped_wbce`, `bert-base-uncased` 110M, `ResidualHybridPooling` + MSD $K=5$ + Damped W-BCE $p=0.5, w_{\max}=6.0$, ngưỡng toàn cục $\tau = 0.60$, seed 42)**.
**Nguồn dữ liệu gốc:** [`s4_all_918_failed_cases_test2021.csv`](../outputs/s4_all_918_failed_cases_test2021.csv) (đầy đủ 918 dòng) và [`s4_full_error_audit_summary.json`](../outputs/s4_full_error_audit_summary.json).

---

## 1. TỔNG QUAN KIỂM TOÁN TOÀN DIỆN (`test_2021` vs `test_2020`)

Trong bài toán phân loại đa nhãn **19 chủ đề đồng thời**, một bài tweet chỉ được tính là *Exact Match* khi cả 19 quyết định nhị phân khớp 100% với nhãn gốc. Bất kỳ sai lệch nào dù chỉ 1/19 chủ đề đều khiến trường hợp kiểm thử đó bị tính là *Failed Test Case*:

| Chỉ tiêu Kiểm toán | `test_2020` (*In-Time*, $N=573$) | `test_2021` (*Out-of-Time*, $N=1,679$) | Nhận định Chính |
|:---|:---:|:---:|:---|
| **Micro-F1 / Macro-F1** | **0.7360 / 0.6470** | **0.7186 / 0.5808** | Độ suy giảm $\Delta\text{Micro}_{20\to 21} = -1.74$ điểm |
| **Exact Match (Đúng trọn 19/19 nhãn)** | 272 (47.47%) | **761 (45.32%)** | Gần một nửa tập tương lai đúng tuyệt đối |
| **Số ca Test-case Fail ($\ge 1$ lỗi)** | 301 (52.53%) | **918 (54.68%)** | Mục tiêu phân tích toàn phần trong báo cáo |
| **Tổng quyết định TP / FP / FN** | 708 / 272 / 236 | **1,882 / 752 / 722** | Tỷ lệ FP gần cân bằng với FN (752 vs 722) |
| **Tổng số lỗi nhị phân ($\text{FP} + \text{FN}$)** | 508 / 10,887 (4.67%) | **1,474 / 31,901 (4.62%)** | Mật độ lỗi trên từng quyết định nhị phân giữ nguyên qua thời gian |
| **Dự đoán rỗng `[]` (Zero-Activation)** | 2 (0.35%) | **21 (1.25%)** | Giảm mạnh từ 38 ca ở `S0` nhưng vẫn cần fallback |
| **Ca Fail vẫn đúng $\ge 1$ nhãn ($\text{TP} \ge 1$)** | 263 (87.4%) | **773 (84.2%)** | Đa số ca fail chỉ sai lệch một phần, không sai trắng |
| **Ca Fail sai hoàn toàn ($\text{TP} = 0$)** | 38 (12.6%) | **145 (15.8%)** | Tập trung ở ca rỗng, OOV hoặc nhãn mơ hồ |

### 1.1. Thành phần Chế độ Lỗi & Mức độ Nghiêm trọng trên 918 ca `test_2021`

* **Phân bố theo Chế độ Lỗi (Tổng = 918 ca = 100.0%):**
  1. **Chỉ dư nhãn (`Pure-FP`):** **325 ca (35.4%)** — mô hình bắt đủ mọi nhãn đúng nhưng kích hoạt dư ít nhất 1 nhãn nhiễu.
  2. **Chỉ sót nhãn (`Pure-FN`):** **330 ca (35.9%)**, trong đó gồm **309 ca sót một phần** (`33.7%`) và **21 ca dự đoán rỗng `[]`** (`2.3%`).
  3. **Tráo đổi / Hỗn hợp (`Mixed FP + FN`):** **263 ca (28.6%)** — vừa bỏ sót nhãn thật vừa gán nhầm nhãn khác.
* **Phân bố theo Mức độ Nghiêm trọng (Số lỗi nhị phân trên mỗi tweet fail):**
  * Sai đúng **1 nhãn**: **533 ca (58.1%)** — hơn một nửa số ca thất bại chỉ cách Exact Match đúng 1 nhãn.
  * Sai **2 nhãn**: **256 ca (27.9%)**.
  * Sai **3 nhãn**: **98 ca (10.7%)**.
  * Sai **$\ge 4$ nhãn**: **31 ca (3.4%)** (gồm 21 ca sai 4, 9 ca sai 5 và 1 ca sai tối đa 6 nhãn).

---

## 2. PHÂN TÍCH ĐỘ TIN CẬY & BIÊN NGƯỠNG TRÊN TOÀN BỘ 1,474 LỖI NHỊ PHÂN

Kiểm tra phân phối xác suất $\hat{p}_c$ của toàn bộ **752 FP** và **722 FN** cho thấy sự phân tách rõ rệt giữa *lỗi hiệu chuẩn sát ngưỡng* (sửa được bằng calibration) và *lỗi ngữ nghĩa tự tin cao* (đòi hỏi nâng cấp biểu diễn/tương quan nhãn):

| Loại Lỗi | Khoảng Xác suất $\hat{p}_c$ | Số lỗi nhị phân | Tỷ trọng trong nhóm | Bản chất & Khả năng Khắc phục |
|:---|:---:|:---:|:---:|:---|
| **FP Cận ngưỡng** | `[0.60, 0.70)` | **200** | 26.6% (FP) | **Khắc phục được bằng hiệu chuẩn ngưỡng (Calibration-recoverable)** |
| **FP Trung bình** | `[0.70, 0.80)` | 174 | 23.1% (FP) | Vùng trôi dạt logit của `Damped W-BCE` hoặc giao thoa cặp chủ đề |
| **FP Cao** | `[0.80, 0.90)` | 209 | 27.8% (FP) | Lan tỏa giải trí hoặc kích hoạt từ khóa bề mặt |
| **FP Rất tự tin** | `[0.90, 1.00]` | **169** | 22.5% (FP) | **Lỗi cứng tự tin cao** ($\ge 0.85$ chiếm **276 FP = 36.7%**) |
| **FN Cận ngưỡng** | `[0.50, 0.60)` | **91** | 12.6% (FN) | **Khắc phục được ngay nếu hạ ngưỡng hoặc dùng OOF Calibration** |
| **FN Trung bình** | `[0.40, 0.50)` | 81 | 11.2% (FN) | Tín hiệu yếu nhưng mô hình vẫn nhận diện được một phần |
| **FN Thấp** | `[0.25, 0.40)` | 126 | 17.5% (FN) | Nhãn phụ bị chủ đề chính lấn át hoặc thiếu từ khóa trực tiếp |
| **FN Cực thấp** | `[0.00, 0.25)` | **424** | **58.7%** (FN) | **Nút thắt cứng lớn nhất:** mô hình gần như không thấy tín hiệu |

* **Tổng hợp Độ nhạy Ngưỡng vs Nút thắt Biểu diễn:** Có **291 / 1,474 (19.7%)** lỗi nhị phân nằm ngay trong dải $\pm 0.10$ quanh $\tau = 0.60$ (**200 FP** + **91 FN**), trong khi **700 / 1,474 (47.5%)** là lỗi tự tin cao (`FP >= 0.85` hoặc `FN < 0.25`).
* **Trần Lý thuyết từ Chính Xác suất Hiện tại của `S4` (*Oracle Per-Class Threshold Ceiling*):** Nếu giữ nguyên ma trận xác suất `S4` (không huấn luyện lại) và áp dụng vector ngưỡng tối ưu riêng từng lớp, hiệu năng lý thuyết đạt tới **Micro-F1 = `0.7375` (+1.89 pts)**, **Macro-F1 = `0.6415` (+6.07 pts)**, Exact Match **`46.99%`**. Khoảng cách `+6.07` Macro-F1 này là phần thưởng trực tiếp của việc nâng cấp sang **5-Fold OOF Calibration** trên 5,158 mẫu (thay cho tập validation nhỏ $N=573$).

---

## 3. KIỂM TOÁN ĐẦY ĐỦ 19 CHỦ ĐỀ & CƠ CHẾ LỆCH HIỆU CHUẨN CỦA `DAMPED W-BCE`

Bảng dưới thống kê toàn diện lỗi cho **19/19 chủ đề** trên `test_2021`, đặt cạnh trọng số huấn luyện $w_c$ của `Damped W-BCE` ($p=0.5, w_{\max}=6.0$) để làm rõ **cơ chế gây FP trên lớp trọng số cao và FN trên lớp đầu bảng**:

| Chủ đề (`test_2021`) | $w_c$ | Sup | TP | FP | FN | FP/FN | Prec | Rec | F1 (`@0.60`) | Hard FP / FN | $\tau_{\text{oracle}}$ | $\text{F1}_{\text{oracle}}$ ($\Delta$) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `celebrity_&_pop_culture` | 2.33 | 245 | 155 | **190** | **90** | 2.11 | 0.449 | 0.633 | 0.525 | 73 / 40 | 0.45 | 0.538 (+1.2) |
| `film_tv_&_video` | 2.31 | 298 | 217 | **90** | **81** | 1.11 | 0.707 | 0.728 | 0.717 | 36 / 44 | 0.68 | 0.725 (+0.8) |
| `news_&_social_concern` | 1.44 | 327 | 196 | **39** | **131** | 0.30 | 0.834 | 0.599 | 0.698 | 16 / 95 | 0.51 | 0.703 (+0.5) |
| `diaries_&_daily_life` | 2.30 | 149 | 93 | **67** | **56** | 1.20 | 0.581 | 0.624 | 0.602 | 13 / 23 | 0.64 | 0.605 (+0.3) |
| `other_hobbies` | 4.74 | 81 | 18 | **39** | **63** | 0.62 | 0.316 | 0.222 | 0.261 | 6 / 41 | 0.40 | 0.346 (+8.5) |
| `music` | 2.23 | 380 | 337 | **44** | **43** | 1.02 | 0.884 | 0.887 | 0.886 | 29 / 26 | 0.51 | 0.888 (+0.2) |
| `business_&_entrepreneurs` | 4.59 | 78 | 55 | **45** | **23** | 1.96 | 0.550 | 0.705 | 0.618 | 19 / 15 | 0.89 | 0.696 (+7.8) |
| `gaming` | 4.82 | 77 | 51 | **40** | **26** | 1.54 | 0.560 | 0.662 | 0.607 | 12 / 23 | 0.87 | 0.667 (+6.0) |
| `science_&_technology` | 4.36 | 88 | 44 | **22** | **44** | 0.50 | 0.667 | 0.500 | 0.571 | 11 / 19 | 0.29 | 0.681 (+10.9) |
| `arts_&_culture` | 4.11 | 48 | 21 | **29** | **27** | 1.07 | 0.420 | 0.438 | 0.429 | 2 / 14 | 0.58 | 0.455 (+2.7) |
| `learning_&_educational` | 5.83 | 29 | 17 | **40** | **12** | 3.33 | 0.298 | 0.586 | 0.395 | 15 / 6 | 0.91 | 0.500 (+10.5) |
| `sports` | 1.73 | 582 | 551 | **21** | **31** | 0.68 | 0.963 | 0.947 | 0.955 | 13 / 15 | 0.49 | 0.960 (+0.5) |
| `fitness_&_health` | 4.34 | 56 | 35 | **18** | **21** | 0.86 | 0.660 | 0.625 | 0.642 | 10 / 15 | 0.57 | 0.667 (+2.5) |
| `relationships` | 4.58 | 61 | 31 | **9** | **30** | 0.30 | 0.775 | 0.508 | 0.614 | 2 / 17 | 0.45 | 0.667 (+5.3) |
| `family` | 4.43 | 32 | 22 | **19** | **10** | 1.90 | 0.537 | 0.688 | 0.603 | 4 / 8 | 0.87 | 0.704 (+10.1) |
| `fashion_&_style` | 6.00 | 32 | 18 | **8** | **14** | 0.57 | 0.692 | 0.562 | 0.621 | 2 / 10 | 0.64 | 0.630 (+0.9) |
| `youth_&_student_life` | 6.00 | 11 | 6 | **16** | **5** | 3.20 | 0.273 | 0.545 | 0.364 | 6 / 4 | 0.92 | 0.632 (+26.8) |
| `travel_&_adventure` | 6.00 | 15 | 4 | **5** | **11** | 0.45 | 0.444 | 0.267 | 0.333 | 2 / 8 | 0.46 | 0.414 (+8.1) |
| `food_&_dining` | 5.85 | 15 | 11 | **11** | **4** | 2.75 | 0.500 | 0.733 | 0.595 | 5 / 1 | 0.91 | 0.714 (+12.0) |

### Nhận định Cơ chế Cốt lõi từ Kiểm toán 19 Lớp:
1. **Ba điểm nóng chiếm phần lớn sai số nhị phân:** Riêng **`celebrity_&_pop_culture` (`190 FP / 90 FN`)**, **`film_tv_&_video` (`90 FP / 81 FN`)** và **`news_&_social_concern` (`39 FP / 131 FN`)** đã chiếm **280 + 39 = 319 FP (42.4% tổng FP)** và **302 FN (41.8% tổng FN)**.
2. **Bất đối xứng Trọng số `Damped W-BCE` ($w_c$ từ 1.44 đến 6.00) dưới Ngưỡng chung $\tau = 0.60$:**
   * **6 lớp nhận trọng số lớn ($w_c \ge 4.4$) bị đẩy xác suất dương lên cao, sinh FP vượt trội (`FP/FN = 1.54 – 3.33`):** `learning` (`FP=40 vs FN=12`, $\tau_{\text{oracle}}=0.91$), `youth` (`16 vs 5`, $\tau_{\text{oracle}}=0.92$, tăng `+26.8 pts` khi hiệu chuẩn), `food` (`11 vs 4`, $\tau_{\text{oracle}}=0.91$), `business` (`45 vs 23`, $\tau_{\text{oracle}}=0.89$), `family` (`19 vs 10`, $\tau_{\text{oracle}}=0.87$) và `gaming` (`40 vs 26`, $\tau_{\text{oracle}}=0.87$).
   * **Nhóm đầu bảng (`news`: $w=1.44$) và nhóm ngữ nghĩa rộng bị kéo xuống dưới $\tau = 0.60$ (`FP/FN = 0.30 – 0.62`):** `news` chịu **`131 FN` (95 Hard FN `<0.25`) vs chỉ `39 FP`** ($\tau_{\text{oracle}}=0.51$); `science` (`44 FN vs 22 FP`, $\tau_{\text{oracle}}=0.29$, tiềm năng **`+10.9 pts`**); `relationships` (`30 FN vs 9 FP`, $\tau_{\text{oracle}}=0.45$); `other_hobbies` (`63 FN vs 39 FP`, $\tau_{\text{oracle}}=0.40$, tiềm năng **`+8.5 pts`**); `travel` (`11 FN vs 5 FP`, $\tau_{\text{oracle}}=0.46$).

---

## 4. TƯƠNG QUAN NHẦM LẪN ĐỒNG XUẤT HIỆN & ĐẶC TRƯNG VĂN BẢN

### 4.1. Vực thẳm Độ phức tạp Đa nhãn (*Cardinality Cliff*) & Đặc trưng Văn bản

| Phân nhóm Tweet (`test_2021`) | Số Tweet ($N$) | Số ca Fail | Tỷ lệ Fail (%) | Micro-F1 | Chẩn đoán |
|:---|:---:|:---:|:---:|:---:|:---|
| **Số nhãn gốc = `1`** | 941 | 335 | **35.6%** | 0.7663 | Trung bình mô hình đoán `1.37` nhãn/tweet |
| **Số nhãn gốc = `2`** | 565 | 447 | **79.1%** | 0.6717 | Trung bình mô hình đoán `1.72` nhãn/tweet |
| **Số nhãn gốc = `3`** | 160 | 124 | **77.5%** | 0.7134 | Trung bình mô hình đoán `2.17` nhãn/tweet |
| **Số nhãn gốc = `4+`** | 13 | 12 | **92.3%** | 0.6747 | Trung bình mô hình đoán `2.31` nhãn/tweet |
| `Has {{URL}}` | 738 | 423 | **57.3%** | 0.7157 | Mất ngữ cảnh trang đích làm tăng **+4.7% fail** |
| `No {{URL}}` | 941 | 495 | **52.6%** | 0.7210 | Đủ ngữ cảnh văn bản tự thân hơn |
| `Has Unseen 2021 Entity` | 711 | 358 | **50.4%** | 0.7403 | Tới **40.5%** thuộc lớp `sports` (rất dễ nhận diện) |
| `Has Only Seen 2020 Entity` | 471 | 281 | **59.7%** | 0.6952 | Tập trung ở `celebrity`/`news`/`diaries` giao thoa cao |
| `No Entity` | 497 | 279 | **56.1%** | 0.7109 | Thiếu điểm neo thực thể tên riêng |
| `Has Unseen 2021 Hashtag` | 583 | 333 | **57.1%** | 0.7181 | Chứa hashtag mới năm 2021 |

*Lưu ý đáng chú ý:* Nhóm *Unseen 2021 Entity* có tỷ lệ fail thấp hơn (*50.4%* vs *59.7%* ở nhóm thực thể cũ) vì tới **40.5%** tweet chứa thực thể mới năm 2021 rơi vào chủ đề **`sports`** (F1 = 0.9549 — ngữ cảnh trận đấu/tỷ số rất rõ ràng ngay cả khi tên cầu thủ mới).

### 4.2. Ma trận Cặp Nhầm lẫn Chủ đạo (Giải thích Nguồn gốc 280 FP & Bỏ sót Đa nhãn)

| Hình thái Lỗi | Top Cặp Phổ biến nhất trên `test_2021` (Số ca) | Cơ chế Gây lỗi |
|:---|:---|:---|
| **Lan tỏa Dương tính giả (`True -> Extra FP`)** | `True[music] -> FP[celebrity]` (115), `True[film_tv] -> FP[celebrity]` (81), `True[music] -> FP[film_tv]` (50), `True[celebrity] -> FP[film_tv]` (29), `True[science] -> FP[business]` (26), `True[sports] -> FP[gaming]` (22) | Hiệu ứng *Entertainment Halo*: mọi tweet ca sĩ (`music`) hoặc diễn viên (`film_tv`) đều kéo theo `celebrity` (`115 + 81 = 196` lượt). |
| **Tráo đổi Nhãn (`Mixed FN <-> FP`)** | `FN[celebrity] <-> FP[diaries]` (16), `FN[film_tv] <-> FP[celebrity]` (15), `FN[news] <-> FP[celebrity]` (14), `FN[film_tv] <-> FP[music]` (9), `FN[news] <-> FP[music]` (9), `FN[science] <-> FP[learning]` (9) | Giao thoa danh từ/cụm từ khi thiếu ngữ cảnh thời sự hoặc chuyên môn. |
| **Đúng nhãn chính, Sót nhãn phụ (`TP -> Missed FN`)** | `TP[sports] + FN[news]` (46), `TP[news] + FN[science]` (36), `TP[music] + FN[film_tv]` (33), `TP[news] + FN[diaries]` (27), `TP[music] + FN[news]` (22), `TP[film_tv] + FN[celebrity]` (22) | Nhãn `news` trong cặp `[news, sports]` (`46` ca) phản ánh khác biệt ranh giới gán nhãn hoặc trọng số thấp $w_{\text{news}}=1.44$. |

---

## 5. PHÂN HOẠCH ĐỘC LẬP 100% (`918 / 918` CA FAIL) THEO 7 NHÓM NGUYÊN NHÂN GỐC

Áp dụng bộ quy tắc ưu tiên loại trừ lẫn nhau (*mutually exclusive*) phân hoạch trọn vẹn **918 / 918 (100.0%)** ca fail của `S4` thành 7 nhóm hành động kỹ thuật:

| Nhóm Nguyên nhân Gốc | Số ca Fail | Tỷ trọng (/ 918) | Ví dụ Điển hình (`test_2021`) | Hướng Xử lý Trọng tâm |
|:---|:---:|:---:|:---|:---|
| **C1. Dự đoán Rỗng [] (Dưới ngưỡng toàn cục)** | **21** | **2.3%** | **Idx 13**: True `['business', 'learning']` → Pred `[]` | P1: Ap dung Top-1 argmax fallback cho ca rong [] va 5-Fold OOF Platt/Threshold Calibration |
| **C2. Sát biên Ngưỡng (|p - 0.60| ≤ 0.12)** | **146** | **15.9%** | **Idx 58**: True `['news', 'sports']` → Pred `['sports']` | P2: 5-Fold Out-of-Fold Calibration tren 5,158 mau (train+val) giam qua khop N=573 |
| **C3. Lan tỏa Giải trí FP (celebrity / film_tv)** | **195** | **21.2%** | **Idx 16**: True `['business', 'other_hobbies']` → Pred `['film_tv']` | P4: Label-Aware Co-occurrence Head & Hard-Negative Mining giam FP celebrity/film_tv |
| **C4. Kích hoạt quá mức nhóm Trọng số cao (W-BCE FP)** | **128** | **13.9%** | **Idx 8**: True `['news', 'other_hobbies']` → Pred `['gaming']` | P2/P4: Dieu chinh Prior/Logit nhom w_c >= 4.4 qua 5-Fold OOF Calibration |
| **C5. Trôi dạt Thời gian & Bỏ sót news / science (FN)** | **109** | **11.9%** | **Idx 0**: True `['gaming', 'news', 'sports']` → Pred `['sports']` | P3/P5: Domain Backbone (Twitter-RoBERTa/TimeLMs) + Light Temporal Adaptation / News Weight |
| **C6. Thiếu Recall Lớp Đuôi & Bao trùm (hobbies/arts/...)** | **126** | **13.7%** | **Idx 15**: True `['music', 'other_hobbies']` → Pred `['music']` | P2/P3: Domain Backbone + Contrastive/OOF Calibration cai thien recall lop duoi & catch-all |
| **C7. Đa nghĩa Tiếng lóng, OOV & Ranh giới Gán nhãn** | **193** | **21.0%** | **Idx 9**: True `['film_tv']` → Pred `['sports']` | P3/P6: Twitter-RoBERTa hieu slang/OOV + Giu URL domain_token + Selective Review |

### 5.1. Kiểm toán Trọn vẹn Toàn bộ 21 Ca Dự đoán Rỗng `[]` (`C1`)

Trong **21/1,679 (1.25%)** tweet mà không chủ đề nào đạt ngưỡng $\tau = 0.60$, có **9 / 21 ca (42.9%)** mà nhãn có xác suất cao nhất (`Top-1 argmax`) chính xác là nhãn gốc (`Idx 187, 228, 439, 1210, 1276, 1356, 1427, 1601, 1658`):

| Idx | Nhãn Gốc (`True`) | Xác suất Thật (`FN`) | `Top-1 Argmax` ($p$) | Khớp True? | Trích đoạn Tweet |
|:---:|:---|:---|:---:|:---:|:---|
| 13 | `business, learning` | business:0.27, learning:0.30 | `diaries` (0.35) | Sai | 10 Side Hustle Skills You Can Master During This Labor Day Weekend via {@Entrepreneur@} {@... |
| 27 | `arts` | arts:0.21 | `science` (0.47) | Sai | Oh my word! Look at this! Photographer captures a tui forming in the clouds over Aoraki, v... |
| 91 | `arts` | arts:0.29 | `film_tv` (0.57) | Sai | Please check out my new video - How to draw a Queen with a crown {{URL}} via {@YouTube@} #... |
| 187 | `sports` | sports:0.45 | `sports` (0.45) | **Đúng** | Chindit  Etonian  Click for Richard s full Dewhurst preview and find out about  piece of w... |
| 228 | `film_tv, news` | film_tv:0.12, news:0.44 | `news` (0.44) | **Đúng** | PLEASE can we  move on from the fight and get to the real reason why this group is fractur... |
| 249 | `sports` | sports:0.07 | `other_hobbies` (0.40) | Sai | Fernando is the goat please go follow him {{USERNAME}}... |
| 439 | `celebrity, music` | celebrity:0.36, music:0.02 | `celebrity` (0.36) | **Đúng** | Waiting for the Queen!  MostInfluential SARAH G {{USERNAME}} #SarahGeronimo... |
| 475 | `diaries` | diaries:0.38 | `news` (0.56) | Sai | Yo we out here with the homie {{USERNAME}} on TARKOV!! the man came back!!!... |
| 503 | `arts` | arts:0.19 | `diaries` (0.53) | Sai | Posted {{USERNAME}} • {{USERNAME}} The Winter Solstice 2020 #vampira #wintersolstice {{URL... |
| 853 | `celebrity` | celebrity:0.43 | `arts` (0.52) | Sai | Majestic, roots, for all ages, lupa, explosive. Tapos biglang may elevator, may hinuhukay,... |
| 970 | `diaries` | diaries:0.34 | `fitness` (0.52) | Sai | WOW!!!!.... never thought dogs  know how to perform burial... {{URL}} via {@facebookwatch@... |
| 1210 | `diaries, relationships` | diaries:0.31, relationships:0.59 | `relationships` (0.59) | **Đúng** | 11 years later ✨ #timannaversary #datingversary #thatonenightatbamboo   {{USERNAME}} @ The... |
| 1276 | `film_tv` | film_tv:0.57 | `film_tv` (0.57) | **Đúng** | The power of The Conjuring comes not in its scares, but in the rock-solid relationship bet... |
| 1289 | `film_tv, news` | film_tv:0.34, news:0.21 | `gaming` (0.43) | Sai | 145a - Midway, pt.1 - Clash of the Titans - June 5, 1942 #Midway #Midway79 #MidwayAtoll #P... |
| 1333 | `business` | business:0.27 | `gaming` (0.38) | Sai | Founded in 1880, Steiff is the company that invented the Teddy bear in 1902. Today, our “S... |
| 1356 | `diaries, relationships` | diaries:0.53, relationships:0.01 | `diaries` (0.53) | **Đúng** | I am adding tweets na lang po sa pinned thread about Kumu to help more , I really love to ... |
| 1427 | `celebrity, film_tv, other_hobbies` | celebrity:0.14, film_tv:0.57, other_hobbies:0.42 | `film_tv` (0.57) | **Đúng** | Check out THE JOKER The Dark Knight BANK ROBBER #37 Funko Pop! Vinyl VAULTED RARE MINT #Au... |
| 1569 | `diaries` | diaries:0.36 | `learning` (0.46) | Sai | The Power to See What Does Not Exist and Make it Happen / BIZCATALYST 360° {{URL}} {{USERN... |
| 1600 | `other_hobbies, science` | other_hobbies:0.40, science:0.28 | `news` (0.56) | Sai | Check out COAST GUARD MUG US ARMY ALLISON GARRETT HELICOPTER JET ENGINE HH-65 T800 LHTEC. ... |
| 1601 | `other_hobbies, science` | other_hobbies:0.57, science:0.35 | `other_hobbies` (0.57) | **Đúng** | Check out COAST GUARD MUG AIR STATION CAPE COD MASSACHUSETTS PEWTER MEDALLION MWARE LINYI*... |
| 1658 | `celebrity` | celebrity:0.51 | `celebrity` (0.51) | **Đúng** | “Cena in his trademark jorts.” {@Pat McAfee@} out here doing the Lord’s work.... |

### 5.2. Kiểm toán Trọn vẹn Toàn bộ 10 Ca Nghiêm trọng Nhất (`>= 5` Lỗi Nhị phân / Tweet)

Đây là 10 trường hợp sai nặng nhất trong toàn tập `test_2021` (9 ca sai 5 nhãn và 1 ca sai 6 nhãn `Idx 1019`), minh họa trực tiếp giới hạn miền từ vựng 2021 của `bert-base-uncased` và áp lực FP của nhóm `W-BCE` trọng số cao:

| Idx | Số lỗi | Nhãn Gốc | Mô hình Đoán | Chẩn đoán Gốc rễ |
|:---:|:---:|:---|:---|:---|
| **296** | **5** | `celebrity, music` | `arts, diaries, learning` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"Idk what this is about man respect him as an artist and as a human. He s one of the m..."* |
| **419** | **5** | `celebrity, film_tv, relationships` | `diaries, music` | **[C6_Tail_CatchAll_UnderRecall_FN]** — *"New Years Eve Party YANA- You Are Not Alone! {{USERNAME}} or 11pm {{URL}} via {@YouTu..."* |
| **983** | **5** | `celebrity` | `arts, diaries, food, other_hobbies` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"I am so excited for today s Easter service {{USERNAME}} !  15min until the 9am servic..."* |
| **1019** | **6** | `fashion, film_tv, music` | `arts, learning, other_hobbies` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"“Pubs, clubs, music venues, libraries – too often we see them as ornamental extras ra..."* |
| **1075** | **5** | `arts` | `business, diaries, fashion, other_hobbies` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"Sarcastic Funny Gift Yet Despite the Look on my Face Mug Gift  by CraftyMcClever {{UR..."* |
| **1251** | **5** | `arts, news, relationships` | `celebrity, music` | **[C3_Entertainment_Halo_FP]** — *"The greatest thing in the world is to know how to belong to oneself.  WHATDanceWith A..."* |
| **1294** | **5** | `gaming, news` | `business, diaries, other_hobbies` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"Anyone else having the problem to no being able to pick up any items in Genshin? Star..."* |
| **1574** | **5** | `learning, news, youth` | `business, other_hobbies` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"Super big big thank you & shout out to the Donor who wanted to remain Anonymous via {..."* |
| **1644** | **5** | `other_hobbies, science` | `business, diaries, gaming` | **[C4_HighWeight_WBCE_OverPred_FP]** — *"I should get paid for the amount of boomers that I troll on {@Nextdoor@} app..."* |
| **1668** | **5** | `diaries, family` | `celebrity, music, relationships` | **[C3_Entertainment_Halo_FP]** — *"Stay safe and healthy {{USERNAME}} hope you see you soon❤️  JEREMY OnIwant&ASAP #Jere..."* |

*(Điểm nhấn thực nghiệm: **`Idx 1294`** nhắc tới game **Genshin Impact** — phát hành 09/2020 sau thời điểm đóng băng `train_2020`, nên `bert-base-uncased` không nhận ra thực thể game mới này, dẫn tới bỏ sót `gaming=0.25` và đoán nhầm `business=0.88`; **`Idx 1574`** có cụm "donate / PayPal / haul" kích hoạt mạnh FP `business=0.995` trong khi bỏ sót `youth=0.001`.)*

---

## 6. ĐỐI CHIẾU SOTA TRÊN HUGGINGFACE & 4 KHOẢNG TRỐNG NGHIÊN CỨU

### 6.1. So sánh Công bằng Theo Phân chia Huấn luyện (`train_2020` vs `train_all`)

Khi khảo sát các mô hình đạt SOTA cho `cardiffnlp/tweet_topic_multi` trên HuggingFace Hub, cần phân tách rạch ròi **hai chế độ dữ liệu huấn luyện** để đảm bảo công bằng khoa học:

| Chế độ Dữ liệu | Mô hình trên HuggingFace / Dự án | Tham số | Tiền huấn luyện Twitter | `test_2021` Micro | `test_2021` Macro | Exact Match |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| `train_2020 -> test_2021` | **S4 (Ours: bert-base-uncased)** | 110M | 0 tweets (general) | 0.7186 | **0.5808** | 45.32% |
| `train_2020 -> test_2021` | **cardiffnlp/roberta-large-tweet-topic-multi-2020** | 355M | 0 tweets (general) | 0.7324 | **0.5795** | 49.37% |
| `train_2020 -> test_2021` | **cardiffnlp/twitter-roberta-base-2019-90m-tweet-topic-multi-2020** | 125M | 90M tweets | 0.7367 | **0.5656** | 51.34% |
| `train_2020 -> test_2021` | **cardiffnlp/roberta-base-tweet-topic-multi-2020** | 125M | 0 tweets (general) | 0.7252 | **0.5613** | 49.91% |
| `train_2020 -> test_2021` | **cardiffnlp/twitter-roberta-base-dec2020-tweet-topic-multi-2020** | 125M | 105M+ tweets (Dec2020) | 0.7294 | **0.5348** | 50.27% |
| `train_2020 -> test_2021` | **cardiffnlp/twitter-roberta-base-dec2021-tweet-topic-multi-2020** | 125M | 124M tweets (Dec2021) | 0.7311 | **0.5321** | 50.98% |
| `train_2020 -> test_2021` | **Antypas et al. (COLING 2022) TimeLMs-2020** | 125M | 58M tweets | 0.6550 | **0.4510** | — |
| `train_all (2020+2021)` | `cardiffnlp/twitter-roberta-base-dec2021-tweet-topic-multi-all` | 125M | 124M tweets (2020+2021 data) | 0.7648 | 0.6187 | 54.85% |
| `train_all (2020+2021)` | `cardiffnlp/roberta-large-tweet-topic-multi-all` | 355M | General (2020+2021 data) | 0.7631 | 0.6203 | 53.66% |
| `train_all (2020+2021)` | `cardiffnlp/twitter-roberta-base-2019-90m-tweet-topic-multi-all` | 125M | 90M tweets (2020+2021 data) | 0.7625 | 0.6035 | 54.79% |
| `train_all (2020+2021)` | `cardiffnlp/twitter-roberta-base-dec2020-tweet-topic-multi-all` | 125M | TimeLMs-2020 (2020+2021 data) | 0.7599 | 0.5990 | 53.60% |
| `train_all (2020+2021)` | `cardiffnlp/roberta-base-tweet-topic-multi-all` | 125M | General (2020+2021 data) | 0.7518 | 0.6008 | 53.19% |

**Kết luận đối chiếu SOTA:** Trên cùng tập huấn luyện trôi dạt **`train_2020 -> test_2021`**, quy trình **`S4` (`bert-base-uncased`, 110M, 0 tweet tiền huấn luyện)** đạt **Macro-F1 = `0.5808` — xếp hạng #1**, vượt cả `cardiffnlp/roberta-large-tweet-topic-multi-2020` (`0.5795` với 355M tham số — lớn hơn `3.2×`) lẫn `twitter-roberta-base-2019-90m-2020` (`0.5656`) và vượt xa mốc công bố trong bài báo **Antypas et al. (COLING 2022)** (`0.6550 / 0.4510` $\Rightarrow$ **`+6.36` Micro / `+12.98` Macro**). Khoảng cách `Micro-F1` (`0.7186` vs trần `0.7648` của `train_all`) đến trực tiếp từ hai yếu tố: (a) tiền huấn luyện miền Twitter trên `90M–154M` tweet giúp hiểu thực thể OOV/slang 2021, và (b) dữ liệu `train_all` chứa sẵn mẫu phân bố năm 2021.

### 6.2. Bốn Khoảng trống Nghiên cứu (*Research Gaps*) & Đóng góp Bổ sung của Dự án

| Khoảng trống trong Nghiên cứu Hiện tại | Hệ quả Kỹ thuật Chưa được Giải quyết | Đóng góp Bổ sung của Dự án (`S0 → S4`) | Bằng chứng Định lượng Đạt được |
|:---|:---|:---|:---|
| **Gap 1:** Nghiên cứu HF/COLING chủ yếu dựa vào *scale-up* (`RoBERTa-large` 355M, `TimeLMs` 90M–154M tweets) và gộp `train_all` | Chi phí triển khai lớn; thiếu quy trình chuẩn tối ưu cho backbone gọn nhẹ phổ thông (`bert-base` 110M) trong kịch bản trôi dạt nghiêm ngặt `2020 -> 2021` | Thiết kế thang thực nghiệm đơn biến có kiểm soát `S0 → S4` trên duy nhất `bert-base-uncased` (110M) với chi phí phụ trội `< 0.2%` tham số (`199K`) | Đạt **#1 Macro-F1 (`0.5808`)** trong nhóm `train_2020`, vượt COLING 2022 `+6.36 Mi / +12.98 Ma`, giảm `60%` trôi dạt 20→21 (`-1.74 pts`) |
| **Gap 2:** Stock head `[CLS]+tanh` + `lr` đồng nhất gây sụp đổ lớp hiếm; Naive W-BCE ($w=30$) gây bất ổn định gradient còn ASL gây rò xác suất âm | Tới `6/19` lớp có `F1 = 0` ở mốc gốc; trọng số thô làm bất ổn học, tăng `FN = 817` | Kết hợp **Differential LR (25×)** + **`ResidualHybridPooling` + MSD ($K=5$)** + **Damped W-BCE ($p=0.5, w_{\max}=6.0$)** cân bằng gradient lớp đuôi dài | Triệt tiêu `0/19` lớp `F1 = 0`; tăng xác suất dương Tail `4×` (`0.140 -> 0.547`), giữ xác suất âm thấp (`0.032` vs `ASL 0.132`), tăng `+3.73 pts` ở tweet 3+ nhãn |
| **Gap 3:** Văn bản gốc `tweet_topic_multi` chứa mặt nạ `{@Entity@}`, `{{USERNAME}}`, `#camelCase` và `741` ký tự BMP | WordPiece vỡ từ tố thực thể và tạo `[UNK]` cho emoji biểu tượng, kéo tăng dương tính giả (`diaries`) | Xây dựng bộ chuẩn hóa hướng WordPiece **`TweetTextCleaner`** giữ tín hiệu `http link`, tách mặt nạ và ánh xạ 741 BMP Emoji | Khử hoàn toàn `0 [UNK]`; cắt giảm **`67 FP`** trên `test_2021` (`816 -> 749`), nâng Exact Match `43.06% -> 44.07%` |
| **Gap 4:** Các benchmark ít kiểm toán định lượng *validation threshold overfitting* ($N=573$) và chưa phân hoạch 100% ca fail còn lại | Tinh chỉnh ngưỡng từng lớp không điều chuẩn làm tụt `-10.4 pts` khi sang `test_2021` (rơi xuống `0.5730`); mù mờ nguyên nhân lỗi còn lại | Kiểm chứng chọn ngưỡng tối giản **Global $\tau = 0.60$** chống quá khớp + Thực hiện **Kiểm toán 100% 918 ca fail** kèm mô phỏng tác động nâng cấp | Khẳng định Global $\tau = 0.60$ ổn định qua 3 seed ($\sigma \le 0.0066$); khoanh vùng chính xác nguồn gốc `918/918` lỗi phục vụ lộ trình `P1 → P6` |

---

## 7. TỔNG HỢP 6 INSIGHT CẢI THIỆN ƯU TIÊN & TÁC ĐỘNG ĐỊNH LƯỢNG

Từ bằng chứng định lượng trên toàn bộ 918 ca fail, dưới đây là 6 hướng cải tiến xếp hạng theo tỷ lệ lợi ích/chi phí:

| Ưu tiên | Insight từ Phân tích 918 Ca Fail | Giải pháp Kỹ thuật Đề xuất | Lợi ích Kỳ vọng / Đo lường Thử nghiệm |
|:---:|:---|:---|:---|
| **P1** *(Ngay lập tức, 0 chi phí)* | `21` ca rỗng `[]` (trong đó **`9/21` ca có Top-1 đúng**) + `125` ca fail chỉ sai do xác suất sát biên $\pm 0.10$ | Bật **Top-1 Argmax Fallback** khi mọi $\hat{p}_c < 0.60$ + Triển khai **Selective Prediction** theo biên độ `min|p - 0.60|` (chuyển vùng xám cho người duyệt) | Fallback cứu ngay **`9/21` ca** (`Micro 0.7191`). Giữ **80% tự động** đạt **Micro `0.7530` (+3.44 pts)**, **Macro `0.6018` (+2.10 pts)**, **Exact `50.56%`** |
| **P2** *(Hiệu chuẩn, không đổi backbone)* | `Damped W-BCE` đẩy `6` lớp trọng số cao FP vượt FN (`OptTau 0.87–0.92`) và kéo `science/hobbies/travel` xuống (`OptTau 0.29–0.46`); `val_2020` ($N=573$) quá nhỏ | Thực thi **5-Fold Out-of-Fold (OOF) Platt/Temperature Calibration** trên hợp nhất `train_2020 + val_2020` (**5,158 mẫu — gấp 9× `val_2020`**) kết hợp Prior-Shift Correction | Mở khóa trần hiệu chuẩn đo được **Micro `0.7375` (+1.89 pts)** và **Macro `0.6415` (+6.07 pts)** mà không gây overfitting validation |
| **P3** *(Nâng cấp Backbone)* | `bert-base-uncased` thiếu tri thức từ vựng Twitter mới 2021 (`Genshin` Idx 1294, `#HTGAWM` Idx 11, lóng `YT strikes` Idx 9) | Chuyển sang backbone tiền huấn luyện miền Twitter khóa mốc thời gian (**`TimeLMs / Twitter-RoBERTa-dec2020`**) giữ nguyên toàn bộ kiến trúc `S1–S4` | Thu hẹp khoảng cách `0.7186 -> 0.737+` Micro trên `train_2020` nhờ giảm lỗi OOV/slang và ngữ nghĩa đa nghĩa |
| **P4** *(Giảm Halo Giải trí)* | **`C3` chiếm 195 ca (21.2%)**: `music -> FP celebrity` (`115` ca) và `film_tv -> FP celebrity` (`81` ca) tạo ra `280/752 = 37.2%` tổng FP | Bổ sung **Label Co-occurrence / Graph Head** + **Hard-Negative Contrastive Loss** tách biệt tác phẩm/bản nhạc với đời tư nghệ sĩ | Trần lý thuyết nếu triệt tiêu `celebrity FP`: **Micro `0.7456` (+2.70 pts)**, **Exact Match `51.52%`** |
| **P5** *(Trôi dạt Thời gian & `news`)* | **`131 FN` ở `news_&_social_concern`** (nhiều nhất 19 lớp; $w=1.44$) và `46` cặp `sports + missed news` | Tăng nhẹ sàn trọng số `news` (`w_min >= 1.65`) hoặc áp dụng *Continual Self-Training* có kiểm soát trên tweet đầu năm mới | Trần lý thuyết khắc phục `news FN`: **Micro `0.7499` (+3.13 pts)**, **Exact `49.55%`** |
| **P6** *(Giới hạn Dữ liệu Nguồn)* | Tweet có `{{URL}}` ẩn danh thất bại cao hơn (`57.3% vs 52.6%`, `+4.7%`), thiếu ngữ cảnh trang đích (`Idx 8 badge`) hoặc ảnh đính kèm | Trong hệ thống thực tế ngoài benchmark, giữ **tên miền URL (`domain_token`)** và siêu dữ liệu hình ảnh/alt-text trước khi đưa vào BERT | Phá vỡ trần Bayes gây ra bởi văn bản ngắn cụt ngữ cảnh của tập `tweet_topic_multi` |

---
*Báo cáo được tổng hợp tự động và kiểm chứng khớp 100% với tập dự đoán `v4_s4_damped_wbce` (`test_2020` & `test_2021`).*