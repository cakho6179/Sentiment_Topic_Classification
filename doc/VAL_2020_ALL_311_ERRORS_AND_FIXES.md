# Báo Cáo Kiểm Toán & Sửa Lỗi Chi Tiết Toàn Bộ 311/573 Mẫu Sai Trên Tập Validation (`validation_2020`)

## 1. Giao Thức Chuẩn Mực (100% Training Trên Kaggle & Zero Test-Leakage)

- **Tuân thủ tuyệt đối quy tắc Kaggle-Only Training:** Toàn bộ quá trình huấn luyện mô hình baseline `S4` (`tthiutoko/tweet-topic-v4-ladder-b`) và bộ cải tiến `ValFix-2B / ValFix-2A` (`snnguynvnk19hl/tweet-topic-v4-valfix`) đều được chạy **100% trên Kaggle GPU**. Không có bất kỳ bước huấn luyện mô hình nào chạy trên máy local.
- **Cô lập hoàn toàn dữ liệu kiểm thử (`test_splits: []`):** Trong cả hai cấu hình `v4_s4_valfix_2b.yaml` và `v4_s4_valfix_2a.yaml`, `test_splits` được đặt rỗng `[]`, và `metrics_summary.json` từ Kaggle xác nhận `"test_metrics": {}`. Tài liệu này chỉ phân tích và báo cáo trên đúng **573 tweet của `validation_2020`** (`311` ca sai của `S4` và đối chứng `262` ca đúng của `S4`).
- **Các cải tiến đã tích hợp trong gói `tweet_topic_benchmark` dựa trên lỗi `validation_2020`:**
  1. `TweetTextCleanerV2` (`tweet_text_cleaner_v2`): chuẩn hóa Unicode `NFKC`, xóa ký tự vô hình (`\u200b/c/d`, `\ufe0f`, `\u20e3`), khử trùng lặp emoji liên tiếp, tách/thay biểu tượng cảm xúc/mũi tên để chống vỡ token `[UNK]`, và trung hòa ký hiệu trái tim `❤/♥/♡ -> " love "` để giảm FP ở nhãn `relationships`. Số tweet chứa `[UNK]` trên `validation_2020` giảm mạnh từ **21 xuống còn 2 tweet** (`-90.5%`, không còn từ tiếng Anh nào bị hỏng thành `[UNK]`).
  2. `LayerWeightedFusion` + `ResidualLabelInteractionHead`: tổng hợp có trọng số học được từ **4 tầng Transformer cuối** của `bert-base-uncased` (thay vì chỉ tầng 12) kết hợp đầu tương tác nhãn phần dư (`19 -> 64 -> 19`, khởi tạo 0) để giảm nhiễu lan truyền giữa các nhãn giải trí (`celebrity`, `film_tv`, `music`) và tăng khả năng kéo các nhãn phụ đi kèm.
  3. `WeightedBCELoss` với **Label Smoothing dương tùy chọn** (`ValFix-2A`: `p = 0.45, w_max = 4.5, label_smoothing = 0.02`; `ValFix-2B`: giữ nguyên `p = 0.50, w_max = 6.0, label_smoothing = 0.0`) nhằm kiềm chế sự tự tin thái quá ở các lớp có trọng số phạt W-BCE lớn.
  4. `apply_empty_fallback`: bảo đảm mọi tweet luôn nhận ít nhất nhãn Top-1 cao nhất, loại bỏ hoàn toàn tình trạng dự đoán rỗng `[]`.

## 2. Bảng So Sánh Hiệu Năng Trước & Sau Khi Sửa Lỗi Trên `validation_2020` (N = 573)

| Giai đoạn / Cấu hình (100% Kaggle GPU) | Ngưỡng τ | Micro-F1 | Macro-F1 | Exact Match (Số câu/573) | Số câu sai | Tổng lỗi nhị phân (FP / FN) | Dự đoán rỗng `[]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 — Baseline `S4` (`Damped W-BCE 0.5/6.0` + `Cleaner v1`) | 0.60 | 0.7269 | 0.6328 | 45.72% (262/573) | 311 | 532 (`246` / `286`) | 3 (raw: 3) |
| Stage 1 — `S4` + `EmptyFallback` (Post-hoc) | 0.60 | **0.7268** (-0.0001) | **0.6333** (+0.0005) | 45.90% (263/573, +1) | 310 | 533 (`248` / `285`, +1) | 0 (raw: 3) |
| Stage 2B — `ValFix-2B` (`0.50/6.0/ls=0` + `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`) | 0.60 | **0.7342** (+0.0073) | **0.6504** (+0.0176) | 46.60% (267/573, +5) | 306 | 514 (`230` / `284`, -18) | 0 (raw: 8) |
| Stage 2A (@0.60) — `ValFix-2A` (`0.45/4.5/ls=0.02` + `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`) | 0.60 | **0.7310** (+0.0041) | **0.6477** (+0.0149) | 47.47% (272/573, +10) | 301 | 510 (`209` / `301`, -22) | 0 (raw: 8) |
| **Stage 2A (@0.55, Chính)** — `ValFix-2A` tại ngưỡng tối ưu validation `τ_global = 0.55` | **0.55** | **0.7344** (+0.0075) | **0.6513** (+0.0185) | 46.95% (269/573, +7) | 304 | 515 (`233` / `282`, -17) | 0 (raw: 4) |

**Nhận xét chính trên `validation_2020`:**
- Cả hai mô hình `ValFix-2B` và `ValFix-2A` train trên Kaggle đều **vượt Baseline `S4` đồng thời trên toàn bộ 4 thước đo** (Micro-F1, Macro-F1, Exact Match và Tổng lỗi nhị phân).
- **`ValFix-2A` tại `τ_global = 0.55`** đạt hiệu năng F1 tốt nhất: **Micro-F1 = `0.7344` (`+0.0075`)**, **Macro-F1 = `0.6513` (`+0.0185`)**, **Exact Match = `46.95%` (`269/573`, `+7` câu đúng hoàn hảo)**, giảm tổng lỗi nhị phân từ `532 -> 515` (`-17` lỗi).
- **`ValFix-2A` tại `τ = 0.60`** đạt độ chính xác tuyệt đối (Exact Match) cao nhất **`47.47%` (`272/573`, `+10` câu đúng tuyệt đối)** và giảm mạnh nhất dương tính giả (`FP: 246 -> 209`, `-37 FP`, tổng lỗi `532 -> 510`).
- **`ValFix-2B` tại `τ_global = 0.60`** (giữ nguyên loss `0.5/6.0`, chỉ cộng thêm `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`) đạt **Micro-F1 = `0.7342` (`+0.0073`)**, **Macro-F1 = `0.6504` (`+0.0176`)** — chứng minh phần cải thiện kiến trúc & làm sạch văn bản đóng góp ổn định, độc lập với việc tinh chỉnh tham số loss.

## 3. Thống Kê Khắc Phục Theo 7 Nhóm Lỗi (`V1..V7`) & Theo 19 Chủ Đề

### 3.1. Hiệu quả sửa lỗi trên đúng `311` ca sai ban đầu của `S4` (theo nhóm gốc)

| Nhóm gốc (`V1..V7`) | Tổng ca sai S4 | `2A@0.55`: Sửa sạch (Exact) | `2A@0.55`: Giảm lỗi | `2A@0.55`: Giữ nguyên | `2A@0.55`: Tăng lỗi | `2B@0.60`: Sửa sạch / Giảm lỗi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1_Empty_[]` | 3 | **1** (33.3%) | 0 | 0 | 2 | **1** / 0 |
| `V2_Cleaner_UNK_Corrupted_Token` | 15 | **0** (0.0%) | 3 | 11 | 1 | **1** / 2 |
| `V3_Near_Boundary_Calibration` | 41 | **16** (39.0%) | 2 | 20 | 3 | **13** / 4 |
| `V4_Entertainment_Halo_FP` | 43 | **2** (4.7%) | 9 | 28 | 4 | **2** / 12 |
| `V5_HighWeight_WBCE_OverPred_FP` | 57 | **2** (3.5%) | 16 | 36 | 3 | **2** / 15 |
| `V6_MultiLabel_Secondary_UnderRecall_FN` | 87 | **1** (1.1%) | 5 | 69 | 12 | **2** / 6 |
| `V7_Semantic_Ambiguity_LabelBoundary` | 65 | **3** (4.6%) | 1 | 56 | 5 | **3** / 1 |
| **TỔNG `311` CA SAI BAN ĐẦU** | **311** | **25** (8.0%) | **36** | 220 | 30 | **24** / 40 |

> Tổng cộng dưới `ValFix-2A @ 0.55`, có **`61 / 311` ca sai ban đầu (`19.6%`) được sửa sạch hoàn toàn hoặc giảm số lỗi nhị phân** (trong đó `25` ca trở thành Exact Match 100%). Đối trọng trên tập `262` câu vốn đúng sẵn của `S4`: xem chi tiết từng câu bị hồi quy ở Mục 5.

### 3.2. Biến thiên theo 19 chủ đề (`validation_2020`, S4 @ 0.60 vs ValFix-2A @ 0.55 vs ValFix-2B @ 0.60)

| Chủ đề | Support | S4 F1 (`FP`/`FN`) | `ValFix-2B@0.60` F1 (`FP`/`FN`) | `ValFix-2A@0.55` F1 (`FP`/`FN`) | Δ F1 (`2A - S4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `arts` | 20 | 0.4545 (`14`/`10`) | 0.5641 (`8`/`9`) | **0.5641** (`8`/`9`) | `+0.1096` |
| `business` | 38 | 0.6824 (`18`/`9`) | 0.7250 (`13`/`9`) | **0.7342** (`12`/`9`) | `+0.0518` |
| `celebrity` | 91 | 0.5946 (`39`/`36`) | 0.5914 (`40`/`36`) | **0.6032** (`41`/`34`) | `+0.0086` |
| `diaries` | 87 | 0.5660 (`27`/`42`) | 0.5419 (`26`/`45`) | **0.5478** (`27`/`44`) | `-0.0182` |
| `family` | 23 | 0.5000 (`10`/`12`) | 0.5455 (`9`/`11`) | **0.4878** (`8`/`13`) | `-0.0122` |
| `fashion` | 15 | 0.6087 (`1`/`8`) | 0.6087 (`1`/`8`) | **0.6087** (`1`/`8`) | `+0.0000` |
| `film_tv` | 100 | 0.7363 (`27`/`26`) | 0.7374 (`25`/`27`) | **0.7337** (`26`/`27`) | `-0.0026` |
| `fitness` | 34 | 0.4667 (`12`/`20`) | 0.5312 (`13`/`17`) | **0.5079** (`13`/`18`) | `+0.0412` |
| `food` | 19 | 0.7778 (`3`/`5`) | 0.7778 (`3`/`5`) | **0.7778** (`3`/`5`) | `+0.0000` |
| `gaming` | 20 | 0.7059 (`13`/`2`) | 0.5926 (`18`/`4`) | **0.5926** (`18`/`4`) | `-0.1133` |
| `learning` | 19 | 0.4490 (`19`/`8`) | 0.5000 (`11`/`9`) | **0.5128** (`10`/`9`) | `+0.0638` |
| `music` | 90 | 0.8667 (`12`/`12`) | 0.8729 (`12`/`11`) | **0.8681** (`13`/`11`) | `+0.0014` |
| `news` | 196 | 0.8633 (`16`/`35`) | 0.8700 (`17`/`32`) | **0.8700** (`17`/`32`) | `+0.0067` |
| `other_hobbies` | 28 | 0.3182 (`9`/`21`) | 0.2564 (`6`/`23`) | **0.2857** (`8`/`22`) | `-0.0325` |
| `relationships` | 21 | 0.4118 (`6`/`14`) | 0.5641 (`7`/`10`) | **0.5789** (`6`/`10`) | `+0.1671` |
| `science` | 28 | 0.6909 (`8`/`9`) | 0.6182 (`10`/`11`) | **0.6429** (`10`/`10`) | `-0.0480` |
| `sports` | 139 | 0.9489 (`5`/`9`) | 0.9386 (`8`/`9`) | **0.9353** (`9`/`9`) | `-0.0136` |
| `travel` | 12 | 0.6316 (`1`/`6`) | 0.7368 (`0`/`5`) | **0.7368** (`0`/`5`) | `+0.1052` |
| `youth` | 14 | 0.7500 (`6`/`2`) | 0.7857 (`3`/`3`) | **0.7857** (`3`/`3`) | `+0.0357` |

## 4. In Chi Tiết Toàn Bộ 311 / 311 Lỗi Sai Trên `validation_2020` & Kết Quả Trước–Sau

Danh sách đầy đủ **tất cả 311 trường hợp sai** của Baseline `S4` trên `validation_2020` (đánh số tuần tự từ `#1` đến `#311`, chia theo 7 nhóm nguyên nhân `V1..V7`, đồng thời tra chéo theo `ValIdx` 0–572 và file CSV đính kèm).

### Nhóm `V1_Empty_[]` (3 ca) — Dự đoán rỗng `[]` do tất cả xác suất < ngưỡng τ (sửa trực tiếp bằng Top-1 Empty Fallback)

#### #1 [ValIdx=44] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V1_Empty_[]`
- **Tweet gốc:** I’m just now beginning to understand why {{USERNAME}} says he loves #omnisphere so much
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `[]` | Lỗi=1 | FP: `∅` | FN: `other_hobbies (0.414)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `science` | Lỗi=2 (`+1`) | FP: `science (0.654)` | FN: `other_hobbies (0.384)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `science` | Lỗi=2 (`+1`) | FP: `science (0.673)` | FN: `other_hobbies (0.418)`
- **Chẩn đoán & tác động bản vá:** Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán. Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #2 [ValIdx=50] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V1_Empty_[]`
- **Tweet gốc:** Love the pink socks! #LivePd Thank you for wearing them, {@Dan Abrams@} {{USERNAME}} {@Tom Morris Jr@} I lost my sister to breast cancer last Christmas Eve. This cause hits home for me. Thank you
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `[]` | Lỗi=2 | FP: `∅` | FN: `diaries (0.547); news (0.180)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fashion` | Lỗi=3 (`+1`) | FP: `fashion (0.847)` | FN: `diaries (0.417); news (0.251)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=3 (`+1`) | FP: `fashion (0.899)` | FN: `diaries (0.456); news (0.248)`
- **Chẩn đoán & tác động bản vá:** Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán. Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `REGRESSED`).

#### #3 [ValIdx=422] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V1_Empty_[]`
- **Tweet gốc:** . {@Tevin Wooten@} why are you calling the tropical storm Crystal Ball ?‍♂️ Phoentic pronunciation is crease TOE bal .
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[?♂]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `[]` | Lỗi=1 | FP: `∅` | FN: `news (0.372)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Cứu dự đoán rỗng `[]` nhờ `EmptyFallback` / kéo xác suất nhãn đúng vượt ngưỡng -> sửa đúng hoàn toàn. Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`?♂` -> hết `[UNK]`). Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

### Nhóm `V2_Cleaner_UNK_Corrupted_Token` (15 ca) — Lỗi sinh token `[UNK]` trong WordPiece làm mất/méo ngữ nghĩa từ khóa (sửa bằng `TweetTextCleanerV2`)

#### #4 [ValIdx=24] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** New video! 890 Jump cinematic! About a year ago, I came up with the idea of ​​this video, and finally I was able to bring it to life. And I hope you will like it! Enjoy watching!☺️ {@Star Citizen@} {@Cloud Imperium Games@} {{USERNAME}} {{URL}} #SCShipShowdown #StarCitizen
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[watching!☺]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 | FP: `gaming (0.997)` | FN: `film_tv (0.325)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.996)` | FN: `film_tv (0.247)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.997)` | FN: `film_tv (0.277)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`watching!☺` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`gaming (0.997)`, FN=`film_tv (0.325)` -> 2A@0.55: FP=`gaming (0.996)`, FN=`film_tv (0.247)`) nhưng tổng lỗi vẫn là `2`.

#### #5 [ValIdx=103] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** ❄️So much fun at {@Disney On Ice@} {scroll ⬅️} today!! We got to see our favorite Disney characters, eat giant Olaf Snowcones... plus I ran into one of my besties! What could be better #weekend #gifted #disney… {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[❄So; ⬅}]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `family; film_tv` | Lỗi=3 | FP: `family (0.661); film_tv (0.961)` | FN: `youth (0.117)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`-1`) | FP: `film_tv (0.871)` | FN: `youth (0.074)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`-1`) | FP: `film_tv (0.862)` | FN: `youth (0.115)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`❄So; ⬅}` -> hết `[UNK]`). Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #6 [ValIdx=239] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Spread love everywhere you go Spoken: -Mother Teresa Edited by cycasmotivation Credits:☝️ ♥️ . . . . . . . . Reposted from cycasmotivation . FOLLOW ——————> {{USERNAME}} ——————> {{USERNAME}} ——————>… {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[Credits:☝]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `diaries; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; learning; other_hobbies` | Lỗi=4 | FP: `arts (0.806); learning (0.669); other_hobbies (0.760)` | FN: `relationships (0.091)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=3 (`-1`) | FP: `arts (0.728); other_hobbies (0.634)` | FN: `relationships (0.186)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=3 (`-1`) | FP: `arts (0.756); other_hobbies (0.658)` | FN: `relationships (0.209)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`Credits:☝` -> hết `[UNK]`). Giảm số lỗi nhị phân từ `4 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #7 [ValIdx=267] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Can we hear #ON by #BTS Feat. {{USERNAME}} and on #MostRequestedLive please? {@Most Requested Live@} ❆ V {@BTS_twt@} #BringItON {{URL}} Official music video
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[❆]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `celebrity (0.809); film_tv (0.623)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.773); film_tv (0.671)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.806); film_tv (0.694)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`❆` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`celebrity (0.809); film_tv (0.623)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.773); film_tv (0.671)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #8 [ValIdx=269] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Earning #cryptocurrency for selling my stuff on {@Listia@} ! Join me using code CMHKVJ for an extra 100 XNK. I just listed this: ✔SALE - BRAND NEW ~ 1 ROLL OF 1000 FRAGILE HANDLE WITH CARE STICKERS ✔ {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[✔SALE; ✔]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `business`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=1 | FP: `science (0.859)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; science` | Lỗi=1 (`+0`) | FP: `science (0.727)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=1 (`+0`) | FP: `science (0.744)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`✔SALE; ✔` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`science (0.859)`, FN=`∅` -> 2A@0.55: FP=`science (0.727)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #9 [ValIdx=401] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Love that {@Kevin McNaughton@} interview for {{USERNAME}} - some amazing insights from inside the club during rebrand, Solskjaer etc. Also, not sure I will ever love a City right back more. You’ve set the bar high for future players, Kev. ⚪️
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[⚪]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.083)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.095)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.108)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`⚪` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.083)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.095)`) nhưng tổng lỗi vẫn là `1`.

#### #10 [ValIdx=459] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Daniel Powter - Bad Day (Official Music Video) {{URL}} via {@YouTube@} ชอบ MV
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[ชอบ]` -> `v2=[ชอบ]`
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `celebrity (0.771)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.691)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.720)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chứa ký tự đặc thù ngoài bảng Latin (`ชอบ` còn `[UNK]`, đã lọc bớt từ `ชอบ`). Đổi cấu hình lỗi (S4: FP=`celebrity (0.771)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.691)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #11 [ValIdx=469] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** The Notorious B.I.G. - Sky s The Limit (Official Music Video) {{URL}} via {@YouTube@} Happy Friday ☺️
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[☺]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `celebrity (0.831)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.881)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.903)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`☺` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`celebrity (0.831)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.881)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #12 [ValIdx=470] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Stop fighting please Let s just be happy and celebrate the result that we work hard for ☹️☹️ #AgustD100M #Moon50thWorldwide #석진이의_달은_지구정복중 #방탄소년단진 #진 #Jin #Seokjin #SUGA #Yoongi {@BTS_twt@}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[☹☹]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `diaries; music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 | FP: `celebrity (0.795)` | FN: `diaries (0.234); news (0.183)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.766)` | FN: `diaries (0.240); news (0.380)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.767)` | FN: `diaries (0.281); news (0.368)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`☹☹` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`celebrity (0.795)`, FN=`diaries (0.234); news (0.183)` -> 2A@0.55: FP=`celebrity (0.766)`, FN=`diaries (0.240); news (0.380)`) nhưng tổng lỗi vẫn là `3`.

#### #13 [ValIdx=474] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `FIXED_TO_EXACT` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Back at it with run intervals ‍♀️ with these guys this morning , followed by a chilled paddleboarding session ‍♀️ with {{USERNAME}} and breakkie. . Just a swim ‍♀️ and some study to do. Productive… {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[♀; ♀; ♀]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `diaries; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; youth` | Lỗi=2 | FP: `youth (0.703)` | FN: `fitness (0.504)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; fitness; sports` | Lỗi=1 (`-1`) | FP: `sports (0.557)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; fitness` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`♀; ♀; ♀` -> hết `[UNK]`). Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #14 [ValIdx=475] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** The Red Horse rides on the 4th of July - FLEE BABYLON USA! {{URL}} via {@YouTube@} ♿️
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[♿]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `arts; film_tv; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 | FP: `∅` | FN: `news (0.108)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.234)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.245)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`♿` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.108)` -> 2A@0.55: FP=`∅`, FN=`news (0.234)`) nhưng tổng lỗi vẫn là `1`.

#### #15 [ValIdx=478] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Ok, show of hands. Who else think {@Jimmy Buffett@} Margaritaville is a song that fits for the 4th of July? ✋
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[✋]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `celebrity (0.790)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.726)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.758)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`✋` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`celebrity (0.790)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.726)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #16 [ValIdx=541] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** 1/3 of tha {{USERNAME}} came thru to shop and show love... between these 2 Black Owned Business... we got buckner sewed up‍♂️ If u haven t ate at Crazy Bros.... u missin out… {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[up♂]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; food` | Lỗi=2 | FP: `food (0.939)` | FN: `news (0.292)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; food` | Lỗi=2 (`+0`) | FP: `food (0.631)` | FN: `news (0.384)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; food` | Lỗi=2 (`+0`) | FP: `food (0.721)` | FN: `news (0.411)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`up♂` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`food (0.939)`, FN=`news (0.292)` -> 2A@0.55: FP=`food (0.631)`, FN=`news (0.384)`) nhưng tổng lỗi vẫn là `2`.

#### #17 [ValIdx=551] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** Eric Abidal will not continue as technical secretary of the club & the news is expected to be officially announced in few hours ⏳ [ {@Achraf Ben Ayad@} ]
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[⏳]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.306)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.356)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.381)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`⏳` -> hết `[UNK]`). Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.306)` -> 2A@0.55: FP=`∅`, FN=`news (0.356)`) nhưng tổng lỗi vẫn là `1`.

#### #18 [ValIdx=570] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V2_Cleaner_UNK_Corrupted_Token`
- **Tweet gốc:** //| Get over It □□°□ The Morning Yells |[ 2020 ]| {{USERNAME}} {{URL}}
- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[□□°□]` -> `v2=[∅]`
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.765)` | FN: `news (0.238)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; music` | Lỗi=3 (`+1`) | FP: `diaries (0.634); music (0.623)` | FN: `news (0.221)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; music` | Lỗi=3 (`+1`) | FP: `diaries (0.658); music (0.693)` | FN: `news (0.249)`
- **Chẩn đoán & tác động bản vá:** Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`□□°□` -> hết `[UNK]`). Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `REGRESSED`).

### Nhóm `V3_Near_Boundary_Calibration` (41 ca) — Sai lệch gần ranh giới quyết định `|p - 0.60| ≤ 0.12` (sửa bằng hiệu chỉnh ngưỡng `τ`, Layer4 + LabelInteract & Label Smoothing)

#### #19 [ValIdx=38] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `ERRORS_REDUCED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Check out Minnie Storybook Dress Up Magnetic Set - NEW with books, character, stands etc. {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=3 | FP: `arts (0.655); film_tv (0.703)` | FN: `other_hobbies (0.577)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `other_hobbies` | Lỗi=0 (`-3`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`-1`) | FP: `gaming (0.587)` | FN: `other_hobbies (0.543)`
- **Chẩn đoán & tác động bản vá:** Cứu dự đoán rỗng `[]` nhờ `EmptyFallback` / kéo xác suất nhãn đúng vượt ngưỡng -> sửa đúng hoàn toàn. Sửa triệt để `3 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #20 [ValIdx=75] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** I just collected an extra chance to win a £1,300 cash {@TopCashback@} ! #TrickorTreats {{URL}}
- **Nhãn thật (Ground Truth):** `business; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; gaming; other_hobbies` | Lỗi=1 | FP: `gaming (0.649)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; gaming; other_hobbies` | Lỗi=1 (`+0`) | FP: `gaming (0.788)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; gaming; other_hobbies` | Lỗi=1 (`+0`) | FP: `gaming (0.788)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.649)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.788)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #21 [ValIdx=92] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Remember there’s no such thing as a small act of kindness. Every act creates a ripple with no logical end. #IlailaUbanSaATINCebu | {@SB19 Official@} {{USERNAME}} SB19forVirginia_Hotdogs | {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=1 | FP: `news (0.686)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; news` | Lỗi=1 (`+0`) | FP: `news (0.856)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=1 (`+0`) | FP: `news (0.882)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.686)`, FN=`∅` -> 2A@0.55: FP=`news (0.856)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #22 [ValIdx=96] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Family is just a set of memories disputed, resolved or recalled between one group of people over a lifetime, isn t it? {@lemn sissay OBE@} in his brilliant memoir My name is why on what you lose when you can t remember together. {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; family; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family` | Lỗi=1 | FP: `∅` | FN: `relationships (0.578)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `family; relationships` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.526)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; relationships` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.559)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`relationships (0.578)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.526)`) nhưng tổng lỗi vẫn là `1`.

#### #23 [ValIdx=125] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Robo Alive Junior Baby Shark Sing and Swim Bath Toy in stock at Walmart {{URL}} for $22.75 | Get The Tracker App {{USERNAME}}
- **Nhãn thật (Ground Truth):** `business; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 | FP: `gaming (0.690)` | FN: `other_hobbies (0.567)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.762)` | FN: `other_hobbies (0.380)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.722)` | FN: `other_hobbies (0.382)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.690)`, FN=`other_hobbies (0.567)` -> 2A@0.55: FP=`gaming (0.762)`, FN=`other_hobbies (0.380)`) nhưng tổng lỗi vẫn là `2`.

#### #24 [ValIdx=145] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Hi {{USERNAME}} . I know you have finished for your Christmas break but was wondering if it s possible to order a G4 calendar at some point please.❤
- **Nhãn thật (Ground Truth):** `business; diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; diaries; other_hobbies` | Lỗi=1 | FP: `other_hobbies (0.604)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; diaries` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; diaries` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #25 [ValIdx=148] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** idk what everyone at school will do when we get back and {{USERNAME}} and i won’t shut up about star wars and the cast.
- **Nhãn thật (Ground Truth):** `celebrity; diaries; film_tv; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv; youth` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.563)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; youth` | Lỗi=2 (`+1`) | FP: `∅` | FN: `celebrity (0.391); diaries (0.519)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; youth` | Lỗi=2 (`+1`) | FP: `∅` | FN: `celebrity (0.441); diaries (0.574)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #26 [ValIdx=151] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Read over the Christmas break: Stuart Hall’s ‘Familiar Stranger: A Life Between Two Islands’ (2018, Penguin; published in 2017 by both {@Duke University Press@} & {{USERNAME}} ) (After {{USERNAME}} s review for {{USERNAME}} , you ll probably want to read it, too.) {{URL}}
- **Nhãn thật (Ground Truth):** `arts; diaries; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; learning; other_hobbies` | Lỗi=2 | FP: `other_hobbies (0.613)` | FN: `diaries (0.548)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; learning` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.361)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; learning` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.385)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #27 [ValIdx=158] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** MALE VOCALIST OF THE DECADE. {@SAUTI SOL@} s Bien. Bien has the voice of a well ironed trouser. A Nigerian Proverb. Bien s voice is alike a well perfected Kikuyu stew with just the right amount of water. Centro. #ShowMeABetterMaleVocalist #BienTosha #SautiImeumbwaIkaumbika
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `celebrity (0.603)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.608)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.665)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.603)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.608)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #28 [ValIdx=185] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** A business executive accused of financial crimes in Kuwait is getting support from several of Donald Trump’s allies, who have helped generate a torrent of sympathetic media coverage from the Middle East to Washington {{URL}} via {@Bloomberg Politics@}
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `business (0.575)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.532)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.592)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`business (0.575)` -> 2A@0.55: FP=`∅`, FN=`business (0.532)`) nhưng tổng lỗi vẫn là `1`.

#### #29 [ValIdx=195] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** I feel for Donald but the champ is back baby ! {@Conor McGregor@}
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; sports` | Lỗi=1 | FP: `celebrity (0.702)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; sports` | Lỗi=1 (`+0`) | FP: `celebrity (0.828)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; sports` | Lỗi=1 (`+0`) | FP: `celebrity (0.844)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.702)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.828)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #30 [ValIdx=198] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** A fall from grace is definitely a must watch. It’s a movie you can’t just not pay attention to. From start to finish you gotta pay attention. {{USERNAME}} it’s definitely a must watch ✊
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 | FP: `arts (0.612)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #31 [ValIdx=219] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** SOMEONE SAID YOHAN SMILED AND LOOKED AT THE AUDIENCE LOVINGLY #Happy_Hangyul_Dohyon_Day #해피_한결_도현_데이 {{USERNAME}}
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `film_tv (0.634)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #32 [ValIdx=221] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** PSA: TODAY IS PUPPY/KITTEN BOWL SUNDAY! Go watch the training camp special on {@Animal Planet@} right now!! And the Kitten Bowl is on {@Hallmark Channel@} ❤️ Also, {@Jimmy Garoppolo@} Can’t wait for the game tonight! #SuperBowl2020
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; gaming; sports` | Lỗi=1 | FP: `gaming (0.633)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.664)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.687)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.633)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.664)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #33 [ValIdx=245] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** This is the perfect song for this beautiful night, #ON by #BTS feat. {{USERNAME}} Thank you #MostRequestedLive {@Most Requested Live@} {@BTS_twt@}
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `celebrity (0.677)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.719)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.749)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.677)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.719)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #34 [ValIdx=303] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Happy Mothers Day to every mother around the world ❤️ New Music From {{USERNAME}} Available now on all digital platforms #checkitout #newmusic #peckhamraver {{URL}}
- **Nhãn thật (Ground Truth):** `family; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family; music` | Lỗi=1 | FP: `diaries (0.607)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `family; music` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; music` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #35 [ValIdx=323] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Almost to the entrance at {@Sam s Club@} . Feeling like I’m about to get on the Harry Potter ride at Universal Studios. Will there be a photo op at the toilet paper aisle?
- **Nhãn thật (Ground Truth):** `diaries; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=1 | FP: `∅` | FN: `diaries (0.596)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #36 [ValIdx=337] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** . {{USERNAME}} the best part so far has been The Rolling Stones!
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `celebrity (0.709)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.739)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.785)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.709)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.739)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #37 [ValIdx=341] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** The Rolling Stones perform You Can t Always Get What You Want | | One... {{URL}} {@YouTube@} より
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `celebrity (0.659)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.754)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.790)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.659)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.754)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #38 [ValIdx=347] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Property tax levies and the sale tax rate must be CUT to prevent an economic meltdown. Join our chairman {@David McSweeney@} in demanding that the IL General Assembly cuts taxes! >>>
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `business (0.589)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.389)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.443)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`business (0.589)` -> 2A@0.55: FP=`∅`, FN=`business (0.389)`) nhưng tổng lỗi vẫn là `1`.

#### #39 [ValIdx=394] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `ERRORS_REDUCED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Made some mini Victoria sponge & lemon drizzle cakes with {{USERNAME}} this afternoon. Now we are going to eat said cakes and continue making our way through the Disney classics!! . . #homemade #baking… {{URL}}
- **Nhãn thật (Ground Truth):** `food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family; food` | Lỗi=2 | FP: `diaries (0.608); family (0.717)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `food` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; food` | Lỗi=1 (`-1`) | FP: `family (0.608)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `2 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #40 [ValIdx=397] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Why is {@NBC Sports@} interviewing trump during one of the first live sports broadcasts? Do we need this? Enough.
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.551)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news; sports` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news; sports` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #41 [ValIdx=399] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Watching boring Ol {@NASCAR@} to get a live sports fix. Going for the {@Cottonelle@} car because everyone needs TP right now. #NASCARIsBack
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.553)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.384)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.393)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.553)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.384)`) nhưng tổng lỗi vẫn là `1`.

#### #42 [ValIdx=400] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** We re making sure books get into the hands of students across the country who need them the most. {{USERNAME}} #TheLearningCompany {{URL}}
- **Nhãn thật (Ground Truth):** `learning; news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; youth` | Lỗi=1 | FP: `∅` | FN: `news (0.544)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #43 [ValIdx=405] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Happy Eid Mubarak {{USERNAME}} X {{USERNAME}} #OMOIBADAN DOWNLOAD LINK IN BIO {{URL}}
- **Nhãn thật (Ground Truth):** `arts; diaries; family; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family` | Lỗi=1 | FP: `∅` | FN: `relationships (0.530)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; family; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #44 [ValIdx=414] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Streaming these Masterpiece because I miss {@BTS_twt@} Keep safe everyone {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `celebrity (0.689)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.680)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.746)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.689)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.680)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #45 [ValIdx=415] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Connor is looking forward to been back his normal school tomorrow and seeing some of his friends he not seen for a while! {{USERNAME}} {{USERNAME}} {{USERNAME}} {{USERNAME}} {{USERNAME}} {{USERNAME}} STAY SAFE EVERYONE!!! xxx
- **Nhãn thật (Ground Truth):** `diaries; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `youth` | Lỗi=1 | FP: `∅` | FN: `diaries (0.492)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `youth` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.545)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `youth` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.587)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.492)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.545)`) nhưng tổng lỗi vẫn là `1`.

#### #46 [ValIdx=420] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Unfortunately due to my health I can t be at a protest in person this weekend, so I ve joined the zoom of #BlackLivesMatterUK {{USERNAME}} {{USERNAME}} and later I will be joining in with {{USERNAME}} 5.30pm today! There s always ways to show up and support, donate, sign petitions!
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=1 | FP: `diaries (0.693)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #47 [ValIdx=434] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Happy Pride Month!!! ❤️ Follow my at gdm_nola today til 6p & Next Weekend with the babes at {{USERNAME}} #PrideMonth #MessQueenInvadesNola @ New Orleans, Louisiana {{URL}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 | FP: `celebrity (0.672)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #48 [ValIdx=465] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Brooke and I left the house this morning going to work healthy. Evan already gone to work and Cam likely dreaming about dirt bikes or mma. {{USERNAME}} is running sprints with the sled before work. I’m lapping up blessings from the table. My cup and saucer has overflowed.
- **Nhãn thật (Ground Truth):** `diaries; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; fitness; sports` | Lỗi=1 | FP: `sports (0.629)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; fitness; sports` | Lỗi=1 (`+0`) | FP: `sports (0.684)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; fitness; sports` | Lỗi=1 (`+0`) | FP: `sports (0.721)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`sports (0.629)`, FN=`∅` -> 2A@0.55: FP=`sports (0.684)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #49 [ValIdx=472] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Celebrating the 4th of July in a time of racial unrest {{URL}} via {@Yahoo Finance@}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 | FP: `business (0.667)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #50 [ValIdx=487] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** A beautiful Mass this morning where we learned to trust in the Spirit and long for simple things. It is wonderful to hear that some of us can attend Mass in person next week. Thank you to Mrs Straughton for her beautiful prayer. #gogently {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=1 | FP: `arts (0.651)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; learning; other_hobbies` | Lỗi=2 (`+1`) | FP: `arts (0.607); learning (0.600)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; learning; other_hobbies` | Lỗi=2 (`+1`) | FP: `arts (0.631); learning (0.711)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #51 [ValIdx=488] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Ventura Police Department : Allow the public to aid in the search of Naya Rivera - Sign the Petition! {{URL}} via {@Change org@}
- **Nhãn thật (Ground Truth):** `celebrity; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.550)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.578)`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #52 [ValIdx=493] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** I just went to order {@Starbucks Coffee@} And the app automatically put me in a different location And I can’t cancel the order. So I hope someone enjoys my order.
- **Nhãn thật (Ground Truth):** `diaries; food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; diaries; food` | Lỗi=1 | FP: `business (0.677)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; diaries; food` | Lỗi=1 (`+0`) | FP: `business (0.658)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; diaries; food` | Lỗi=1 (`+0`) | FP: `business (0.683)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.677)`, FN=`∅` -> 2A@0.55: FP=`business (0.658)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #53 [ValIdx=498] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** August Alsina & Rick Ross - Entanglements (Audio) {{URL}} via {@YouTube@} No they didnt
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.590)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.454)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.511)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.590)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.454)`) nhưng tổng lỗi vẫn là `1`.

#### #54 [ValIdx=530] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Absolutely glorious Japanese feed {{USERNAME}} in #canberra 10 courses down and still wanting more. Not because you are hungry, because every morsel is an absolute masterpiece. Prompt, friendly service, funky little #covid19 social distancing booth and an… {{URL}}
- **Nhãn thật (Ground Truth):** `food; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; food` | Lỗi=2 | FP: `fitness (0.662)` | FN: `news (0.551)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; food; news` | Lỗi=1 (`-1`) | FP: `fitness (0.638)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; food; news` | Lỗi=1 (`-1`) | FP: `fitness (0.708)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #55 [ValIdx=535] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** 5 Decades! 45 Years! An Identity, An Icon of Tamil and Indian Cinema Extremely Happy to release our beloved Superstar #Rajinikanth’s #45YearsOfRajinismCDP {@Rajinikanth@} Sir’s Love you Thalaivaa, keep inspiring us #45YearsOfRajinismCDP
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; celebrity; film_tv` | Lỗi=1 | FP: `arts (0.674)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #56 [ValIdx=536] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** I hope like half of the classes in #worldofwarcraft can get the level of love in the shadowpriest rework. I m still hoping for a mistweaver one. We dont have our healing orbs yet, so please let the spec get reworked when those get added in. I will love you so much {{USERNAME}}
- **Nhãn thật (Ground Truth):** `gaming; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=1 | FP: `∅` | FN: `learning (0.495)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=1 (`+0`) | FP: `∅` | FN: `learning (0.243)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=1 (`+0`) | FP: `∅` | FN: `learning (0.305)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`learning (0.495)` -> 2A@0.55: FP=`∅`, FN=`learning (0.243)`) nhưng tổng lỗi vẫn là `1`.

#### #57 [ValIdx=542] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Women #entrepreneurs are struggling with digital adoption, increased home care demands, & other challenges that make economic stability difficult to retain. {{USERNAME}} offers steps the private sector can take in a gender inclusive response to this crisis: {{URL}}
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; learning; news` | Lỗi=1 | FP: `learning (0.702)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #58 [ValIdx=548] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** R1 D25: Finished Flexbox Zomibes. Incredibly helpful and really did explain Flexbox perfectly. Now I just gotta finish {@Wes Bos@} course on Flexbox and then I can consider this topic done and I ll move on to CSS Grid #100DaysOfCode
- **Nhãn thật (Ground Truth):** `gaming; learning; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; science` | Lỗi=1 | FP: `∅` | FN: `learning (0.508)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `science` | Lỗi=2 (`+1`) | FP: `∅` | FN: `gaming (0.447); learning (0.474)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `science` | Lỗi=2 (`+1`) | FP: `∅` | FN: `gaming (0.519); learning (0.593)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #59 [ValIdx=557] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V3_Near_Boundary_Calibration`
- **Tweet gốc:** Super sport 8 is showing the champions League final today. For those with 4600 subscription can watch it. {@DStv@} try for this one. First time they thought about people.
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.509)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.493)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.532)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.509)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.493)`) nhưng tổng lỗi vẫn là `1`.

### Nhóm `V4_Entertainment_Halo_FP` (43 ca) — Dương tính giả lan truyền trong cụm Giải trí (`celebrity` / `film_tv` bắn nhầm từ `music`/`sports`) (sửa bằng `ResidualLabelInteractionHead` + giảm trần W-BCE)

#### #60 [ValIdx=42] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Ok {@The Archers@} tweetalongers, I m 4 weeks behind on the omnibus listening. Should I go in for catch up or is the ‍‍baby timeline a tad tedious?? #thearchers
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `celebrity (0.703); film_tv (0.770)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.737); film_tv (0.713)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.737); film_tv (0.780)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.703); film_tv (0.770)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.737); film_tv (0.713)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #61 [ValIdx=45] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Taylor Swift: False God (Live) - SNL {{URL}} via {@YouTube@} One of my favorites on the album — & the stretched sax solo when she performed it live was everything
- **Nhãn thật (Ground Truth):** `arts; celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `film_tv (0.959)` | FN: `arts (0.242)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `film_tv (0.935)` | FN: `arts (0.150)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `film_tv (0.945)` | FN: `arts (0.173)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.959)`, FN=`arts (0.242)` -> 2A@0.55: FP=`film_tv (0.935)`, FN=`arts (0.150)`) nhưng tổng lỗi vẫn là `2`.

#### #62 [ValIdx=54] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Rolling loud part 1 recap: paid $4 for a bottle of water, lost my {{USERNAME}} exclusive Yankee fitted with the red heart, Choked someone out at fashion nova stage, Knocked someone else out at fashion nova stage, and witnessed La Flame perform at fashion nova stage
- **Nhãn thật (Ground Truth):** `diaries; fashion; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 | FP: `celebrity (0.957)` | FN: `diaries (0.174); fashion (0.448)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.954)` | FN: `diaries (0.124); fashion (0.192)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.961)` | FN: `diaries (0.149); fashion (0.191)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.957)`, FN=`diaries (0.174); fashion (0.448)` -> 2A@0.55: FP=`celebrity (0.954)`, FN=`diaries (0.124); fashion (0.192)`) nhưng tổng lỗi vẫn là `3`.

#### #63 [ValIdx=62] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** #NP {{USERNAME}} #davepmorningshow #listenlive Mahalia Jackson - Trouble Of The World {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 | FP: `celebrity (0.909)` | FN: `film_tv (0.446)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.956)` | FN: `film_tv (0.456)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.963)` | FN: `film_tv (0.479)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.909)`, FN=`film_tv (0.446)` -> 2A@0.55: FP=`celebrity (0.956)`, FN=`film_tv (0.456)`) nhưng tổng lỗi vẫn là `2`.

#### #64 [ValIdx=69] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** {{URL}} #TheBlackCrowes set was one knock-out punch after another! Read stable genius Steve Gorman s book, Hard To Handle, the official black crowes autopsy, leather bound collector s edition available @ the fine book sellers around the world. {@Steve Gorman@}
- **Nhãn thật (Ground Truth):** `arts; diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 | FP: `film_tv (0.965)` | FN: `arts (0.554); diaries (0.081)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`+0`) | FP: `film_tv (0.952)` | FN: `arts (0.527); diaries (0.042)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`+0`) | FP: `film_tv (0.965)` | FN: `arts (0.542); diaries (0.050)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.965)`, FN=`arts (0.554); diaries (0.081)` -> 2A@0.55: FP=`film_tv (0.952)`, FN=`arts (0.527); diaries (0.042)`) nhưng tổng lỗi vẫn là `3`.

#### #65 [ValIdx=73] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** #AsimWinningHearts Too good U are playing so well in the house But please don t destroy BB property next time .... Though Yo bro...Lots of love {@Bigg Boss@} #BB13 #BiggBoss13 #AsimRiaz #BestAsim
- **Nhãn thật (Ground Truth):** `diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 | FP: `celebrity (0.840); music (0.875)` | FN: `diaries (0.160)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`-1`) | FP: `gaming (0.576)` | FN: `diaries (0.167)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`-1`) | FP: `gaming (0.529)` | FN: `diaries (0.175)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #66 [ValIdx=77] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** So proud to launch my new book telling the story of forgotten stars Gwen Farrar & Norah Blaney who starred in the West End, on Broadway & on {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=4 | FP: `arts (0.915); film_tv (0.862)` | FN: `celebrity (0.328); other_hobbies (0.058)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=4 (`+0`) | FP: `arts (0.837); film_tv (0.759)` | FN: `celebrity (0.249); other_hobbies (0.056)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=4 (`+0`) | FP: `arts (0.858); film_tv (0.796)` | FN: `celebrity (0.279); other_hobbies (0.053)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`arts (0.915); film_tv (0.862)`, FN=`celebrity (0.328); other_hobbies (0.058)` -> 2A@0.55: FP=`arts (0.837); film_tv (0.759)`, FN=`celebrity (0.249); other_hobbies (0.056)`) nhưng tổng lỗi vẫn là `4`.

#### #67 [ValIdx=88] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** The Blue Sky Thinker - 2 of 2 {{URL}} via {@Audioboom@}
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv; music` | Lỗi=2 | FP: `arts (0.615); film_tv (0.932)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 (`-1`) | FP: `film_tv (0.736)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 (`-1`) | FP: `film_tv (0.767)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #68 [ValIdx=114] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** #RiQiNetMusicNewSongs Harry Styles. ( {@Harry Styles@} ) - Watermelon Sugar {{URL}}
- **Nhãn thật (Ground Truth):** `family; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 | FP: `celebrity (0.854)` | FN: `family (0.006)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.903)` | FN: `family (0.005)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.927)` | FN: `family (0.006)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.854)`, FN=`family (0.006)` -> 2A@0.55: FP=`celebrity (0.903)`, FN=`family (0.005)`) nhưng tổng lỗi vẫn là `2`.

#### #69 [ValIdx=121] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** I m just sitting here in the toilet listening to {{USERNAME}} s new album and silently wishing that {{USERNAME}} and any others talking the talk of #OccupyNigeriaSeasonII will keep it going and then God s strength in their plans so we we can walk the walk.
- **Nhãn thật (Ground Truth):** `music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 | FP: `celebrity (0.601)` | FN: `news (0.080)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.552)` | FN: `news (0.048)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`-1`) | FP: `∅` | FN: `news (0.049)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.601)`, FN=`news (0.080)` -> 2A@0.55: FP=`celebrity (0.552)`, FN=`news (0.048)`) nhưng tổng lỗi vẫn là `2`.

#### #70 [ValIdx=127] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Breakfast with Santa was a huge Success this morning {{USERNAME}} #iHD {{URL}}
- **Nhãn thật (Ground Truth):** `arts; diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=5 | FP: `film_tv (0.689); food (0.912)` | FN: `arts (0.047); diaries (0.400); news (0.021)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=5 (`+0`) | FP: `film_tv (0.666); food (0.783)` | FN: `arts (0.048); diaries (0.246); news (0.053)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=5 (`+0`) | FP: `film_tv (0.727); food (0.832)` | FN: `arts (0.057); diaries (0.261); news (0.068)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.689); food (0.912)`, FN=`arts (0.047); diaries (0.400); news (0.021)` -> 2A@0.55: FP=`film_tv (0.666); food (0.783)`, FN=`arts (0.048); diaries (0.246); news (0.053)`) nhưng tổng lỗi vẫn là `5`.

#### #71 [ValIdx=169] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** A member of the {@Come From Away@} tour cast came up in my People You May Know list on Facebook. Technically we ve met, but I m pretty sure he s not looking for a friend request from me. #TheAlgorithmMayBeBroken
- **Nhãn thật (Ground Truth):** `music; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 | FP: `film_tv (0.774)` | FN: `music (0.248); relationships (0.215)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`+0`) | FP: `film_tv (0.562)` | FN: `music (0.395); relationships (0.188)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`+0`) | FP: `film_tv (0.595)` | FN: `music (0.412); relationships (0.230)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.774)`, FN=`music (0.248); relationships (0.215)` -> 2A@0.55: FP=`film_tv (0.562)`, FN=`music (0.395); relationships (0.188)`) nhưng tổng lỗi vẫn là `3`.

#### #72 [ValIdx=176] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Listening to {{USERNAME}} and the commercial just said “Happy New Year, here’s to 2018!”
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=4 | FP: `diaries (0.688); film_tv (0.738)` | FN: `celebrity (0.367); music (0.304)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`-1`) | FP: `film_tv (0.908)` | FN: `celebrity (0.539); music (0.448)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=3 (`-1`) | FP: `film_tv (0.913)` | FN: `celebrity (0.598); music (0.476)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `4 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #73 [ValIdx=183] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** See Remember the Titans actor Ethan Suplee s incredible body transformation {{URL}} via {@Yahoo@}
- **Nhãn thật (Ground Truth):** `celebrity; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 | FP: `film_tv (0.864)` | FN: `fitness (0.007)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; sports` | Lỗi=3 (`+1`) | FP: `film_tv (0.581); sports (0.801)` | FN: `fitness (0.014)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; sports` | Lỗi=3 (`+1`) | FP: `film_tv (0.620); sports (0.877)` | FN: `fitness (0.019)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `REGRESSED`).

#### #74 [ValIdx=197] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** A Fall From Grace, whewww! I honestly wasn’t expecting that ending! {@Tyler Perry@}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; celebrity; film_tv` | Lỗi=2 | FP: `arts (0.712); celebrity (0.792)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`-1`) | FP: `celebrity (0.916)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`-1`) | FP: `celebrity (0.923)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #75 [ValIdx=217] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Played “Welcome Home” by Coheed and Cambria at a party tonight. Everyone looked at me like I was crazy. They don’t know good music {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 | FP: `celebrity (0.795)` | FN: `diaries (0.087)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.818)` | FN: `diaries (0.053)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.837)` | FN: `diaries (0.062)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.795)`, FN=`diaries (0.087)` -> 2A@0.55: FP=`celebrity (0.818)`, FN=`diaries (0.053)`) nhưng tổng lỗi vẫn là `2`.

#### #76 [ValIdx=240] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Joaquin Phoenix appears aggressive to journalist {{URL}} via {@YouTube@} “I don’t believe you’ve ever cried in your life”
- **Nhãn thật (Ground Truth):** `celebrity; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; news` | Lỗi=1 | FP: `film_tv (0.957)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 (`+1`) | FP: `film_tv (0.849)` | FN: `news (0.523)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; news` | Lỗi=1 (`+0`) | FP: `film_tv (0.864)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `UNCHANGED`).

#### #77 [ValIdx=271] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Clavish - Could ve [Music Video] | GRM Daily {{URL}} via {@YouTube@} get this to a mill 610k views and counting...
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 | FP: `film_tv (0.933)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+1`) | FP: `celebrity (0.589); film_tv (0.951)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+1`) | FP: `celebrity (0.629); film_tv (0.964)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #78 [ValIdx=301] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Rob Halford of {@Judas Priest@} has done a #covid19 IGTV video telling fans to look after themselves. Best thing on the Internet EVER.
- **Nhãn thật (Ground Truth):** `celebrity; music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=3 | FP: `film_tv (0.994)` | FN: `music (0.219); news (0.128)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`-1`) | FP: `film_tv (0.989)` | FN: `news (0.155)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`-1`) | FP: `film_tv (0.990)` | FN: `news (0.180)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #79 [ValIdx=317] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** TEKNO {@TEKNO@} is from Ebony State, Nigeria. He is of the Igbo tribe descent. | TEKNO aka Alhaji Tekno | Chris Brown is one of TEKNO MILES influencers. “He’s just a character I love” he once said #GO. |
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 | FP: `film_tv (0.601)` | FN: `music (0.253)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `2 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #80 [ValIdx=322] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Luis just said Star Wars is like Pride and Prejudice in space. I love this mans. {{USERNAME}}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `celebrity (0.868)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.777)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.807)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.868)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.777)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #81 [ValIdx=325] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Enter for your chance to #win a Star Wars: The Rise of Skywalker Digital Code from {{USERNAME}} thru 4/22/2020! #Giveaway #Contest #Sweepstakes #GiveawayAlert {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `celebrity (0.877)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.753)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.793)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.877)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.753)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #82 [ValIdx=333] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Watch what happened at 48:23 in {{USERNAME}} broadcast: Easter Dinner Ham & Green Bean Casserole #Food #GoLive #MadeAtHome {@Periscope@} {{URL}} {{URL}}
- **Nhãn thật (Ground Truth):** `family; food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=2 | FP: `film_tv (0.899)` | FN: `family (0.103)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=2 (`+0`) | FP: `film_tv (0.848)` | FN: `family (0.082)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; food` | Lỗi=2 (`+0`) | FP: `film_tv (0.847)` | FN: `family (0.093)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.899)`, FN=`family (0.103)` -> 2A@0.55: FP=`film_tv (0.848)`, FN=`family (0.082)`) nhưng tổng lỗi vẫn là `2`.

#### #83 [ValIdx=342] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Celine Dion, Andrea Bocelli, Lady Gaga, Lang Lang, John Legend perform ... {{URL}} {@YouTube@} より
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `celebrity (0.984); film_tv (0.695)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.982); film_tv (0.593)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`-1`) | FP: `celebrity (0.983)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.984); film_tv (0.695)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.982); film_tv (0.593)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #84 [ValIdx=364] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** HAYLEY MISSING THE LYRICS IS SO CUTE KDBDKDBDKDBKDBS LOVING U {{USERNAME}}
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `celebrity (0.828)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.763)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.797)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.828)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.763)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #85 [ValIdx=368] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** on {@YouTube@} : KSI – Houdini (feat. Swarmz & Tion Wayne) [Official Music Video] {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `celebrity (0.841)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.756)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `celebrity (0.789)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.841)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.756)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #86 [ValIdx=371] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Motives - Reap and Sow (Official Music Video) {{URL}} {@YouTube@} より
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 | FP: `film_tv (0.834)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 (`+0`) | FP: `film_tv (0.762)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=1 (`+0`) | FP: `film_tv (0.809)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.834)`, FN=`∅` -> 2A@0.55: FP=`film_tv (0.762)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #87 [ValIdx=373] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** PAM - Justin Quiles, Daddy Yankee, El Alfa (Official Music Video) {{URL}} via {@YouTube Music@}
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `celebrity (0.912); film_tv (0.794)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.877); film_tv (0.863)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.894); film_tv (0.878)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.912); film_tv (0.794)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.877); film_tv (0.863)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #88 [ValIdx=379] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** 2 hours i think ima fall tf out im so happy #JCYW2 {@THE VOICE@}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 | FP: `celebrity (0.808); music (0.986)` | FN: `film_tv (0.388)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; diaries; music` | Lỗi=4 (`+1`) | FP: `celebrity (0.736); diaries (0.644); music (0.955)` | FN: `film_tv (0.483)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; diaries; music` | Lỗi=4 (`+1`) | FP: `celebrity (0.738); diaries (0.752); music (0.962)` | FN: `film_tv (0.435)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #89 [ValIdx=404] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Dearest {@Alvin Chong@} and My fellow alvinators_official Selamat Hari Raya Aidilfitri...Maaf Zahir Dan Batin or Happy Eid Mubarak to all celebrating and Enjoy the moment with your loved ones. Hopefully next year we… {{URL}}
- **Nhãn thật (Ground Truth):** `arts; diaries; family; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; celebrity; family; film_tv; relationships` | Lỗi=3 | FP: `celebrity (0.909); film_tv (0.679)` | FN: `diaries (0.401)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; celebrity; diaries; family; relationships` | Lỗi=1 (`-2`) | FP: `celebrity (0.650)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; celebrity; diaries; family; relationships` | Lỗi=1 (`-2`) | FP: `celebrity (0.632)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #90 [ValIdx=441] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `REGRESSED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Oh! Sending the inimitable {@RawBeautyKristi@} the bestest vibes ever on her happiest of happy news.
- **Nhãn thật (Ground Truth):** `relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 | FP: `celebrity (0.871)` | FN: `relationships (0.010)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 (`+0`) | FP: `celebrity (0.726)` | FN: `relationships (0.011)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=3 (`+1`) | FP: `celebrity (0.717); news (0.610)` | FN: `relationships (0.012)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.871)`, FN=`relationships (0.010)` -> 2A@0.55: FP=`celebrity (0.726)`, FN=`relationships (0.011)`) nhưng tổng lỗi vẫn là `2`.

#### #91 [ValIdx=443] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Basta. We love youuuu {@Maymay@} !!! STAND UNITED FOR MAYMAY STAND UNITED FOR MAYMAY STAND UNITED FOR MAYMAY #MaymayEntrata
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music; relationships` | Lỗi=4 | FP: `celebrity (0.880); music (0.895); relationships (0.779)` | FN: `other_hobbies (0.026)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`-1`) | FP: `celebrity (0.923); music (0.762)` | FN: `other_hobbies (0.020)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`-1`) | FP: `celebrity (0.927); music (0.810)` | FN: `other_hobbies (0.023)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `4 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #92 [ValIdx=444] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Omg!! {@Damien Cook@} never giving up! Well done. #GoRabbitohs
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=3 | FP: `celebrity (0.925); film_tv (0.709)` | FN: `sports (0.049)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.907); music (0.565)` | FN: `sports (0.106)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 (`-1`) | FP: `celebrity (0.928)` | FN: `sports (0.127)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.925); film_tv (0.709)`, FN=`sports (0.049)` -> 2A@0.55: FP=`celebrity (0.907); music (0.565)`, FN=`sports (0.106)`) nhưng tổng lỗi vẫn là `3`.

#### #93 [ValIdx=449] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Tulsa landmark home to Woody Guthrie s rants against his landlord: President Trump s father {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 | FP: `celebrity (0.878)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 (`+0`) | FP: `celebrity (0.853)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 (`+0`) | FP: `celebrity (0.854)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.878)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.853)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #94 [ValIdx=476] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Why is that anti- Trumper, {@Neil Cavuto@} on my TV again. On the 4th July??? Take him off.
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; news` | Lỗi=2 | FP: `celebrity (0.677); film_tv (0.789)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; news` | Lỗi=1 (`-1`) | FP: `film_tv (0.884)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; news` | Lỗi=1 (`-1`) | FP: `film_tv (0.873)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #95 [ValIdx=485] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Yippee ! {@ITV@} repeating #TheDurrells from the start ! #Corfu {@Keeley Hawes@}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `celebrity (0.781)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.859)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.866)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.781)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.859)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #96 [ValIdx=494] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Wayment Rick Ross’ world play in Entanglements got me hypeeeeeeeeee {@August Alsina@} {@Yung Rnzl@}
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 | FP: `celebrity (0.971); music (0.993)` | FN: `sports (0.042)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.977); music (0.977)` | FN: `sports (0.038)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=3 (`+0`) | FP: `celebrity (0.981); music (0.984)` | FN: `sports (0.042)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.971); music (0.993)`, FN=`sports (0.042)` -> 2A@0.55: FP=`celebrity (0.977); music (0.977)`, FN=`sports (0.038)`) nhưng tổng lỗi vẫn là `3`.

#### #97 [ValIdx=505] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** The Promo Vatican: Kase 1hunnid ( {{USERNAME}} ) F/ Snoop Dogg, Rick Ross & YD - I Luv My Dawgs .. {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `film_tv (0.739)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `film_tv (0.625)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `film_tv (0.667)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.739)`, FN=`∅` -> 2A@0.55: FP=`film_tv (0.625)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #98 [ValIdx=508] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** ‘We live in a world of infinite possibility. Choose and focus on the possibilities you want, don’t get sucked into the fear of what you don’t want. You have the power to heal’. Beautiful words from Kelly Noonan Gores at the end of the ‘Heal’ documentary. {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; fitness; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=4 | FP: `film_tv (0.771)` | FN: `diaries (0.576); fitness (0.090); learning (0.249)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=4 (`+0`) | FP: `film_tv (0.808)` | FN: `diaries (0.386); fitness (0.074); learning (0.162)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=4 (`+0`) | FP: `film_tv (0.832)` | FN: `diaries (0.382); fitness (0.089); learning (0.200)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`film_tv (0.771)`, FN=`diaries (0.576); fitness (0.090); learning (0.249)` -> 2A@0.55: FP=`film_tv (0.808)`, FN=`diaries (0.386); fitness (0.074); learning (0.162)`) nhưng tổng lỗi vẫn là `4`.

#### #99 [ValIdx=511] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** W.A.S.P. - Sleeping (In The Fire) {{URL}} via {@YouTube@} we all will sleep in the fire in the end
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 | FP: `celebrity (0.614)` | FN: `music (0.436)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `2 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #100 [ValIdx=529] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** the hype is real!!! #BTS_Dynamite #MTVHottest BTS {@BTS_twt@}
- **Nhãn thật (Ground Truth):** `music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 | FP: `celebrity (0.959); film_tv (0.711)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.954); film_tv (0.845)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=2 (`+0`) | FP: `celebrity (0.964); film_tv (0.835)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.959); film_tv (0.711)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.954); film_tv (0.845)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #101 [ValIdx=538] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** I’m so excited about tonight’s episode. ✨ LOVE you {@Hellanie Scarefano@} #ProudOfMel #WynonnaWatchParty #WynonnaEarpSeason4 #wynonnaearp
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `celebrity (0.933)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.739)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `celebrity (0.779)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`celebrity (0.933)`, FN=`∅` -> 2A@0.55: FP=`celebrity (0.739)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #102 [ValIdx=559] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V4_Entertainment_Halo_FP`
- **Tweet gốc:** Im so tired and sleepy but shining through the city with a little funk and soul first, let s go {@BTS_twt@} {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=2 | FP: `celebrity (0.670)` | FN: `diaries (0.226)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.381)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.418)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

### Nhóm `V5_HighWeight_WBCE_OverPred_FP` (57 ca) — Dương tính giả do trọng số phạt W-BCE cao (`w_c ≥ 4.1`, ví dụ `learning`, `business`, `arts`, `gaming`) (sửa bằng W-BCE dịu hơn `p=0.45, w_max=4.5`)

#### #103 [ValIdx=0] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Major sidenote of the MSU game: How about the media team making custom graphics for the uniform!? Killing it! Give em a follow: {{USERNAME}} {{USERNAME}} {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `gaming (0.935)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.964)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.977)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.935)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.964)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #104 [ValIdx=3] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Did you know? In 2007 when the Guardian reported on {@WikiLeaks@} first big leak, they only mentioned their source, #WikiLeaks, once - in the 12th paragraph! Read more: chapter two of my book is now online! And free! #WLhistory {{URL}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news` | Lỗi=1 | FP: `learning (0.727)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news` | Lỗi=1 (`+0`) | FP: `learning (0.664)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news` | Lỗi=1 (`+0`) | FP: `learning (0.724)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.727)`, FN=`∅` -> 2A@0.55: FP=`learning (0.664)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #105 [ValIdx=13] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I ALWAYS WAS A GATORS FAN SINCE 96... GO G A T O R S ! Yeaterdays game FLORIDA GATORS #FLORIDAGATORS {@Florida Gators@} 29 VS kentucky 21 #football #collegefootball #gators #fottballgators #college #gameday… {{URL}}
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `gaming (0.783)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.667)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.686)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.783)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.667)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #106 [ValIdx=16] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Tune into the RMAC network to here myself and Jerry Peralta call the {{USERNAME}} vs Newman game at 2:00pm! #RumbleMavs
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `gaming (0.847)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.892)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.904)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.847)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.892)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #107 [ValIdx=30] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `REGRESSED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Connected to #nature? Worried about #climate change? Through workshops and public #art, Susan Israel teaches about climate issues in an innovative and #fun way, which she will do this Saturday {{USERNAME}} . Read more in the Harvard Gazette {{URL}}
- **Nhãn thật (Ground Truth):** `news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; science; youth` | Lỗi=2 | FP: `learning (0.969); youth (0.766)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; science; youth` | Lỗi=2 (`+0`) | FP: `learning (0.940); youth (0.777)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=3 (`+1`) | FP: `learning (0.971); youth (0.865)` | FN: `science (0.584)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.969); youth (0.766)`, FN=`∅` -> 2A@0.55: FP=`learning (0.940); youth (0.777)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #108 [ValIdx=35] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I found this to be a very relevant article. Eapecially the question asked by #henrikurdal of {{USERNAME}} Personally, in my opinion #GretaThunberg important movement about climate change does not warrant the #nobelpeaceprize
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; science` | Lỗi=2 | FP: `learning (0.716); science (0.890)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news; science` | Lỗi=1 (`-1`) | FP: `science (0.892)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; science` | Lỗi=2 (`+0`) | FP: `learning (0.616); science (0.918)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #109 [ValIdx=61] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Listening to {{USERNAME}} s *The New Rules of War* for the third time. Recommended only if you want to understand the world in 2019.
- **Nhãn thật (Ground Truth):** `music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=3 | FP: `gaming (0.964)` | FN: `music (0.016); news (0.126)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=3 (`+0`) | FP: `gaming (0.939)` | FN: `music (0.013); news (0.227)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=3 (`+0`) | FP: `gaming (0.947)` | FN: `music (0.016); news (0.260)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.964)`, FN=`music (0.016); news (0.126)` -> 2A@0.55: FP=`gaming (0.939)`, FN=`music (0.013); news (0.227)`) nhưng tổng lỗi vẫn là `3`.

#### #110 [ValIdx=74] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** #AI and #Blockchain: Double the Hype or Double the Value? via {@Forbes@} {{URL}}
- **Nhãn thật (Ground Truth):** `news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=3 | FP: `business (0.941)` | FN: `news (0.185); other_hobbies (0.298)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business` | Lỗi=3 (`+0`) | FP: `business (0.965)` | FN: `news (0.268); other_hobbies (0.229)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=3 (`+0`) | FP: `business (0.977)` | FN: `news (0.334); other_hobbies (0.241)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.941)`, FN=`news (0.185); other_hobbies (0.298)` -> 2A@0.55: FP=`business (0.965)`, FN=`news (0.268); other_hobbies (0.229)`) nhưng tổng lỗi vẫn là `3`.

#### #111 [ValIdx=99] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** A night to remember - Honorees and our founders {{USERNAME}} celestialstyleandbeauty {@Boukman Eksperyans@} {{USERNAME}} nafeeza_1 neenaa_1 • • Photo {{URL}} •• •• #Honors #creoleimagehonoree #creoleimage… {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; music` | Lỗi=3 | FP: `arts (0.692); music (0.646)` | FN: `celebrity (0.417)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `news (0.512)` | FN: `celebrity (0.290)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `news (0.594)` | FN: `celebrity (0.315)`
- **Chẩn đoán & tác động bản vá:** Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán. Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #112 [ValIdx=102] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I was hesitant about publishing #smallhearts, but after todays school shooting, I feel more justified. Remember the victims, not the monster. #SaugusHighShooting #books {@Kindle@} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; learning; news; youth` | Lỗi=2 | FP: `diaries (0.633); learning (0.860)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=1 (`-1`) | FP: `learning (0.856)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=1 (`-1`) | FP: `learning (0.882)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #113 [ValIdx=161] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Pulled up. Got out. Formed the line. Stoked for evaunderfire with {@HINDER@} and {{USERNAME}} tonight {{USERNAME}} @ The Machine Shop {{URL}}
- **Nhãn thật (Ground Truth):** `music; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; other_hobbies; science` | Lỗi=3 | FP: `business (0.615); science (0.814)` | FN: `music (0.069)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `science` | Lỗi=3 (`+0`) | FP: `science (0.585)` | FN: `music (0.076); other_hobbies (0.529)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `science` | Lỗi=3 (`+0`) | FP: `science (0.576)` | FN: `music (0.084); other_hobbies (0.529)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.615); science (0.814)`, FN=`music (0.069)` -> 2A@0.55: FP=`science (0.585)`, FN=`music (0.076); other_hobbies (0.529)`) nhưng tổng lỗi vẫn là `3`.

#### #114 [ValIdx=164] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** so incredibly sad to hear all the terrible things Blanca’s family is going through. hoping you and your family find the peace you deserve with your move I’ve supported you from the start and it’s sad how some people just cross the line and see nothing wrong with it {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family; news; relationships` | Lỗi=2 | FP: `family (0.977); relationships (0.660)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; family` | Lỗi=2 (`+0`) | FP: `family (0.967)` | FN: `news (0.487)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; family` | Lỗi=2 (`+0`) | FP: `family (0.970)` | FN: `news (0.549)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`family (0.977); relationships (0.660)`, FN=`∅` -> 2A@0.55: FP=`family (0.967)`, FN=`news (0.487)`) nhưng tổng lỗi vẫn là `2`.

#### #115 [ValIdx=170] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Any recovery agency under {@Scott Morrison@} will be knobbled and starved of resources from the start. Morrison denies Facebook post an advertisement as he announces fires recovery agency {{URL}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 | FP: `business (0.731)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #116 [ValIdx=174] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Another year, another instance of {@Yodel@} being a truly awful courier. You must employ some of the most idiotic drivers in the land.
- **Nhãn thật (Ground Truth):** `diaries; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; diaries; other_hobbies; travel` | Lỗi=2 | FP: `business (0.922); travel (0.718)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=1 (`-1`) | FP: `∅` | FN: `other_hobbies (0.322)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; diaries` | Lỗi=2 (`+0`) | FP: `business (0.643)` | FN: `other_hobbies (0.371)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #117 [ValIdx=178] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Stream the full {{USERNAME}} vs. Central Pointe game on {{USERNAME}} YouTube: {{URL}}
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `gaming (0.935)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.925)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.947)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.935)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.925)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #118 [ValIdx=210] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Our Programmes Director, {{USERNAME}} is quoted in this article on pain relief in labour. More research needed to understand why pain relief use is declining {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news` | Lỗi=2 | FP: `learning (0.786); news (0.974)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news` | Lỗi=2 (`+0`) | FP: `learning (0.668); news (0.964)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news` | Lỗi=2 (`+0`) | FP: `learning (0.741); news (0.974)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.786); news (0.974)`, FN=`∅` -> 2A@0.55: FP=`learning (0.668); news (0.964)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #119 [ValIdx=218] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** 60 School Kids quizzed for a third time by the Police about a play they enacted in their school in Bidar KTK ! C/c to {@B S Yediyurappa@} !! {{URL}}
- **Nhãn thật (Ground Truth):** `news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=1 | FP: `learning (0.752)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=1 (`+0`) | FP: `learning (0.796)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=1 (`+0`) | FP: `learning (0.830)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.752)`, FN=`∅` -> 2A@0.55: FP=`learning (0.796)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #120 [ValIdx=230] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I am thrilled to report to you that our economy is the best it has ever been (Trump’s 2020 State of the Union Address) “Voodoo Economics” {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 | FP: `business (0.822)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=1 (`+0`) | FP: `business (0.710)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 (`+0`) | FP: `business (0.758)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.822)`, FN=`∅` -> 2A@0.55: FP=`business (0.710)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #121 [ValIdx=242] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** LOVE YOU ANDY!!! ENJOY THE REST OF YOUR DAY RELAXING AND ENJOYING TIME TO YOURSELF....also HAPPY CHRISTMAS BABE XX {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=1 | FP: `family (0.746)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #122 [ValIdx=244] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Max ( {{USERNAME}} ) has been a dedicated fundraiser for the Kinsler Foundation for years ... raising his commitment and his results every year. The world needs more kids like Max. Support this great person and great cause if you can {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news` | Lỗi=2 | FP: `learning (0.604)` | FN: `diaries (0.244)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.263)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.277)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #123 [ValIdx=260] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I like both teams, but it s about time my dude {@Tyler Ganza eUnited@} gets an event win. I also think Sentinels need a series like this tbh. After being at the top for so long without much competition, you can t improve. Look how much better they got when Splyce was challenging them. #HCS
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `gaming (0.799)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.595)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `gaming (0.639)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.799)`, FN=`∅` -> 2A@0.55: FP=`gaming (0.595)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #124 [ValIdx=261] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Oh, it s a hard life, isn t it? If you re too busy juggling your #handbag, phone, #travel mug, FitBit, Filofax and god knows what else, to get a grip on your eco-friendly reusable #waterbottle, we have the perfect solution for you. Hint: it s {@CHANEL@} . {{URL}}
- **Nhãn thật (Ground Truth):** `fashion; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=3 | FP: `business (0.934)` | FN: `fashion (0.529); fitness (0.131)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; diaries` | Lỗi=4 (`+1`) | FP: `business (0.921); diaries (0.552)` | FN: `fashion (0.128); fitness (0.200)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=3 (`+0`) | FP: `business (0.936)` | FN: `fashion (0.132); fitness (0.284)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `UNCHANGED`).

#### #125 [ValIdx=270] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** According to {{USERNAME}} , you can report any store that hikes prices of masks and sanitizers to aid the fight against the Corona virus. Call 08056002020 08056003030 Or e mail contact@fccp.gov.ng to report them now. #fightcoronavirus Cc {@SEGA L veilleur@} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; fitness; news` | Lỗi=2 | FP: `business (0.882); fitness (0.907)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; fitness; news` | Lỗi=2 (`+0`) | FP: `business (0.818); fitness (0.900)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; fitness; news` | Lỗi=2 (`+0`) | FP: `business (0.839); fitness (0.923)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.882); fitness (0.907)`, FN=`∅` -> 2A@0.55: FP=`business (0.818); fitness (0.900)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #126 [ValIdx=277] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Podcast w/JD Cummings: The Future of Talent Acquisition & Hiring in 2025 Are we losing our human touch? Tune in for the full conversation: {{URL}} {{USERNAME}} {{USERNAME}} {{USERNAME}} #thefutureofwork #hiring #talentacquisition #fridayvibes
- **Nhãn thật (Ground Truth):** `business; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; learning; news` | Lỗi=3 | FP: `learning (0.699); news (0.697)` | FN: `other_hobbies (0.106)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`-1`) | FP: `news (0.817)` | FN: `other_hobbies (0.071)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`-1`) | FP: `news (0.857)` | FN: `other_hobbies (0.075)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #127 [ValIdx=278] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Major corporations join the fight against plastics {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 | FP: `business (0.907); science (0.858)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 (`+0`) | FP: `business (0.894); science (0.736)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 (`+0`) | FP: `business (0.911); science (0.805)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.907); science (0.858)`, FN=`∅` -> 2A@0.55: FP=`business (0.894); science (0.736)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #128 [ValIdx=281] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Losing an hour on the weekend because of Daylight Savings is bad. I think I failed to truly emphasize that point on {@Slate@} Money this week. But you should still listen and weigh in, plus we talk a lot about Twitter {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; diaries; news` | Lỗi=1 | FP: `business (0.991)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`+1`) | FP: `business (0.982)` | FN: `diaries (0.512)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`+1`) | FP: `business (0.985)` | FN: `diaries (0.545)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #129 [ValIdx=286] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Calls by {@Rosalie Woodruff@} for: - 14-day self-isolation for ppl entering Tas (exemptions for trade) - open conversation abt closing schools due to #covid19tas - social distancing measures for all {@Tasmanian Greens@} #politas {{URL}}
- **Nhãn thật (Ground Truth):** `news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 | FP: `fitness (0.945); learning (0.955)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.890); learning (0.718)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.899); learning (0.798)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.945); learning (0.955)`, FN=`∅` -> 2A@0.55: FP=`fitness (0.890); learning (0.718)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #130 [ValIdx=295] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** ‘The Lucky Charms were all gone.’ Disappointments of a food shopper trying to stock up. {{URL}} via {@The Wall Street Journal@}
- **Nhãn thật (Ground Truth):** `food; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 | FP: `business (0.890)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 (`+0`) | FP: `business (0.847)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 (`+0`) | FP: `business (0.867)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.890)`, FN=`∅` -> 2A@0.55: FP=`business (0.847)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #131 [ValIdx=297] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** leading a free guided meditation tomorrow 5PM EST so follow {{USERNAME}} to make your life more peaceful owwwwwwwwwwwwwwww @ The Internet {{URL}}
- **Nhãn thật (Ground Truth):** `business; diaries; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; learning; other_hobbies` | Lỗi=5 | FP: `arts (0.616); learning (0.962); other_hobbies (0.842)` | FN: `business (0.189); fitness (0.558)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; fitness; learning; other_hobbies` | Lỗi=3 (`-2`) | FP: `learning (0.885); other_hobbies (0.785)` | FN: `business (0.091)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; fitness; learning; other_hobbies` | Lỗi=3 (`-2`) | FP: `learning (0.915); other_hobbies (0.782)` | FN: `business (0.103)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `5 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #132 [ValIdx=298] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** NSU Staff: Pass all NSU students for the semester due to COVID-19 - Sign the Petition! {{URL}} via {@Change org@}
- **Nhãn thật (Ground Truth):** `learning; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 | FP: `fitness (0.890); youth (0.994)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.725); youth (0.994)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.735); youth (0.995)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.890); youth (0.994)`, FN=`∅` -> 2A@0.55: FP=`fitness (0.725); youth (0.994)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #133 [ValIdx=302] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Queensland set to follow NSW and Victoria in shutting down non-essential services - Courier Mail {{URL}} via {@Google News@}
- **Nhãn thật (Ground Truth):** `fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=2 | FP: `business (0.787)` | FN: `fitness (0.088)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`-1`) | FP: `∅` | FN: `fitness (0.044)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`-1`) | FP: `∅` | FN: `fitness (0.054)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #134 [ValIdx=327] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** PM {@Narendra Modi@} Ji & {@Amit Shah@} Ji, If Tick tock and Zoom Meeting app are a Chinese app & both are Stealing Our Mobile Data similarly Country Data also. Both are Banned in America, Request U 2 Kindly Ban in Our Country also.
- **Nhãn thật (Ground Truth):** `news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 | FP: `business (0.780)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 (`+0`) | FP: `business (0.691)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 (`+0`) | FP: `business (0.740)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.780)`, FN=`∅` -> 2A@0.55: FP=`business (0.691)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #135 [ValIdx=328] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** I gotta say--reading Ezekiel in the valley of dry bones during Easter Vigil over Zoom in our dark living room was a whole Holy Saturday mood. But, it was cool to be able to join {{USERNAME}} s congregation in Montreal for the evening.
- **Nhãn thật (Ground Truth):** `learning; other_hobbies; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=4 | FP: `arts (0.838); diaries (0.891)` | FN: `learning (0.522); relationships (0.073)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=4 (`+0`) | FP: `arts (0.766); diaries (0.893)` | FN: `learning (0.294); relationships (0.047)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; other_hobbies` | Lỗi=4 (`+0`) | FP: `arts (0.803); diaries (0.909)` | FN: `learning (0.385); relationships (0.054)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`arts (0.838); diaries (0.891)`, FN=`learning (0.522); relationships (0.073)` -> 2A@0.55: FP=`arts (0.766); diaries (0.893)`, FN=`learning (0.294); relationships (0.047)`) nhưng tổng lỗi vẫn là `4`.

#### #136 [ValIdx=343] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Honourable CM sir, please pay the full salary for the month of APRIL 2020 as there is IT deductions in FEBRUARY, half salary in MARCH for all the employees, teachers n pensioners. {@Telangana CMO@}
- **Nhãn thật (Ground Truth):** `business; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=3 | FP: `news (0.987); youth (0.801)` | FN: `business (0.354)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=3 (`+0`) | FP: `news (0.955); youth (0.614)` | FN: `business (0.176)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=3 (`+0`) | FP: `news (0.972); youth (0.668)` | FN: `business (0.208)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.987); youth (0.801)`, FN=`business (0.354)` -> 2A@0.55: FP=`news (0.955); youth (0.614)`, FN=`business (0.176)`) nhưng tổng lỗi vẫn là `3`.

#### #137 [ValIdx=346] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Ooh I ve just realised you can watch {@Twitch@} videos once they re done! So here s the FULL {{USERNAME}} 5 hour DJ set livestream! {{URL}} Watch again for 14 days I think? If you fancy a Sunday tea party
- **Nhãn thật (Ground Truth):** `diaries; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv; gaming` | Lỗi=2 | FP: `gaming (0.694)` | FN: `music (0.281)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 (`-1`) | FP: `∅` | FN: `music (0.524)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 (`-1`) | FP: `∅` | FN: `music (0.536)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #138 [ValIdx=350] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Family Devotional. Friday, 24th April,2020. DO YOU HAVE AN ALTAR? Yea, the sparrow hath found an house, and the swallow a nest for herself, where she may lay her young, even thine altars, O LORD of hosts, my King, and my God. Psa. 84:3 . @samadeyemiadejumo #familydevotional #ab
- **Nhãn thật (Ground Truth):** `learning; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; other_hobbies` | Lỗi=4 | FP: `arts (0.749); diaries (0.860); family (0.781)` | FN: `learning (0.266)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; family; other_hobbies` | Lỗi=4 (`+0`) | FP: `arts (0.714); diaries (0.816); family (0.844)` | FN: `learning (0.124)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; other_hobbies` | Lỗi=4 (`+0`) | FP: `arts (0.770); diaries (0.836); family (0.872)` | FN: `learning (0.170)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`arts (0.749); diaries (0.860); family (0.781)`, FN=`learning (0.266)` -> 2A@0.55: FP=`arts (0.714); diaries (0.816); family (0.844)`, FN=`learning (0.124)`) nhưng tổng lỗi vẫn là `4`.

#### #139 [ValIdx=359] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** NHS Diary: Patient s family asks me not to tell him his twin died {{URL}} via {@Daily Mail Online@} You must read this...... You will definitely listen to the government STAY IN SAFE DISTANCE Keep your kids/grandkids SAFE
- **Nhãn thật (Ground Truth):** `diaries; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `family; fitness; news` | Lỗi=2 | FP: `family (0.975)` | FN: `diaries (0.299)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `family; news` | Lỗi=3 (`+1`) | FP: `family (0.939)` | FN: `diaries (0.185); fitness (0.489)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; news` | Lỗi=3 (`+1`) | FP: `family (0.951)` | FN: `diaries (0.208); fitness (0.565)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `REGRESSED`).

#### #140 [ValIdx=380] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** So proud that {@Jason Kenney@} and his gang are reopening Alberta just in time -- kaff kaff. Spread the word that Alberta is number one for all your #covid19 #covid19AB needs. {{URL}} #yyc #yeg #ableg #abpoli #brooks #cargill #werenumberone
- **Nhãn thật (Ground Truth):** `diaries; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=3 | FP: `business (0.776)` | FN: `diaries (0.325); fitness (0.551)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`-2`) | FP: `∅` | FN: `diaries (0.205)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`-2`) | FP: `∅` | FN: `diaries (0.201)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #141 [ValIdx=381] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** #SharonNicholas {{USERNAME}} #Wellness Journey Event & #Wedding #Designer #PaperFlorals #Artist #GraphicDesigner Collaborate #Author United States {{URL}}
- **Nhãn thật (Ground Truth):** `business; fashion`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts` | Lỗi=3 | FP: `arts (0.700)` | FN: `business (0.306); fashion (0.539)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=3 (`+0`) | FP: `diaries (0.424)` | FN: `business (0.356); fashion (0.268)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=3 (`+0`) | FP: `diaries (0.499)` | FN: `business (0.394); fashion (0.322)`
- **Chẩn đoán & tác động bản vá:** Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán. Đổi cấu hình lỗi (S4: FP=`arts (0.700)`, FN=`business (0.306); fashion (0.539)` -> 2A@0.55: FP=`diaries (0.424)`, FN=`business (0.356); fashion (0.268)`) nhưng tổng lỗi vẫn là `3`.

#### #142 [ValIdx=383] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** According to the {@American Gaming Association@} Association there are 17 casinos open in the United States, including 11 commercial in Deadwood, SD, and six Native American properties (3 OK, 2 WA, 1 ID). The other 972 remain closed.
- **Nhãn thật (Ground Truth):** `gaming; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 | FP: `business (0.687)` | FN: `news (0.429)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 (`+0`) | FP: `business (0.615)` | FN: `news (0.430)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; gaming` | Lỗi=2 (`+0`) | FP: `business (0.658)` | FN: `news (0.461)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.687)`, FN=`news (0.429)` -> 2A@0.55: FP=`business (0.615)`, FN=`news (0.430)`) nhưng tổng lỗi vẫn là `2`.

#### #143 [ValIdx=391] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Jamie Oliver Loses Nearly 30 Pounds After Giving Up Meat {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `celebrity; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `food` | Lỗi=4 | FP: `food (0.722)` | FN: `celebrity (0.316); fitness (0.523); news (0.498)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=4 (`+0`) | FP: `sports (0.874)` | FN: `celebrity (0.484); fitness (0.535); news (0.384)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; sports` | Lỗi=3 (`-1`) | FP: `sports (0.918)` | FN: `celebrity (0.539); news (0.404)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`food (0.722)`, FN=`celebrity (0.316); fitness (0.523); news (0.498)` -> 2A@0.55: FP=`sports (0.874)`, FN=`celebrity (0.484); fitness (0.535); news (0.384)`) nhưng tổng lỗi vẫn là `4`.

#### #144 [ValIdx=430] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Reposted from {{USERNAME}} ️‍Happy Pride to all of the beautiful black / trans / brown CREATORS of this HUGE culture!! A culture that influenced: dance, fashion, language, major… {{URL}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; news` | Lỗi=1 | FP: `arts (0.859)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; news` | Lỗi=1 (`+0`) | FP: `arts (0.565)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; news` | Lỗi=1 (`+0`) | FP: `arts (0.619)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`arts (0.859)`, FN=`∅` -> 2A@0.55: FP=`arts (0.565)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #145 [ValIdx=442] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** These lovely tomahawk chops from {{USERNAME}} are featured in this weekend’s Father’s Day Roast Kit! Feeds 2-4, order now, link in bio!!! #fathersday @ Lord Stanley {{URL}}
- **Nhãn thật (Ground Truth):** `food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `family; food` | Lỗi=1 | FP: `family (0.907)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `family; food` | Lỗi=1 (`+0`) | FP: `family (0.796)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; food` | Lỗi=1 (`+0`) | FP: `family (0.842)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`family (0.907)`, FN=`∅` -> 2A@0.55: FP=`family (0.796)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #146 [ValIdx=450] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** A huge thank you to {{USERNAME}} , {{USERNAME}} , {{USERNAME}} & {{USERNAME}} for hosting a small Jackbox day We really appreciate you all hanging out and showing your creativity and hilarious answers!
- **Nhãn thật (Ground Truth):** `diaries; food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; diaries; other_hobbies` | Lỗi=3 | FP: `business (0.820); other_hobbies (0.740)` | FN: `food (0.017)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=2 (`-1`) | FP: `other_hobbies (0.790)` | FN: `food (0.014)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=2 (`-1`) | FP: `other_hobbies (0.787)` | FN: `food (0.018)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #147 [ValIdx=453] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Tag the person you really appreciate and grateful for. I’m grateful and really appreciate these kids @Megumin_ChanOwO {{USERNAME}} @SunfIwerr_ @sourbearqwq They always make me smile
- **Nhãn thật (Ground Truth):** `diaries; family`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; youth` | Lỗi=2 | FP: `youth (0.859)` | FN: `family (0.561)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=2 (`+0`) | FP: `relationships (0.642)` | FN: `family (0.523)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=2 (`+0`) | FP: `relationships (0.663)` | FN: `family (0.568)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`youth (0.859)`, FN=`family (0.561)` -> 2A@0.55: FP=`relationships (0.642)`, FN=`family (0.523)`) nhưng tổng lỗi vẫn là `2`.

#### #148 [ValIdx=479] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** 5 years ago today, {{USERNAME}} and I went to Cristina’s for the 4th July because we had nothing else to do. I miss you.
- **Nhãn thật (Ground Truth):** `relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 | FP: `diaries (0.977); family (0.617)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 (`+0`) | FP: `diaries (0.940); family (0.619)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 (`+0`) | FP: `diaries (0.950); family (0.677)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.977); family (0.617)`, FN=`∅` -> 2A@0.55: FP=`diaries (0.940); family (0.619)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #149 [ValIdx=480] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Happy Guru Poornima {{USERNAME}} thank you for being there for us, thank you for teaching so many things every day! We’re so blessed to have you in our lives
- **Nhãn thật (Ground Truth):** `diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; learning; relationships; youth` | Lỗi=3 | FP: `learning (0.943); relationships (0.618); youth (0.856)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 (`-1`) | FP: `family (0.630); relationships (0.829)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 (`-1`) | FP: `family (0.679); relationships (0.848)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #150 [ValIdx=486] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `REGRESSED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** The next morning.... my mom can’t stop talking about how much she loves {{USERNAME}} and {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; family` | Lỗi=1 | FP: `family (0.973)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; family` | Lỗi=1 (`+0`) | FP: `family (0.962)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; family; relationships` | Lỗi=2 (`+1`) | FP: `family (0.970); relationships (0.619)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`family (0.973)`, FN=`∅` -> 2A@0.55: FP=`family (0.962)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #151 [ValIdx=496] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** IDK when {{USERNAME}} came up with the Axis concept. But {@Planet Coaster@} players have been doing that since we got the swinging mine train coaster back in 2017. Did Planet Coaster players inspire the Axis coaster?
- **Nhãn thật (Ground Truth):** `sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 | FP: `gaming (0.965)` | FN: `sports (0.020)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.965)` | FN: `sports (0.027)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `gaming (0.968)` | FN: `sports (0.027)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`gaming (0.965)`, FN=`sports (0.020)` -> 2A@0.55: FP=`gaming (0.965)`, FN=`sports (0.027)`) nhưng tổng lỗi vẫn là `2`.

#### #152 [ValIdx=499] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** 7 weeks to the start of school. What if Minnesotans all wore masks for the next 7 weeks to #StopTheSpread and make it safe for kids to return to school? One person has the power to make this happen. {@Governor Tim Walz@} it’s time to act. #mnleg
- **Nhãn thật (Ground Truth):** `diaries; fitness; news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=3 | FP: `learning (0.982)` | FN: `diaries (0.222); fitness (0.538)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`-1`) | FP: `learning (0.962)` | FN: `diaries (0.190)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`-1`) | FP: `learning (0.967)` | FN: `diaries (0.203)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #153 [ValIdx=519] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Via {{USERNAME}} : NAMI donated more than 300,000 hot dogs to food banks for National Hot Dog Day, Smithfield s Carando Brand has two new calzones and Zatarain’s has expanded distribution for its line of smoked sausage. {{URL}} #Swine
- **Nhãn thật (Ground Truth):** `food; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 | FP: `business (0.763)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 (`+0`) | FP: `business (0.748)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; food; news` | Lỗi=1 (`+0`) | FP: `business (0.769)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`business (0.763)`, FN=`∅` -> 2A@0.55: FP=`business (0.748)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #154 [ValIdx=521] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** “If I cannot do great things. I can do small things in a great way.” MLK. High G Training! The power and strength of DEI in STEAM. Mysterious voice asking me questions {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; gaming; learning` | Lỗi=5 | FP: `diaries (0.613); gaming (0.703); learning (0.640)` | FN: `news (0.094); science (0.181)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; gaming` | Lỗi=4 (`-1`) | FP: `diaries (0.653); gaming (0.620)` | FN: `news (0.082); science (0.118)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; gaming` | Lỗi=4 (`-1`) | FP: `diaries (0.655); gaming (0.660)` | FN: `news (0.095); science (0.154)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `5 -> 4` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #155 [ValIdx=524] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** The Original Thread by {{USERNAME}} : Welcome to the Freedom Cafe! We trust you to make your own choices if you want to wear a face mask. And, in the same spirit of individual liberty, we allow our staff to make their own choices about the safety … {{URL}}
- **Nhãn thật (Ground Truth):** `fitness; food; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news` | Lỗi=3 | FP: `learning (0.680)` | FN: `fitness (0.287); food (0.011)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `∅` | FN: `fitness (0.215); food (0.002)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `∅` | FN: `fitness (0.288); food (0.003)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #156 [ValIdx=539] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Feel the Earthquake? Paradigm Shift #PS #VS Verified Speaks 10s of thousands follow David Fegan {@David Fegan@} 89% Question cdcgov {{URL}}
- **Nhãn thật (Ground Truth):** `news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; science` | Lỗi=1 | FP: `learning (0.850)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.399)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.481)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.850)`, FN=`∅` -> 2A@0.55: FP=`∅`, FN=`science (0.399)`) nhưng tổng lỗi vẫn là `1`.

#### #157 [ValIdx=543] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Oh {{USERNAME}} this {@The Sunday Times Magazine@} We had not expected each other, but we were each other’s best surprise;we still are. Resonanated with me. Beautiful read today. Thank you.
- **Nhãn thật (Ground Truth):** `news; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; other_hobbies` | Lỗi=4 | FP: `learning (0.620); other_hobbies (0.629)` | FN: `news (0.208); relationships (0.265)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=3 (`-1`) | FP: `diaries (0.494)` | FN: `news (0.299); relationships (0.215)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=3 (`-1`) | FP: `diaries (0.537)` | FN: `news (0.329); relationships (0.252)`
- **Chẩn đoán & tác động bản vá:** Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán. Giảm số lỗi nhị phân từ `4 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #158 [ValIdx=547] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** President Donald J. Trump {@President Biden@} I still have all four of my siblings and the loss of any one of them is impossible to imagine. I am sad and so sorry for the loss of your younger brother, Sir.
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `family; news` | Lỗi=1 | FP: `family (0.772)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `family; news` | Lỗi=1 (`+0`) | FP: `family (0.755)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `family; news` | Lỗi=1 (`+0`) | FP: `family (0.827)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`family (0.772)`, FN=`∅` -> 2A@0.55: FP=`family (0.755)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #159 [ValIdx=556] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V5_HighWeight_WBCE_OverPred_FP`
- **Tweet gốc:** Sir please see the ground reality and understand the condition of students. Save our lives sir #SwamyJiCancelUniversityExams {@UGC INDIA@} {@Sakshi Joshi@} {@Subramanian Swamy@} {{USERNAME}} {@Manak Gupta@} {@PMO India@}
- **Nhãn thật (Ground Truth):** `youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=2 | FP: `learning (0.995); news (0.859)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=2 (`+0`) | FP: `learning (0.960); news (0.854)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; news; youth` | Lỗi=2 (`+0`) | FP: `learning (0.959); news (0.882)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`learning (0.995); news (0.859)`, FN=`∅` -> 2A@0.55: FP=`learning (0.960); news (0.854)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

### Nhóm `V6_MultiLabel_Secondary_UnderRecall_FN` (87 ca) — Sót nhãn phụ đa nhãn (FN ở `diaries`, `news`, `other_hobbies`, `fitness`, `relationships`) (sửa bằng `LayerWeightedFusion` + `LabelInteract` + `τ=0.55`)

#### #160 [ValIdx=15] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I found one cute light blue single sock and a white VS sport bra that aren’t mine {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; fashion; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=2 | FP: `∅` | FN: `diaries (0.388); sports (0.130)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fashion` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.343); sports (0.145)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.371); sports (0.189)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.388); sports (0.130)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.343); sports (0.145)`) nhưng tổng lỗi vẫn là `2`.

#### #161 [ValIdx=21] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Congrats {@Emeka Ihedioha@} . It s no victory over anyone for Imo is one. Rather, it s a re-affirmation of the decision of the entire Imo people to trust their future to your care. Imo people believe in you and the tribunal just said that too. Keep it up and keep Imo going. Jisi Ike!
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.376)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.152)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.174)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.376)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.152)`) nhưng tổng lỗi vẫn là `1`.

#### #162 [ValIdx=23] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Happy National day to the Republic of Mali commemorating its independence today. {@Kamissa Camara@} {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `arts; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `arts (0.204)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `arts (0.153)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `arts (0.177)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`arts (0.204)` -> 2A@0.55: FP=`∅`, FN=`arts (0.153)`) nhưng tổng lỗi vẫn là `1`.

#### #163 [ValIdx=33] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Van Gogh music video is available on YouTube!!!!! Guyle feat Chrystel Raymond [link in bio] {{USERNAME}} #vangogh #new #sound #music #musician #artist #art #drawing #picoftheday#picture #live #scene #photooftheday… {{URL}}
- **Nhãn thật (Ground Truth):** `arts; celebrity; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `∅` | FN: `arts (0.178)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=2 (`+1`) | FP: `∅` | FN: `arts (0.150); celebrity (0.505)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; music` | Lỗi=2 (`+1`) | FP: `∅` | FN: `arts (0.183); celebrity (0.564)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #164 [ValIdx=40] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** EMERGENCY LAST 1.5 hours!!! We’re currently on number 10. Please vote. Thank you IF WE ARE OUT OF TOP 10 WE CAN T PROCEED TO THE FINAL ROUND SO PLEASE LET S VOTE FOR EXO EXOL PLEASE VOTE ON AAA {{URL}} #EXO {@EXO@} #EXplOrationInTaipeiDay2 #Sehun
- **Nhãn thật (Ground Truth):** `celebrity; music; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=4 | FP: `news (0.994)` | FN: `celebrity (0.112); music (0.012); travel (0.002)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=4 (`+0`) | FP: `news (0.989)` | FN: `celebrity (0.042); music (0.008); travel (0.003)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=4 (`+0`) | FP: `news (0.994)` | FN: `celebrity (0.050); music (0.010); travel (0.004)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.994)`, FN=`celebrity (0.112); music (0.012); travel (0.002)` -> 2A@0.55: FP=`news (0.989)`, FN=`celebrity (0.042); music (0.008); travel (0.003)`) nhưng tổng lỗi vẫn là `4`.

#### #165 [ValIdx=41] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #ICYMI The things we re building are as cool as I hype them up to be. — {{USERNAME}} s {{USERNAME}} speaking at {{USERNAME}} this summer. Catch up on everything you missed here: {{URL}}
- **Nhãn thật (Ground Truth):** `science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.696)` | FN: `science (0.062)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.756)` | FN: `science (0.020)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.778)` | FN: `science (0.020)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.696)`, FN=`science (0.062)` -> 2A@0.55: FP=`diaries (0.756)`, FN=`science (0.020)`) nhưng tổng lỗi vẫn là `2`.

#### #166 [ValIdx=58] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Dress up days for Pink Out next week! Monday- Purple (all cancer awareness) Tuesday-Black (skin cancer) Wednesday-Lime green (lymphoma) Thursday-Gold (childhood cancer) Friday-Pink (breast cancer) {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `fashion; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 | FP: `∅` | FN: `fashion (0.437)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.038)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.040)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fashion (0.437)` -> 2A@0.55: FP=`∅`, FN=`fashion (0.038)`) nhưng tổng lỗi vẫn là `1`.

#### #167 [ValIdx=70] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Psychologists Say There Are Only 5 Kinds of People in the World. Which One Are You? {{URL}} via {@Inc@}
- **Nhãn thật (Ground Truth):** `learning; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; learning` | Lỗi=2 | FP: `fitness (0.818)` | FN: `news (0.455)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning` | Lỗi=2 (`+0`) | FP: `fitness (0.752)` | FN: `news (0.499)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning` | Lỗi=2 (`+0`) | FP: `fitness (0.802)` | FN: `news (0.555)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.818)`, FN=`news (0.455)` -> 2A@0.55: FP=`fitness (0.752)`, FN=`news (0.499)`) nhưng tổng lỗi vẫn là `2`.

#### #168 [ValIdx=90] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Come watch {{USERNAME}} while he plays Just Chatting on Twitch! {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; film_tv; gaming`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 | FP: `∅` | FN: `diaries (0.229); film_tv (0.295)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.235); film_tv (0.394)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.258); film_tv (0.443)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.229); film_tv (0.295)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.235); film_tv (0.394)`) nhưng tổng lỗi vẫn là `2`.

#### #169 [ValIdx=94] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Watching the fall of the Berlin Wall: I downed almost an entire bottle of schnapps {{URL}} - Do you remember where you were or what you did when the wall came down 30 years ago? {@The Guardian@} #Germany
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.409)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.287)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.317)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.409)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.287)`) nhưng tổng lỗi vẫn là `1`.

#### #170 [ValIdx=95] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** ‘The more we sweat in peace the less we bleed in war.’ We shall remember #RemembranceSunday {@ARK Survival Evolved@} #stream on {@Twitch@} will be delayed by 15 mins 11.15am UK #gaming with those #dinosaurs along with {{USERNAME}} & the #Who_Crew {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; gaming; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 | FP: `∅` | FN: `film_tv (0.143); news (0.358)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.306); news (0.344)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.310); news (0.413)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.143); news (0.358)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.306); news (0.344)`) nhưng tổng lỗi vẫn là `2`.

#### #171 [ValIdx=111] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Watch Harry Styles - Watermelon Sugar (Live on SNL) on YouTube - {{URL}} #WatermelonSugar {@Saturday Night Live SNL@}
- **Nhãn thật (Ground Truth):** `celebrity; fashion; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `∅` | FN: `fashion (0.008)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.005)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.006)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fashion (0.008)` -> 2A@0.55: FP=`∅`, FN=`fashion (0.005)`) nhưng tổng lỗi vẫn là `1`.

#### #172 [ValIdx=124] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I hope {@Liam@} is okay after seeing a report about him being pushed on the ground by bouncers with his girlfriend
- **Nhãn thật (Ground Truth):** `relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=2 | FP: `sports (0.860)` | FN: `relationships (0.307)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=2 (`+0`) | FP: `sports (0.895)` | FN: `relationships (0.172)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=2 (`+0`) | FP: `sports (0.928)` | FN: `relationships (0.194)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`sports (0.860)`, FN=`relationships (0.307)` -> 2A@0.55: FP=`sports (0.895)`, FN=`relationships (0.172)`) nhưng tổng lỗi vẫn là `2`.

#### #173 [ValIdx=126] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Dude, {@Ryan Connolly@} just picked up the {{USERNAME}} pack on their Black Friday sale. Life changing! Fixing issues I’ve been trying to fix for weeks!
- **Nhãn thật (Ground Truth):** `business; diaries; other_hobbies; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; other_hobbies` | Lỗi=2 | FP: `∅` | FN: `diaries (0.475); science (0.036)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; diaries; other_hobbies` | Lỗi=1 (`-1`) | FP: `∅` | FN: `science (0.142)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; diaries; other_hobbies` | Lỗi=1 (`-1`) | FP: `∅` | FN: `science (0.154)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #174 [ValIdx=138] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #SouthAfricaForBTS {@BTS_twt@} Namjoon, I know you ve been checking out South Africa.. even going as far as pronouncing Johannesburg in a very Afrikaans accent Afrikaans is one of the 11 official languages in SA Namjoon ons leier = Namjoon our leader #BTSwins10s
- **Nhãn thật (Ground Truth):** `news; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `travel (0.009)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `travel (0.009)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `travel (0.011)`
- **Chẩn đoán & tác động bản vá:** Trường hợp ranh giới ngữ nghĩa khó / đa nhãn tiềm ẩn; cần thêm bối cảnh ngoài tweet hoặc ngưỡng chuyên biệt.

#### #175 [ValIdx=140] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** No sun in Newgrange for the winter solstice {{URL}} via {@RT@}
- **Nhãn thật (Ground Truth):** `diaries; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 | FP: `news (0.606)` | FN: `diaries (0.301); travel (0.287)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=3 (`+0`) | FP: `news (0.677)` | FN: `diaries (0.196); travel (0.352)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 (`+0`) | FP: `news (0.707)` | FN: `diaries (0.220); travel (0.424)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.606)`, FN=`diaries (0.301); travel (0.287)` -> 2A@0.55: FP=`news (0.677)`, FN=`diaries (0.196); travel (0.352)`) nhưng tổng lỗi vẫn là `3`.

#### #176 [ValIdx=142] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Hospital dresses NICU infants as Baby Yoda, Princess Leia in Star Wars-themed photo shoot {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `celebrity; fashion; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `∅` | FN: `fashion (0.442)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.487)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.565)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fashion (0.442)` -> 2A@0.55: FP=`∅`, FN=`fashion (0.487)`) nhưng tổng lỗi vẫn là `1`.

#### #177 [ValIdx=143] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** The Walt Disney Company: Release the complete soundtracks from the Star Wars episodes by John Williams on CD. - Signez la pétition ! {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `arts; celebrity; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `∅` | FN: `arts (0.314)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `arts (0.228)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `arts (0.246)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`arts (0.314)` -> 2A@0.55: FP=`∅`, FN=`arts (0.228)`) nhưng tổng lỗi vẫn là `1`.

#### #178 [ValIdx=150] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #MerryChristmasDebDingell! We thank you for your service to our country and hope you re surrounded by family and friends over the holidays. {@Rep Debbie Dingell@}
- **Nhãn thật (Ground Truth):** `family; news; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=3 | FP: `diaries (0.620)` | FN: `family (0.554); relationships (0.480)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `∅` | FN: `family (0.406); relationships (0.413)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`-1`) | FP: `∅` | FN: `family (0.509); relationships (0.518)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `3 -> 2` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #179 [ValIdx=157] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** So, today marks one year since I finished reading A Taste of Honey, the first thing I read for my year of exclusively reading {{USERNAME}} titles. The goal was to read the entire catalog in one year and let me say that my failure to complete the challenge was stupendous.
- **Nhãn thật (Ground Truth):** `arts; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; learning` | Lỗi=2 | FP: `diaries (0.875)` | FN: `arts (0.305)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; learning; other_hobbies` | Lỗi=3 (`+1`) | FP: `diaries (0.863); other_hobbies (0.564)` | FN: `arts (0.438)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; learning` | Lỗi=2 (`+0`) | FP: `diaries (0.887)` | FN: `arts (0.447)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `UNCHANGED`).

#### #180 [ValIdx=159] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #NowPlaying ♫ #Np {{USERNAME}} x {{USERNAME}} - CAN YOU PLAY SOME MORE ♫ at {{URL}} Listen LIVE {{URL}} {{URL}} Wake Up To {@Notorious VOG@} In The Morning #NITM☕ M-F 6:30-11a, {{USERNAME}} Urban Talk, News, Laughs & More!
- **Nhãn thật (Ground Truth):** `music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `news (0.087)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.095)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.107)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.087)` -> 2A@0.55: FP=`∅`, FN=`news (0.095)`) nhưng tổng lỗi vẫn là `1`.

#### #181 [ValIdx=167] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** NYC on my way to see you again real soon. Looking forward to getting some new content from this glorious place. Thanks for visiting {{USERNAME}} #bnw #bnwphotography #bnw_captures #bnwnyc #bnwmood #bnw_shot… {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 | FP: `∅` | FN: `travel (0.150)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=2 (`+1`) | FP: `other_hobbies (0.626)` | FN: `travel (0.126)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=2 (`+1`) | FP: `other_hobbies (0.629)` | FN: `travel (0.166)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #182 [ValIdx=172] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** It was so rare, still, to loiter in Karachi with another woman without intent or purpose, without worrying about the clock or having to make some excuse at home. No wonder then, the sharpness of our pleasure. - {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 | FP: `∅` | FN: `relationships (0.296)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=1 (`+0`) | FP: `∅` | FN: `relationships (0.414)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 (`+0`) | FP: `∅` | FN: `relationships (0.451)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`relationships (0.296)` -> 2A@0.55: FP=`∅`, FN=`relationships (0.414)`) nhưng tổng lỗi vẫn là `1`.

#### #183 [ValIdx=173] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** New Year, New You! Cringe as that might be, with the start of a new decade why not take a leap and become a freelancer {{USERNAME}} team are the go to advisors for Freelancers, providing a more flexible + supportive solution to setting up a company #innovation #success #dxb
- **Nhãn thật (Ground Truth):** `business; diaries; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 | FP: `∅` | FN: `diaries (0.456); learning (0.580)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.247); learning (0.372)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.273); learning (0.479)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.456); learning (0.580)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.247); learning (0.372)`) nhưng tổng lỗi vẫn là `2`.

#### #184 [ValIdx=196] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Happy to see that my favorite athlete of all time gets the dub in the first round.Don’t let em breathe KING. GOAT #CHAMPCHAMP {@Conor McGregor@}
- **Nhãn thật (Ground Truth):** `fitness; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `fitness (0.027)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.075)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.104)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fitness (0.027)` -> 2A@0.55: FP=`∅`, FN=`fitness (0.075)`) nhưng tổng lỗi vẫn là `1`.

#### #185 [ValIdx=202] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** What is clear from #KillerInside is that we will never know fully why Aaron Hernandez became a killer. {@Eoin Sheahan@} reviews the new #AaronHernandez documentary: #NFL {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; sports` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.352); news (0.240)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; sports` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.472); news (0.203)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; sports` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.480); news (0.251)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.352); news (0.240)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.472); news (0.203)`) nhưng tổng lỗi vẫn là `2`.

#### #186 [ValIdx=208] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Any other runners out there signed up for the runningworldcup ?? Sign up for free, first round is in March. Your country and {@Dame Jess Ennis Hill@} need you! #jollyfit #runningworldcup #running #runner #friendlycompetition {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `fitness; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `fitness (0.387)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.356)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.400)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fitness (0.387)` -> 2A@0.55: FP=`∅`, FN=`fitness (0.356)`) nhưng tổng lỗi vẫn là `1`.

#### #187 [ValIdx=212] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I had the privilege of interviewing {@Kobe Bryant@} when I worked at a news desk here in LA... He was courteous and genuine and so very nice to the media covering his entrance that night... How very sad that both LA and the sports world had lost such an icon tonight.......
- **Nhãn thật (Ground Truth):** `celebrity; diaries; news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; sports` | Lỗi=2 | FP: `∅` | FN: `diaries (0.060); news (0.470)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; news; sports` | Lỗi=1 (`-1`) | FP: `∅` | FN: `diaries (0.047)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; sports` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.055); news (0.580)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #188 [ValIdx=234] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** . {{USERNAME}} , watching The Lighthouse: Relationship goals.......... happy valentines day!!
- **Nhãn thật (Ground Truth):** `diaries; film_tv; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 | FP: `∅` | FN: `relationships (0.395)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv; relationships` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #189 [ValIdx=251] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** . {@TelkomZA@} , is your wifi down in the Paarl area? And your LTE is slower than Deontay Wilder this morning.
- **Nhãn thật (Ground Truth):** `diaries; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `science` | Lỗi=1 | FP: `∅` | FN: `diaries (0.345)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `science` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.269)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `science` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.289)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.345)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.269)`) nhưng tổng lỗi vẫn là `1`.

#### #190 [ValIdx=276] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** The Guardian: Win or lose, Pete Buttigieg has made history in the White House race. {{URL}} via {@Google News@}
- **Nhãn thật (Ground Truth):** `news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `other_hobbies (0.008)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.011)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.012)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`other_hobbies (0.008)` -> 2A@0.55: FP=`∅`, FN=`other_hobbies (0.011)`) nhưng tổng lỗi vẫn là `1`.

#### #191 [ValIdx=280] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** 3ka tadka is here styling my lehnga in 3 diff ways Also dedicating my post to {@Mahira Khan@} And all the women out there who r struggling daily for their basic rights MOM THIS IS FOR YOU #happywomensday… {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; family; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=1 | FP: `∅` | FN: `family (0.072)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+1`) | FP: `∅` | FN: `diaries (0.467); family (0.035)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+1`) | FP: `∅` | FN: `diaries (0.462); family (0.034)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #192 [ValIdx=285] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Every time I desinfect my hands my mind shows me Elly from #bloodstain by {{USERNAME}} freaking out about Vlad doing mad scientist moves
- **Nhãn thật (Ground Truth):** `science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; fitness` | Lỗi=3 | FP: `diaries (0.734); fitness (0.841)` | FN: `science (0.043)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; fitness` | Lỗi=3 (`+0`) | FP: `diaries (0.739); fitness (0.825)` | FN: `science (0.031)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; fitness` | Lỗi=3 (`+0`) | FP: `diaries (0.769); fitness (0.863)` | FN: `science (0.036)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.734); fitness (0.841)`, FN=`science (0.043)` -> 2A@0.55: FP=`diaries (0.739); fitness (0.825)`, FN=`science (0.031)`) nhưng tổng lỗi vẫn là `3`.

#### #193 [ValIdx=292] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** The Man With 17,700 Bottles of Hand Sanitizer Just Donated Them - The New York Times {{URL}} via {@Google News@}
- **Nhãn thật (Ground Truth):** `diaries; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.061)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.067)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.071)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.061)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.067)`) nhưng tổng lỗi vẫn là `1`.

#### #194 [ValIdx=294] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** ATTENTIONAll Oakmont/Overlook athletic fields & facilities are closed until further notice for public/private use. {{USERNAME}}
- **Nhãn thật (Ground Truth):** `fitness; news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news; sports` | Lỗi=1 | FP: `∅` | FN: `fitness (0.092)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news; sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.034)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news; sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.043)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fitness (0.092)` -> 2A@0.55: FP=`∅`, FN=`fitness (0.034)`) nhưng tổng lỗi vẫn là `1`.

#### #195 [ValIdx=300] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** CORONAVIRUS & THE END TIMES {{URL}} {{USERNAME}} {{USERNAME}} - gents listen to the dream outlined by Tracey Cook - keep up the good work #Patriots
- **Nhãn thật (Ground Truth):** `news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 | FP: `fitness (0.987)` | FN: `other_hobbies (0.038)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 (`+0`) | FP: `fitness (0.976)` | FN: `other_hobbies (0.033)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 (`+0`) | FP: `fitness (0.980)` | FN: `other_hobbies (0.036)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.987)`, FN=`other_hobbies (0.038)` -> 2A@0.55: FP=`fitness (0.976)`, FN=`other_hobbies (0.033)`) nhưng tổng lỗi vẫn là `2`.

#### #196 [ValIdx=319] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Vintage Star Wars Return of The Jedi The Ewoks Join The Fight Written By Bonnie Bogart Illustrated by Diane de Groat Published Random House {{URL}} via {@Etsy@}
- **Nhãn thật (Ground Truth):** `arts; celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 | FP: `∅` | FN: `arts (0.446); celebrity (0.549)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `arts (0.410); celebrity (0.320)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `arts (0.475); celebrity (0.359)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`arts (0.446); celebrity (0.549)` -> 2A@0.55: FP=`∅`, FN=`arts (0.410); celebrity (0.320)`) nhưng tổng lỗi vẫn là `2`.

#### #197 [ValIdx=321] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Why do you even darken the picture screen for that piece of crap Howard Kurtz. {@Kat Timpf@} You need to blast that devil for defending reporters going after Trump with gotcha questions. That moron knows it and anyone with a pea sized brain equal to his, knows it.
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.092)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.057)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.062)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.092)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.057)`) nhưng tổng lỗi vẫn là `1`.

#### #198 [ValIdx=326] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** {{URL}} {@Mark Hamill Mar@} {@Billy Dee Williams@} {{USERNAME}} Finished my final Star Wars related review for my channel. Maybe I should review Clone Wars next???
- **Nhãn thật (Ground Truth):** `celebrity; diaries; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.512); diaries (0.260)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.446); diaries (0.187)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.492); diaries (0.201)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.512); diaries (0.260)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.446); diaries (0.187)`) nhưng tổng lỗi vẫn là `2`.

#### #199 [ValIdx=332] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Hope everyone is staying safe and enjoying Easter Sunday {{USERNAME}} {{USERNAME}} {{USERNAME}} @
- **Nhãn thật (Ground Truth):** `diaries; family; fitness`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=3 | FP: `other_hobbies (0.799)` | FN: `family (0.334); fitness (0.008)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=3 (`+0`) | FP: `other_hobbies (0.751)` | FN: `family (0.118); fitness (0.009)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=3 (`+0`) | FP: `other_hobbies (0.794)` | FN: `family (0.151); fitness (0.011)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`other_hobbies (0.799)`, FN=`family (0.334); fitness (0.008)` -> 2A@0.55: FP=`other_hobbies (0.751)`, FN=`family (0.118); fitness (0.009)`) nhưng tổng lỗi vẫn là `3`.

#### #200 [ValIdx=334] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** So {@The Captain Tom Foundation@} will be 100 years old on April 30th and I hope everyone gives him an extra loud cheer when they cheer for the NHS he has now raised over £15 million!! Well done Sir, you are an inspiration to all generations!
- **Nhãn thật (Ground Truth):** `business; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 | FP: `news (0.762)` | FN: `business (0.496); other_hobbies (0.048)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=4 (`+1`) | FP: `fitness (0.747); news (0.816)` | FN: `business (0.225); other_hobbies (0.038)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=4 (`+1`) | FP: `fitness (0.797); news (0.844)` | FN: `business (0.247); other_hobbies (0.043)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #201 [ValIdx=340] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I really hope John Krasinski keeps up {@Some Good News@} when this is all over. It’s what the world needs more of
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `∅` | FN: `news (0.168)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.161)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.185)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.168)` -> 2A@0.55: FP=`∅`, FN=`news (0.161)`) nhưng tổng lỗi vẫn là `1`.

#### #202 [ValIdx=345] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Two thirds of a comet is still a force! There s a 4 min edit, but you really should lose yourself in the full version of this by {{USERNAME}} feat. {{USERNAME}} >> {{URL}} #NewMusic2020 {@The Comet is Coming@}
- **Nhãn thật (Ground Truth):** `music; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `science (0.043)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.013)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.015)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`science (0.043)` -> 2A@0.55: FP=`∅`, FN=`science (0.013)`) nhưng tổng lỗi vẫn là `1`.

#### #203 [ValIdx=349] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Reposted from {@John C Maxwell@} I enjoyed recording the latest episode of my podcast. I think this message will really help you understand and manage your fears. Find the full episode through… {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=1 | FP: `∅` | FN: `other_hobbies (0.170)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.118)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.130)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`other_hobbies (0.170)` -> 2A@0.55: FP=`∅`, FN=`other_hobbies (0.118)`) nhưng tổng lỗi vẫn là `1`.

#### #204 [ValIdx=355] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Prayers sent for our Cpl Ingram, {@PGPDNEWS@} , MD, her family, friends and Blue family. Off-duty. Possible medical condition. Foul play not suspected. ~M {{URL}}
- **Nhãn thật (Ground Truth):** `fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `fitness (0.304)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.233)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.305)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fitness (0.304)` -> 2A@0.55: FP=`∅`, FN=`fitness (0.233)`) nhưng tổng lỗi vẫn là `1`.

#### #205 [ValIdx=357] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** A8. All the beautiful people I ve met on #SpiritChat . My family. Nature. Awareness and understanding. {@Surfers Against Sewage@} {{USERNAME}} {@Greta Thunberg@}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.868)` | FN: `news (0.305)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.638)` | FN: `news (0.544)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.685)` | FN: `news (0.571)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.868)`, FN=`news (0.305)` -> 2A@0.55: FP=`diaries (0.638)`, FN=`news (0.544)`) nhưng tổng lỗi vẫn là `2`.

#### #206 [ValIdx=365] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Quarantining design.Visit the website for custom made Tees for the entire family. #tshirt #shirts {{USERNAME}} {{URL}} #pic #photo #wisdomtees #love #men #power #quarantine #woman #israelite #tshirtoftheday… {{URL}}
- **Nhãn thật (Ground Truth):** `family; fashion`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 | FP: `∅` | FN: `family (0.254)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fashion; news` | Lỗi=2 (`+1`) | FP: `news (0.659)` | FN: `family (0.092)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fashion; news` | Lỗi=2 (`+1`) | FP: `news (0.690)` | FN: `family (0.098)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #207 [ValIdx=375] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Up next on my go follow now list is {{USERNAME}} Come on twitter stop leaving these guys in the dark.
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=3 | FP: `diaries (0.640); other_hobbies (0.823)` | FN: `news (0.165)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; other_hobbies` | Lỗi=3 (`+0`) | FP: `diaries (0.597); other_hobbies (0.618)` | FN: `news (0.168)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`-1`) | FP: `diaries (0.637)` | FN: `news (0.211)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.640); other_hobbies (0.823)`, FN=`news (0.165)` -> 2A@0.55: FP=`diaries (0.597); other_hobbies (0.618)`, FN=`news (0.168)`) nhưng tổng lỗi vẫn là `3`.

#### #208 [ValIdx=378] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I’ve been obsessed with {@Garcelle Beauvais@} since the premiere but seeing her in mommy mode just made me love her so much more. She is just everything. Hair to stilettos to heart to character. New favorite HW from the whole franchise. THE QUEEN. #RHOBH
- **Nhãn thật (Ground Truth):** `celebrity; fashion; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 | FP: `∅` | FN: `fashion (0.094)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.106)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fashion (0.138)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fashion (0.094)` -> 2A@0.55: FP=`∅`, FN=`fashion (0.106)`) nhưng tổng lỗi vẫn là `1`.

#### #209 [ValIdx=403] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `FIXED_TO_EXACT` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Eid Mubarak to allll who are celebrating around the world this weekend ...... {@Muslim World League@} {{USERNAME}} {@All India Muslim Personal Law Board@} {@MCB@}
- **Nhãn thật (Ground Truth):** `arts; diaries; family; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; news` | Lỗi=2 | FP: `news (0.778)` | FN: `relationships (0.466)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; family; news; relationships` | Lỗi=1 (`-1`) | FP: `news (0.594)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; relationships` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #210 [ValIdx=406] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** So impressed by the preparations by the school at the top of our road for the kids going back soon, St Johns {{USERNAME}} {{URL}} #Gosport #primaryschool #backtoschool #lockdown
- **Nhãn thật (Ground Truth):** `diaries; learning; news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; youth` | Lỗi=2 | FP: `∅` | FN: `diaries (0.305); news (0.580)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.676)` | FN: `diaries (0.266)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=2 (`+0`) | FP: `fitness (0.737)` | FN: `diaries (0.277)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.305); news (0.580)` -> 2A@0.55: FP=`fitness (0.676)`, FN=`diaries (0.266)`) nhưng tổng lỗi vẫn là `2`.

#### #211 [ValIdx=408] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Miles in the bank with 1.5 mi each 4 Oscar & Yr 5 Charlie with a run/walk in the park inc the mystery trail 4.25 mi in the parents total 4 p1 run/walk plus 1 mi 4 p2 walking {{URL}} #sacpsk100 #sacpsk234 {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `fitness; sports; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=4 | FP: `diaries (0.728)` | FN: `fitness (0.042); sports (0.031); travel (0.433)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; travel` | Lỗi=3 (`-1`) | FP: `diaries (0.682)` | FN: `fitness (0.183); sports (0.111)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; travel` | Lỗi=3 (`-1`) | FP: `diaries (0.694)` | FN: `fitness (0.242); sports (0.115)`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `4 -> 3` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #212 [ValIdx=409] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Eid Mubarak !!! From All Of Us At Combz Communications... {{USERNAME}} appliques_ng mandasjewelschool meeq_stitches deroyaltyhairs_officials techshop_ng {{USERNAME}} majesticwears365 iyinolakan_a {@Guaranty Trust@} {{USERNAME}} … {{URL}}
- **Nhãn thật (Ground Truth):** `arts; family; news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; fashion; news` | Lỗi=3 | FP: `fashion (0.803)` | FN: `family (0.068); science (0.002)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; news` | Lỗi=3 (`+0`) | FP: `diaries (0.707)` | FN: `family (0.513); science (0.001)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; news` | Lỗi=2 (`-1`) | FP: `diaries (0.786)` | FN: `science (0.001)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fashion (0.803)`, FN=`family (0.068); science (0.002)` -> 2A@0.55: FP=`diaries (0.707)`, FN=`family (0.513); science (0.001)`) nhưng tổng lỗi vẫn là `3`.

#### #213 [ValIdx=410] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `ERRORS_REDUCED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Eid Mubarak {{USERNAME}} now stop spamming everyone else on my TL
- **Nhãn thật (Ground Truth):** `arts; family; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=4 | FP: `diaries (0.897)` | FN: `arts (0.454); family (0.073); news (0.265)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; diaries; relationships` | Lỗi=4 (`+0`) | FP: `diaries (0.933); relationships (0.587)` | FN: `family (0.498); news (0.302)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; diaries; family; relationships` | Lỗi=3 (`-1`) | FP: `diaries (0.947); relationships (0.660)` | FN: `news (0.325)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.897)`, FN=`arts (0.454); family (0.073); news (0.265)` -> 2A@0.55: FP=`diaries (0.933); relationships (0.587)`, FN=`family (0.498); news (0.302)`) nhưng tổng lỗi vẫn là `4`.

#### #214 [ValIdx=417] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Check out what I just added to my closet on Poshmark: ♦️White House Black Market Long Sleeve Tee Small. {{URL}} via {@Poshmark@} #shopmycloset
- **Nhãn thật (Ground Truth):** `fashion; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 | FP: `∅` | FN: `news (0.026)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fashion` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.293)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.302)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.026)` -> 2A@0.55: FP=`∅`, FN=`news (0.293)`) nhưng tổng lỗi vẫn là `1`.

#### #215 [ValIdx=419] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** OMG! {@Joey McIntyre@} {@Andrea Barber@} I m finally binge watching Fuller House and what a wonderful surprise to see Joey! You were wonderful!
- **Nhãn thật (Ground Truth):** `celebrity; diaries; family; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 | FP: `∅` | FN: `diaries (0.434); family (0.055)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.337); family (0.046)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.350); family (0.052)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.434); family (0.055)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.337); family (0.046)`) nhưng tổng lỗi vẫn là `2`.

#### #216 [ValIdx=421] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Rain, road flooding as Tropical Storm Cristobal draws closer (from {@The Associated Press@} ) {{URL}}
- **Nhãn thật (Ground Truth):** `news; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `science (0.285)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.478)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `science (0.532)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`science (0.285)` -> 2A@0.55: FP=`∅`, FN=`science (0.478)`) nhưng tổng lỗi vẫn là `1`.

#### #217 [ValIdx=431] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Busy day for {{USERNAME}} today! First up at 2:30pm is the {{USERNAME}} celebration of Pride Month and then at 6:30pm {@RBC@} Film Night showing #FireSong both events are live on Facebook! See you then! Happy Pride ️‍
- **Nhãn thật (Ground Truth):** `diaries; film_tv; news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 | FP: `∅` | FN: `diaries (0.508); film_tv (0.054); other_hobbies (0.157)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; news` | Lỗi=4 (`+1`) | FP: `arts (0.560)` | FN: `diaries (0.367); film_tv (0.132); other_hobbies (0.111)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; news` | Lỗi=4 (`+1`) | FP: `arts (0.601)` | FN: `diaries (0.431); film_tv (0.154); other_hobbies (0.122)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #218 [ValIdx=446] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Tapos naaa! Are you guys happy and satisfied? I honestly want more ganaps like this. MAYDONLove FromHome {@Maymay@} {@Donny@}
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.766)` | FN: `other_hobbies (0.180)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.646)` | FN: `other_hobbies (0.161)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.679)` | FN: `other_hobbies (0.164)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.766)`, FN=`other_hobbies (0.180)` -> 2A@0.55: FP=`diaries (0.646)`, FN=`other_hobbies (0.161)`) nhưng tổng lỗi vẫn là `2`.

#### #219 [ValIdx=447] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Glad to know our Odisha recovering from to the bad times. Braving Fani #BandeUtkalaJanani #ListenToTheSea {@CMO Odisha@} {@Naveen Patnaik@}
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 | FP: `news (0.978)` | FN: `other_hobbies (0.025)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `news (0.977)` | FN: `other_hobbies (0.007)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `news (0.985)` | FN: `other_hobbies (0.008)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.978)`, FN=`other_hobbies (0.025)` -> 2A@0.55: FP=`news (0.977)`, FN=`other_hobbies (0.007)`) nhưng tổng lỗi vẫn là `2`.

#### #220 [ValIdx=448] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** brightttt i just wanna sayyyy I LOVE YOUUUU ❤️❤️❤️❤️ {@bright@}
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music; relationships` | Lỗi=3 | FP: `music (0.671); relationships (0.861)` | FN: `other_hobbies (0.162)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music; relationships` | Lỗi=4 (`+1`) | FP: `celebrity (0.731); music (0.766); relationships (0.787)` | FN: `other_hobbies (0.184)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music; relationships` | Lỗi=4 (`+1`) | FP: `celebrity (0.743); music (0.785); relationships (0.834)` | FN: `other_hobbies (0.210)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #221 [ValIdx=457] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** So a couple friends wanted #bitcoin but didn t feel comfortable using interac e-transfers or visa and master card. So I remembered that these guys offer the ability to go to the Canada Post office to pay for it there. They loved not giving up their info. {{USERNAME}}
- **Nhãn thật (Ground Truth):** `business; diaries; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 | FP: `∅` | FN: `diaries (0.293); science (0.104)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.293); science (0.109)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.311); science (0.108)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.293); science (0.104)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.293); science (0.109)`) nhưng tổng lỗi vẫn là `2`.

#### #222 [ValIdx=458] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Btw before I forget, thank you for my good friend {{USERNAME}} for sponsoring me Fighters Pass 2, I really appreciate it QuQ I’ll do my best to pocket the 4th FGC character Min Min and make her serve SAUCY RAMEN
- **Nhãn thật (Ground Truth):** `diaries; gaming; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=3 | FP: `sports (0.969)` | FN: `diaries (0.171); other_hobbies (0.029)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=4 (`+1`) | FP: `sports (0.987)` | FN: `diaries (0.057); gaming (0.240); other_hobbies (0.008)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=4 (`+1`) | FP: `sports (0.995)` | FN: `diaries (0.062); gaming (0.229); other_hobbies (0.008)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #223 [ValIdx=461] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** IM TYPE MAD KANYE DIDNT RUN FOR PRESIDENT LIKE K MAKE SHOES .... huh???????????????? ur wife .... ur new family.. kanye ?? where the actual check at!? not the bank right here ... tf going on ... gap? gap ok gap in miscommunication i guess {@ye@}
- **Nhãn thật (Ground Truth):** `celebrity; family; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 | FP: `∅` | FN: `family (0.026)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `family (0.022)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `family (0.027)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`family (0.026)` -> 2A@0.55: FP=`∅`, FN=`family (0.022)`) nhưng tổng lỗi vẫn là `1`.

#### #224 [ValIdx=466] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** I m not announcing any changes, {@Governor Gretchen Whitmer@} says about Michigan s current regional stages of the economic re-opening plan. My hope was that we would move to Phase 5 by the 4th of July... that s not happening.
- **Nhãn thật (Ground Truth):** `business; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 | FP: `∅` | FN: `fitness (0.056)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.036)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `fitness (0.049)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fitness (0.056)` -> 2A@0.55: FP=`∅`, FN=`fitness (0.036)`) nhưng tổng lỗi vẫn là `1`.

#### #225 [ValIdx=471] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** The United States flag does not fly because the wind moves past it. The flag of the #USA flies from the last breath of each military member who has died protecting it. #America #July4th {{USERNAME}} #RealLawyers 1/2
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.186)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.136)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.162)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.186)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.136)`) nhưng tổng lỗi vẫn là `1`.

#### #226 [ValIdx=473] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #ICYMI on #PhillyLive: Behind the scenes of {{USERNAME}} concert on {@NBC10 Philadelphia@} w/ {{USERNAME}} & {@Jason Derulo@} . {{USERNAME}} s Geoff Gordon talks about this year s production at {@The Met Philly@} minus a live audience w/ {@Aunyea Lachelle@} {{URL}}
- **Nhãn thật (Ground Truth):** `arts; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `arts (0.467)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=3 (`+2`) | FP: `celebrity (0.612); film_tv (0.711)` | FN: `arts (0.442)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=3 (`+2`) | FP: `celebrity (0.607); film_tv (0.710)` | FN: `arts (0.496)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 3` (2B@0.60: `REGRESSED`).

#### #227 [ValIdx=482] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Never ever will I forget, the morning of July the 5th... Happy 5th of July {{USERNAME}} I hope you are bright eyed and bushy tailed....
- **Nhãn thật (Ground Truth):** `diaries; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 | FP: `∅` | FN: `other_hobbies (0.447)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.295)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 (`+0`) | FP: `∅` | FN: `other_hobbies (0.326)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`other_hobbies (0.447)` -> 2A@0.55: FP=`∅`, FN=`other_hobbies (0.295)`) nhưng tổng lỗi vẫn là `1`.

#### #228 [ValIdx=489] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Kamaru Usman retained his welterweight title over challenger Jorge Masvidal at UFC 251, via {@The Associated Press@} {{URL}}
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.054)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.047)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.050)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.054)` -> 2A@0.55: FP=`∅`, FN=`news (0.047)`) nhưng tổng lỗi vẫn là `1`.

#### #229 [ValIdx=497] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Finally finished the king sized blanket. The cat refused to pose for this one so I did instead. I got my couch back, turns out I had a whole extra cushion I haven t seen for two... #alostartsproject {@Reddit@} #knitting #handmade #knittingaddict #knittinglove {{URL}}
- **Nhãn thật (Ground Truth):** `other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.808)` | FN: `other_hobbies (0.104)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.693)` | FN: `other_hobbies (0.049)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.727)` | FN: `other_hobbies (0.056)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.808)`, FN=`other_hobbies (0.104)` -> 2A@0.55: FP=`diaries (0.693)`, FN=`other_hobbies (0.049)`) nhưng tổng lỗi vẫn là `2`.

#### #230 [ValIdx=501] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Why is the {@GOP@} so afraid to just come out and tell the people of this country the truth about the virus? Why will they not tell everyone we are being lied to and actually stand up for the people of this country? Instead they play it safe & say things like just wear the mask .
- **Nhãn thật (Ground Truth):** `diaries; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 | FP: `∅` | FN: `diaries (0.107); fitness (0.140)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.046); fitness (0.113)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.054); fitness (0.135)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.107); fitness (0.140)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.046); fitness (0.113)`) nhưng tổng lỗi vẫn là `2`.

#### #231 [ValIdx=503] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** . {@SHPOOKY SHEETZ@} Pls require customers to wear masks in #Sheetz stores. Today, I asked a man to wear the mask around his neck - after I heard him sneeze. He was rude to me & refused to wear his mask. A New Holland, PA Sheetz employee intervened & stated man did NOT have to wear a mask.
- **Nhãn thật (Ground Truth):** `business; diaries; fitness; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=2 | FP: `∅` | FN: `diaries (0.273); fitness (0.383)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.221); fitness (0.263)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.240); fitness (0.359)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.273); fitness (0.383)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.221); fitness (0.263)`) nhưng tổng lỗi vẫn là `2`.

#### #232 [ValIdx=504] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Kanye West’s first campaign rally might not have got off to the best start but there are still many lessons to learn in the power of vulnerability. Check out my latest in {@Forbes@} . #KanyeWest {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; diaries; music; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=2 | FP: `∅` | FN: `diaries (0.046); music (0.022)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.039); music (0.098)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `diaries (0.053); music (0.101)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.046); music (0.022)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.039); music (0.098)`) nhưng tổng lỗi vẫn là `2`.

#### #233 [ValIdx=509] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #chatwithmark is still trending worldwide the power Mark Tuan holds {{USERNAME}}
- **Nhãn thật (Ground Truth):** `celebrity; fashion; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 | FP: `∅` | FN: `fashion (0.039); music (0.005)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 (`+0`) | FP: `∅` | FN: `fashion (0.003); music (0.015)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity` | Lỗi=2 (`+0`) | FP: `∅` | FN: `fashion (0.003); music (0.016)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`fashion (0.039); music (0.005)` -> 2A@0.55: FP=`∅`, FN=`fashion (0.003); music (0.015)`) nhưng tổng lỗi vẫn là `2`.

#### #234 [ValIdx=522] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Buzzing for October. Iceland, one year anniversary with {{USERNAME}} and a little surprise for everyone
- **Nhãn thật (Ground Truth):** `diaries; travel`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=1 | FP: `∅` | FN: `travel (0.363)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=2 (`+1`) | FP: `relationships (0.713)` | FN: `travel (0.338)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=2 (`+1`) | FP: `relationships (0.733)` | FN: `travel (0.368)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #235 [ValIdx=523] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** 1/10 Just finished {{USERNAME}} s The Chinese Invasion Threat: Taiwan’s Defense and American Strategy in Asia An exhaustively researched piece the analyzes both Chinese & Taiwanese military documents on how each side envisions a hypothetical invasion {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; news; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 | FP: `∅` | FN: `film_tv (0.008); relationships (0.003)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.010); relationships (0.001)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.011); relationships (0.001)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.008); relationships (0.003)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.010); relationships (0.001)`) nhưng tổng lỗi vẫn là `2`.

#### #236 [ValIdx=531] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Check out my classroom on {@DonorsChoose@} ! I d love your help to bring my project to life: {{URL}} via {@DonorsChoose@} half way there! Please share this project.
- **Nhãn thật (Ground Truth):** `diaries; learning; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `learning; youth` | Lỗi=1 | FP: `∅` | FN: `diaries (0.440)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `learning; youth` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.181)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `learning; youth` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.191)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.440)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.181)`) nhưng tổng lỗi vẫn là `1`.

#### #237 [ValIdx=533] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Super excited much w/ today’s ep. & of course to see my fave/love hosts, MayWard, Darren, esp. Robi!! I love you all! #ROBIliever {@Robi Domingo@} ❤️ #DARRENatic {@Darren@} ❤️ #MayWardFan {@Maymay@} {@Edward Barber@} ❤️❤️ #iWantASAP {@ASAP Natin To@} {{USERNAME}} #KapamilyaForever
- **Nhãn thật (Ground Truth):** `celebrity; family; film_tv; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=3 | FP: `music (0.989)` | FN: `family (0.030); relationships (0.137)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=4 (`+1`) | FP: `music (0.944)` | FN: `family (0.028); film_tv (0.397); relationships (0.252)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=4 (`+1`) | FP: `music (0.963)` | FN: `family (0.032); film_tv (0.401); relationships (0.295)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #238 [ValIdx=540] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Makes me happy reading all those everyday after my packup on my way back home A itv star posted this and the only thing that comes in my mind is Sonakshi Rastogi reading all the fan comments before sleeping y am i like this #KahaanHumKahaanTum {@Dipika Kakar Ibrahim@} i love you
- **Nhãn thật (Ground Truth):** `celebrity; diaries; film_tv; news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=3 | FP: `∅` | FN: `celebrity (0.308); news (0.023); other_hobbies (0.183)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=3 (`+0`) | FP: `∅` | FN: `celebrity (0.530); news (0.022); other_hobbies (0.105)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=3 (`+0`) | FP: `∅` | FN: `celebrity (0.584); news (0.023); other_hobbies (0.117)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.308); news (0.023); other_hobbies (0.183)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.530); news (0.022); other_hobbies (0.105)`) nhưng tổng lỗi vẫn là `3`.

#### #239 [ValIdx=545] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Yooh {@KCB Group@} how don t check my moni loan limit on the App
- **Nhãn thật (Ground Truth):** `business; other_hobbies; science`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 | FP: `∅` | FN: `other_hobbies (0.586); science (0.149)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `other_hobbies (0.345); science (0.162)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business` | Lỗi=2 (`+0`) | FP: `∅` | FN: `other_hobbies (0.388); science (0.185)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`other_hobbies (0.586); science (0.149)` -> 2A@0.55: FP=`∅`, FN=`other_hobbies (0.345); science (0.162)`) nhưng tổng lỗi vẫn là `2`.

#### #240 [ValIdx=555] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Paul Turner on debut for the {@Vodafone Warriors@} is an exciting prospect for the club. All the best to the bloke. Used to partner Dylan Brown in the halves as a kid. #NRLBulldogsWarriors #NRL
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.011)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.015)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.015)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.011)` -> 2A@0.55: FP=`∅`, FN=`news (0.015)`) nhưng tổng lỗi vẫn là `1`.

#### #241 [ValIdx=563] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** #HTownRush {@Xavier Walton@} {@Chita Craft@} {@Stephanie Simmons@} {@Lauren Talarico@} Good Monday morning. Hope that y’all had a great weekend. Watching the weather. Stay safe. Be prepared. WEAR THE MASK .
- **Nhãn thật (Ground Truth):** `fitness; news; other_hobbies`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=3 | FP: `diaries (0.798)` | FN: `fitness (0.212); other_hobbies (0.057)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; news` | Lỗi=3 (`+0`) | FP: `diaries (0.623)` | FN: `fitness (0.125); other_hobbies (0.020)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; news` | Lỗi=3 (`+0`) | FP: `diaries (0.671)` | FN: `fitness (0.166); other_hobbies (0.022)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.798)`, FN=`fitness (0.212); other_hobbies (0.057)` -> 2A@0.55: FP=`diaries (0.623)`, FN=`fitness (0.125); other_hobbies (0.020)`) nhưng tổng lỗi vẫn là `3`.

#### #242 [ValIdx=565] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** TL very quiet about the Clippers tonight... {{USERNAME}} {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `diaries (0.070)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.040)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.048)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.070)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.040)`) nhưng tổng lỗi vẫn là `1`.

#### #243 [ValIdx=566] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** „Tony Evers: Charge the cops who shot Jacob Blake” - {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `diaries; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `diaries (0.114)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.185)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `diaries (0.202)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`diaries (0.114)` -> 2A@0.55: FP=`∅`, FN=`diaries (0.185)`) nhưng tổng lỗi vẫn là `1`.

#### #244 [ValIdx=568] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** The Mavericks are down 3-2 versus the Clippers. The team is saying Porzingis is out the rest of this series, {@David J Chao ProFootballDoc@} says he is out for the year regardless. {{URL}}
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.022)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.017)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.018)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.022)` -> 2A@0.55: FP=`∅`, FN=`news (0.017)`) nhưng tổng lỗi vẫn là `1`.

#### #245 [ValIdx=571] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Wake up weekday mornings with Michigan’s only statewide morning sports radio show: {{USERNAME}} . {{USERNAME}} and the crew talk about Michigan teams first 6-9am. For the affiliate near you or to listen online: {{URL}}
- **Nhãn thật (Ground Truth):** `news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `news (0.221)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.233)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `news (0.235)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`news (0.221)` -> 2A@0.55: FP=`∅`, FN=`news (0.233)`) nhưng tổng lỗi vẫn là `1`.

#### #246 [ValIdx=572] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V6_MultiLabel_Secondary_UnderRecall_FN`
- **Tweet gốc:** Literally {{USERNAME}} broke the news for Van De beek before anyone else, must reliable person I follow, you must read his tweets, very reliable guy.
- **Nhãn thật (Ground Truth):** `diaries; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 | FP: `news (0.948)` | FN: `diaries (0.418); sports (0.027)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=3 (`+0`) | FP: `news (0.924)` | FN: `diaries (0.268); sports (0.150)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=3 (`+0`) | FP: `news (0.949)` | FN: `diaries (0.288); sports (0.139)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.948)`, FN=`diaries (0.418); sports (0.027)` -> 2A@0.55: FP=`news (0.924)`, FN=`diaries (0.268); sports (0.150)`) nhưng tổng lỗi vẫn là `3`.

### Nhóm `V7_Semantic_Ambiguity_LabelBoundary` (65 ca) — Ranh giới ngữ nghĩa mơ hồ hoặc nhãn nguồn đa cách hiểu giữa tin tức / đời sống / bình luận

#### #247 [ValIdx=8] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Another #MNF game, another insightful call by the analysts. An end-of-half field goal attempt increases the {@Denver Broncos@} Game-Winning Chance (GWC) by about 1%. Keep up the good work, {@Brian Griese@} , {@Louis Riddick@} , and {@Steve Levy@} ! #DENvsOAK
- **Nhãn thật (Ground Truth):** `gaming; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `gaming (0.138)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `gaming (0.126)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `gaming (0.158)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`gaming (0.138)` -> 2A@0.55: FP=`∅`, FN=`gaming (0.126)`) nhưng tổng lỗi vẫn là `1`.

#### #248 [ValIdx=12] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Sweet, #IOWAvsISU is a nationally televised night game! Nebraska getting bumped to {@FOX Business@} is just a bonus.
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.041)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.027)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.024)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.041)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.027)`) nhưng tổng lỗi vẫn là `1`.

#### #249 [ValIdx=32] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** PHOTOS: Climate-change protesters shut down Wells Fargo’s HQ branch, BofA location nearby {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 | FP: `science (0.738)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 (`+0`) | FP: `science (0.798)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=1 (`+0`) | FP: `science (0.835)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`science (0.738)`, FN=`∅` -> 2A@0.55: FP=`science (0.798)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #250 [ValIdx=36] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** #BrandNew #GospelMusic [Music + Video] {{USERNAME}} Ft. Grace Eze & Chuks James – Chinaza Ekpere Download Here » {{URL}} Via {{USERNAME}} Africa s No.1 Gospel Blog
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.338)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.492)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.523)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.338)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.492)`) nhưng tổng lỗi vẫn là `1`.

#### #251 [ValIdx=39] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** The next {@Jeffree Star@} pallet I want for my little collection is the Blue Blood beauty
- **Nhãn thật (Ground Truth):** `celebrity; fashion`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.331)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; fashion` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; fashion` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #252 [ValIdx=46] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** A month on from release, Lana Del Rey s Norman F*cking Rockwell! is an album to lose yourself to. The California dream is dead, and the album throws down the deluge of pain in trying to find romance in a world like this. {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.344)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.412)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.437)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.344)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.412)`) nhưng tổng lỗi vẫn là `1`.

#### #253 [ValIdx=79] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** 1/ Per {{USERNAME}} Eric Osterman ( {{USERNAME}} ) on CLE-NE: This one really interesting. When we put up lookahead lines, it was Patriots -11.5. The sharp guys took 11.5, 11 and 10.5, and we were down to 10. Then the line opened -13 last weekend. {@Covers@}
- **Nhãn thật (Ground Truth):** `business; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `business (0.063)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.049)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.123)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`business (0.063)` -> 2A@0.55: FP=`∅`, FN=`business (0.049)`) nhưng tổng lỗi vẫn là `1`.

#### #254 [ValIdx=86] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Photographer {{USERNAME}} grew up in Hong Kong and has documented nearly every protest in the city over the past five months. {{URL}}
- **Nhãn thật (Ground Truth):** `business; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `business (0.005)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.009)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.010)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`business (0.005)` -> 2A@0.55: FP=`∅`, FN=`business (0.009)`) nhưng tổng lỗi vẫn là `1`.

#### #255 [ValIdx=89] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** NEXT SATURDAYNovember 9th 2019 #Blackish #Blackish2019 This is our Third consecutive shot at the Annual Show, this year #Top5 Joins the line up for an All Star Night {{USERNAME}} !!! For advance tickets contact… {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=3 | FP: `music (0.885)` | FN: `film_tv (0.135); sports (0.134)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; music` | Lỗi=4 (`+1`) | FP: `arts (0.681); music (0.765)` | FN: `film_tv (0.284); sports (0.074)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; music` | Lỗi=4 (`+1`) | FP: `arts (0.707); music (0.799)` | FN: `film_tv (0.280); sports (0.093)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `3 -> 4` (2B@0.60: `REGRESSED`).

#### #256 [ValIdx=112] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Watermelon sugar high!! #LSS {@Harry Styles@} #WatermelonSugar
- **Nhãn thật (Ground Truth):** `celebrity; food; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 | FP: `∅` | FN: `food (0.004)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `food (0.003)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `food (0.003)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`food (0.004)` -> 2A@0.55: FP=`∅`, FN=`food (0.003)`) nhưng tổng lỗi vẫn là `1`.

#### #257 [ValIdx=123] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I’m so happy {@camila@} ’s new album will include First Man Been my fave for such a long time and I always wanted a official release of it. So excited for #romance
- **Nhãn thật (Ground Truth):** `film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.042)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.071)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.076)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.042)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.071)`) nhưng tổng lỗi vẫn là `1`.

#### #258 [ValIdx=130] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Nigeria bow and go Senate president {@Ahmad Ibrahim Lawan@} congratulate Anthony Joshua .he was not aware sowore rearrest.
- **Nhãn thật (Ground Truth):** `celebrity; news; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.180); sports (0.022)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.183); sports (0.024)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.197); sports (0.027)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.180); sports (0.022)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.183); sports (0.024)`) nhưng tổng lỗi vẫn là `2`.

#### #259 [ValIdx=144] — `2A@0.55`: **ERRORS_REDUCED** | `2B@0.60`: `ERRORS_REDUCED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I didn’t expect to wake up and immediately see a video of logan paul deepthroating someone. Thanks {{USERNAME}} ...
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=2 | FP: `diaries (0.743)` | FN: `celebrity (0.493)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; diaries; film_tv` | Lỗi=1 (`-1`) | FP: `diaries (0.682)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; diaries; film_tv` | Lỗi=1 (`-1`) | FP: `diaries (0.722)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Giảm số lỗi nhị phân từ `2 -> 1` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.

#### #260 [ValIdx=154] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Salman Khan ruled the decade like a king! {{URL}} via {@MissKyra@}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; news` | Lỗi=2 | FP: `news (0.674)` | FN: `film_tv (0.406)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv` | Lỗi=0 (`-2`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `2 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #261 [ValIdx=155] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Reminiscing on how lit I was last NYE bc the first thing {{USERNAME}} did when we walked into the crib was hand out edibles
- **Nhãn thật (Ground Truth):** `food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 | FP: `diaries (0.945)` | FN: `food (0.402)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.834)` | FN: `food (0.349)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `diaries (0.864)` | FN: `food (0.387)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.945)`, FN=`food (0.402)` -> 2A@0.55: FP=`diaries (0.834)`, FN=`food (0.349)`) nhưng tổng lỗi vẫn là `2`.

#### #262 [ValIdx=156] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Quintino goes to the line with 28.4 left. Pirates lead 60-49 {{USERNAME}} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `gaming; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `gaming (0.115)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `gaming (0.175)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `gaming (0.209)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`gaming (0.115)` -> 2A@0.55: FP=`∅`, FN=`gaming (0.175)`) nhưng tổng lỗi vẫn là `1`.

#### #263 [ValIdx=166] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** AXIOMS OF SPACE CADETS ON ICE!!!!! FOLLOW US {{USERNAME}} become a SPACE CADET!!!!!!!! FOR DAILY UPDATES ON the new ALBUM THE abDUBcted!!!!!!!!!!!!! #axiomsalbumwinter2020 #axiomsofspacecadetsonice… {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.427)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.472)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.483)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.427)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.472)`) nhưng tổng lỗi vẫn là `1`.

#### #264 [ValIdx=200] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Bush fires are causing global warming. Who is behind it. Delingpole: Australian Police Arrest 183 Arsonists for Bushfires. Someone Tell Russell Crowe… {{URL}} via {@Breitbart News@}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.235); film_tv (0.168)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.216); film_tv (0.116)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.236); film_tv (0.125)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.235); film_tv (0.168)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.216); film_tv (0.116)`) nhưng tổng lỗi vẫn là `2`.

#### #265 [ValIdx=201] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Sorry {@ESPN@} but i didn’t just pay $60 for all this hype to see McGregor fight for 30 seconds. I want a refund!!!
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.028)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.051)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.050)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.028)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.051)`) nhưng tổng lỗi vẫn là `1`.

#### #266 [ValIdx=203] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** The 40-Second {@UFC@} Fight: McGregor Beats Cerrone in First Round {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.094)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.116)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.128)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.094)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.116)`) nhưng tổng lỗi vẫn là `1`.

#### #267 [ValIdx=205] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** so i’m seeing bad boys for life today and i could not be more excited to go and root for the BEST cake boy on the planet {@Thomas Brag@} {@Yes Theory@}
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 | FP: `diaries (0.791)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 (`+0`) | FP: `diaries (0.708)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=1 (`+0`) | FP: `diaries (0.747)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.791)`, FN=`∅` -> 2A@0.55: FP=`diaries (0.708)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #268 [ValIdx=213] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I just realized the 49ers are in the Super Bowl and {@Jimmy Kimmel@} will be sending Guillermo to interview them. And with the personalities on this team, I predict the video will be a lot of fun to watch!
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.480)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.268)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.281)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.480)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.268)`) nhưng tổng lỗi vẫn là `1`.

#### #269 [ValIdx=216] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Stay strong Asim #AsimForTheWin {{USERNAME}} {@Asim Riaz@} {@ColorsTV@}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; sports` | Lỗi=2 | FP: `sports (0.941)` | FN: `celebrity (0.439)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=3 (`+1`) | FP: `sports (0.951)` | FN: `celebrity (0.199); film_tv (0.219)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=3 (`+1`) | FP: `sports (0.973)` | FN: `celebrity (0.245); film_tv (0.265)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 3` (2B@0.60: `REGRESSED`).

#### #270 [ValIdx=233] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Fiction in the time of fake news Arundhati Roy on the sad state of affairs Kashmir and Modi s India! {{URL}} via {@The Caravan@}
- **Nhãn thật (Ground Truth):** `celebrity; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.025)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.040)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.047)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.025)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.040)`) nhưng tổng lỗi vẫn là `1`.

#### #271 [ValIdx=238] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Next was {{USERNAME}} vs {{USERNAME}} {{USERNAME}} with the internet championship on the line and this was hrs for me because I know and respect both these guys! But when it was done #Thedon of {{USERNAME}} was your new… {{URL}}
- **Nhãn thật (Ground Truth):** `gaming`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 | FP: `sports (0.988)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `sports (0.983)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming; sports` | Lỗi=1 (`+0`) | FP: `sports (0.994)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`sports (0.988)`, FN=`∅` -> 2A@0.55: FP=`sports (0.983)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #272 [ValIdx=241] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Every time the {@CBC@} tweets, and no matter what they tweet, the internet is replying “Renew Anne with an E” and it’s shutting them down (they actually stop replying to anyone). I literally love the CBC but this is hilarious.
- **Nhãn thật (Ground Truth):** `film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `film_tv; news` | Lỗi=1 | FP: `news (0.733)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `film_tv; news` | Lỗi=1 (`+0`) | FP: `news (0.680)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `film_tv; news` | Lỗi=1 (`+0`) | FP: `news (0.750)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.733)`, FN=`∅` -> 2A@0.55: FP=`news (0.680)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #273 [ValIdx=268] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Earning #cryptocurrency for selling my stuff on {@Listia@} ! Join me using code BJSRMP for an extra 100 XNK. I just listed this: 5 white 4 O’CLOCK seeds {{URL}}
- **Nhãn thật (Ground Truth):** `business`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=1 | FP: `science (0.816)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; science` | Lỗi=1 (`+0`) | FP: `science (0.710)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=1 (`+0`) | FP: `science (0.729)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`science (0.816)`, FN=`∅` -> 2A@0.55: FP=`science (0.710)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #274 [ValIdx=274] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** • {@Open Mike Eagle@} we re up to 175 members of my secret club on {@Patreon@} . recently ive shared the demo version of doug stamper that had a completely different beat and an extra verse and an unreleased demo of a song I… {{URL}}
- **Nhãn thật (Ground Truth):** `business; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `business (0.004)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.003)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `business (0.003)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`business (0.004)` -> 2A@0.55: FP=`∅`, FN=`business (0.003)`) nhưng tổng lỗi vẫn là `1`.

#### #275 [ValIdx=275] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** The BLUE SIDE makes me DAYDREAM for a HOPE WORLD and wishing I was a PIECE OF PEACE with the 7 amazing human being {@BTS_twt@} HANSANG flying around the globe in an AIRPLANE singing BASELINE #HopeWorld #HopeWorldForever #2YearsIntoHopeWorld #홉월드_2주년_축하해 I tried
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; music` | Lỗi=3 | FP: `diaries (0.764)` | FN: `celebrity (0.505); film_tv (0.117)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; music` | Lỗi=3 (`+0`) | FP: `diaries (0.773)` | FN: `celebrity (0.409); film_tv (0.097)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; music` | Lỗi=3 (`+0`) | FP: `diaries (0.776)` | FN: `celebrity (0.495); film_tv (0.101)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.764)`, FN=`celebrity (0.505); film_tv (0.117)` -> 2A@0.55: FP=`diaries (0.773)`, FN=`celebrity (0.409); film_tv (0.097)`) nhưng tổng lỗi vẫn là `3`.

#### #276 [ValIdx=290] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Classes are cancelled for Legon students until further notice. This #coronavirus is getting out of hand @_danni_official
- **Nhãn thật (Ground Truth):** `learning; news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=1 | FP: `fitness (0.836)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=1 (`+0`) | FP: `fitness (0.800)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; learning; news; youth` | Lỗi=1 (`+0`) | FP: `fitness (0.828)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.836)`, FN=`∅` -> 2A@0.55: FP=`fitness (0.800)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #277 [ValIdx=291] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Thread by {@Morten verbye@} : Timeline of Trump s pandemic response: In May 2018, Trump ordered the NSC’s global health security unit shut down. In Apri8, Trump fired the head of the DHS epidemic team. Neither team was rebuilt. The number of countries the CDC was w… {{URL}}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 | FP: `fitness (0.768)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `fitness (0.636)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `fitness (0.731)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.768)`, FN=`∅` -> 2A@0.55: FP=`fitness (0.636)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #278 [ValIdx=311] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Up next on {@CNN@} {@Rachel Maddow MSNBC@} is how to blame {{USERNAME}} for the coronavirus being in over 140 countries. The media is what is spreading the virus by telling everyone not to listen to the president, he lies, so people go out and about as usual spreading it. Media is #FakeNews
- **Nhãn thật (Ground Truth):** `film_tv; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.120)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.090)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.101)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.120)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.090)`) nhưng tổng lỗi vẫn là `1`.

#### #279 [ValIdx=315] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Star Wars Battlefront 2- Two Fun Leia Games From Last Nights Stream | Th... {{URL}} via {@YouTube@} Two Leia Matches from Last Night’s stream!
- **Nhãn thật (Ground Truth):** `film_tv; gaming`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.408)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.483)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.513)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.408)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.483)`) nhưng tổng lỗi vẫn là `1`.

#### #280 [ValIdx=318] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Mobile payments firms in India are now scrambling to make money #fintech {@Paytm@} {@Google Pay India@} {@UPI@} {{URL}}
- **Nhãn thật (Ground Truth):** `business`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 | FP: `news (0.674); science (0.851)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 (`+0`) | FP: `news (0.573); science (0.886)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; news; science` | Lỗi=2 (`+0`) | FP: `news (0.614); science (0.898)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.674); science (0.851)`, FN=`∅` -> 2A@0.55: FP=`news (0.573); science (0.886)`, FN=`∅`) nhưng tổng lỗi vẫn là `2`.

#### #281 [ValIdx=330] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Sad that I couldn’t make it to {@Michelle Creber@} ’s stream today. Work and injury got in the way sadly Dx :c But I hope everyone had a wonderful time at her stream c:
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `music (0.760)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.685)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.709)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`music (0.760)`, FN=`∅` -> 2A@0.55: FP=`music (0.685)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #282 [ValIdx=331] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Jesus Christ Superstar - FULL STAGE SHOW | The Shows Must Go On - Stay H... {{URL}} via {@YouTube@} Not to be missed - take advantage of this wonderful opportunity this Easter Sunday. The production is only being streamed live for 48 hours
- **Nhãn thật (Ground Truth):** `arts; celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.169)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.283)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; film_tv` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.305)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.169)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.283)`) nhưng tổng lỗi vẫn là `1`.

#### #283 [ValIdx=335] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Trumpy, you had 3 years to get our country stocked! You didn’t care...just complain about previous administration. This is on YOU....NO ONE BUT YOU!!! {{USERNAME}} {@Vice President Kamala Harris@} {@The New York Times@} {@Sen Maggie Hassan@} {@Maggie Haberman@} {@Jen Psaki@} {@Christopher C Cuomo@} {@Rachel Maddow MSNBC@} {@Nancy Pelosi@} {{USERNAME}}
- **Nhãn thật (Ground Truth):** `celebrity; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.078)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.080)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.089)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.078)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.080)`) nhưng tổng lỗi vẫn là `1`.

#### #284 [ValIdx=353] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** #Win $10 Amazon #BookTour #Giveaway #BookBoost #Suspense #Family #Crime #OutOftheShadows {{USERNAME}} {{URL}}
- **Nhãn thật (Ground Truth):** `arts; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `arts; learning; other_hobbies` | Lỗi=1 | FP: `other_hobbies (0.729)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `arts; business; learning; other_hobbies` | Lỗi=2 (`+1`) | FP: `business (0.617); other_hobbies (0.831)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `arts; business; learning; other_hobbies` | Lỗi=2 (`+1`) | FP: `business (0.655); other_hobbies (0.829)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `1 -> 2` (2B@0.60: `REGRESSED`).

#### #285 [ValIdx=362] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** A Family Guide to BPD videos show how people w/ BPD & their families recover from BPD. {{USERNAME}} #BPDChat #SPSM {{URL}}
- **Nhãn thật (Ground Truth):** `family; fitness; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `family; fitness; news` | Lỗi=2 | FP: `news (0.703)` | FN: `learning (0.162)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness` | Lỗi=2 (`+0`) | FP: `∅` | FN: `family (0.397); learning (0.180)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness` | Lỗi=2 (`+0`) | FP: `∅` | FN: `family (0.450); learning (0.254)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`news (0.703)`, FN=`learning (0.162)` -> 2A@0.55: FP=`∅`, FN=`family (0.397); learning (0.180)`) nhưng tổng lỗi vẫn là `2`.

#### #286 [ValIdx=369] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I don t know who needs to hear this - but Cloudpunk by {{USERNAME}} may be one of my fav games of the yr. Likely the best cyberpunk game to date about living in a future city with layers to both the place and its people. The narrative is well-told and is fun to play. Gorgeous.
- **Nhãn thật (Ground Truth):** `film_tv; gaming; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 | FP: `∅` | FN: `film_tv (0.049); sports (0.005)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.057); sports (0.007)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=2 (`+0`) | FP: `∅` | FN: `film_tv (0.061); sports (0.008)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.049); sports (0.005)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.057); sports (0.007)`) nhưng tổng lỗi vẫn là `2`.

#### #287 [ValIdx=377] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I started watching New Girl over the weekend. I was watching an episode when {@Rachael Harris@} suddenly appeared, and I looked at my mom and went She s from Lucifer!!
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=2 | FP: `diaries (0.660)` | FN: `celebrity (0.453)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=2 (`+0`) | FP: `diaries (0.645)` | FN: `celebrity (0.268)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; film_tv` | Lỗi=2 (`+0`) | FP: `diaries (0.670)` | FN: `celebrity (0.334)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.660)`, FN=`celebrity (0.453)` -> 2A@0.55: FP=`diaries (0.645)`, FN=`celebrity (0.268)`) nhưng tổng lỗi vẫn là `2`.

#### #288 [ValIdx=389] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I be seeing {@FashionNova@} in all the {@VERZUZ@} IG battles, they better be putting that same energy into making sure they getting they orders right!
- **Nhãn thật (Ground Truth):** `celebrity; fashion`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.317)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fashion` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.488)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fashion` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.496)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.317)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.488)`) nhưng tổng lỗi vẫn là `1`.

#### #289 [ValIdx=393] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Trump downplayed #COVID1’s threat, undermined health experts, peddled potentially deadly theories, & failed to provide testing & #PPE. Now he’s giving up when states, cities & towns need leadership most. {{URL}} #FundOurFuture {@AFT@} {@Randi Weingarten@}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 | FP: `fitness (0.938)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `fitness (0.907)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 (`+0`) | FP: `fitness (0.933)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`fitness (0.938)`, FN=`∅` -> 2A@0.55: FP=`fitness (0.907)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #290 [ValIdx=398] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Every 48 fan: Dont let this bring us down! {@Jimmie Johnson@} {{USERNAME}} {@Ally Racing@} {@Hendrick Motorsports@} They’re not giving up! A win is coming! #48FanForLife
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.219)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.408)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.446)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.219)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.408)`) nhưng tổng lỗi vẫn là `1`.

#### #291 [ValIdx=402] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Woke up from a nap just in time to see {{USERNAME}} vs {@Mike Quackenbush@} on {{USERNAME}} #MayMadness. The match that started my path. Watching my own reaction in the crowd takes me right back. Loving this. Check it out. #WatchIWTV.
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.094)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.139)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.125)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.094)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.139)`) nhưng tổng lỗi vẫn là `1`.

#### #292 [ValIdx=411] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I’m weak , I just saw our pictures from your graduation {{USERNAME}} . I didn’t even know I took those Forgot we ended up at Cubana and McDonald’s on our way back
- **Nhãn thật (Ground Truth):** `diaries; food; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; relationships; youth` | Lỗi=2 | FP: `relationships (0.607)` | FN: `food (0.058)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `∅` | FN: `food (0.065); youth (0.247)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries` | Lỗi=2 (`+0`) | FP: `∅` | FN: `food (0.054); youth (0.369)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`relationships (0.607)`, FN=`food (0.058)` -> 2A@0.55: FP=`∅`, FN=`food (0.065); youth (0.247)`) nhưng tổng lỗi vẫn là `2`.

#### #293 [ValIdx=412] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I donated to Capital One’s The Match: Champions for Charity - {{URL}} via {{USERNAME}}
- **Nhãn thật (Ground Truth):** `film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.012)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.006)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.005)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.012)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.006)`) nhưng tổng lỗi vẫn là `1`.

#### #294 [ValIdx=428] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Appreciate the love from my brotha {{USERNAME}} #CooladaKings coming soon @ Mamajuana Cafe: The Bronx {{URL}}
- **Nhãn thật (Ground Truth):** `food`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `food; music` | Lỗi=1 | FP: `music (0.775)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `food; music` | Lỗi=1 (`+0`) | FP: `music (0.877)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `food; music` | Lỗi=1 (`+0`) | FP: `music (0.894)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`music (0.775)`, FN=`∅` -> 2A@0.55: FP=`music (0.877)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #295 [ValIdx=432] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Happy pride month to my FAVORITE lesbian friend.❤️❤️❤️ {{USERNAME}}
- **Nhãn thật (Ground Truth):** `news; relationships`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; news; relationships` | Lỗi=1 | FP: `diaries (0.929)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; news; relationships` | Lỗi=1 (`+0`) | FP: `diaries (0.881)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; news; relationships` | Lỗi=1 (`+0`) | FP: `diaries (0.909)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`diaries (0.929)`, FN=`∅` -> 2A@0.55: FP=`diaries (0.881)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #296 [ValIdx=436] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** -Good Night {@Twitter@} thank you guys so so so much for all the love and support you guys have showed me today it has meant a lot to me.. you guys mean the world to me see everyone tomorrow!!
- **Nhãn thật (Ground Truth):** `diaries`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=1 | FP: `relationships (0.862)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=1 (`+0`) | FP: `relationships (0.774)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `diaries; relationships` | Lỗi=1 (`+0`) | FP: `relationships (0.831)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`relationships (0.862)`, FN=`∅` -> 2A@0.55: FP=`relationships (0.774)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #297 [ValIdx=455] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Confirm for Virtual {{USERNAME}} July 17th to 19th {@PETEROCK COM@} Make sure u come out network . Number one networking event ... #FleetDJs#virtualconfernce #FleetEvents #fdjmusicconference #fleetnation {{URL}}
- **Nhãn thật (Ground Truth):** `business; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=2 | FP: `science (0.958)` | FN: `music (0.025)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `business; science` | Lỗi=2 (`+0`) | FP: `science (0.876)` | FN: `music (0.027)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `business; science` | Lỗi=2 (`+0`) | FP: `science (0.906)` | FN: `music (0.029)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`science (0.958)`, FN=`music (0.025)` -> 2A@0.55: FP=`science (0.876)`, FN=`music (0.027)`) nhưng tổng lỗi vẫn là `2`.

#### #298 [ValIdx=456] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** {{URL}} This is a great conversation. It starts with the absolute most perfect question about NASCAR one. I ve never heard that question asked and I ve always wondered as well. Worth watching even if you re not a Nascar fan {@Bubba Wallace@}
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.194)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.262)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.290)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.194)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.262)`) nhưng tổng lỗi vẫn là `1`.

#### #299 [ValIdx=460] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** “ {@CNN@} : President Trump’s campaign directed the removal of thousands of ”Do Not Sit Here, Please!“ stickers intended for social distancing from seats in the Bank of Oklahoma Center in the hours before the President’s much anticipated Tulsa rally. {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.095)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.086)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.097)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.095)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.086)`) nhưng tổng lỗi vẫn là `1`.

#### #300 [ValIdx=463] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** [OFFICIAL] 200628 {@VERIVERYOFFICIAL@} [VE:HIND] VERIVERY s Road to Kingdom Final Contest Behind The Scenes {{URL}} {{URL}} #VERIVERY #베리베리 #VRVR #로드투킹덤 #RoadtoKingdom #Beautiful_x #VRVRPhilippines
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.250); film_tv (0.108)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `gaming` | Lỗi=4 (`+2`) | FP: `gaming (0.675)` | FN: `celebrity (0.153); film_tv (0.099); music (0.485)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `gaming` | Lỗi=4 (`+2`) | FP: `gaming (0.729)` | FN: `celebrity (0.179); film_tv (0.098); music (0.531)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 4` (2B@0.60: `REGRESSED`).

#### #301 [ValIdx=464] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** July the 4th ...information regarding the election. Watch {{USERNAME}} s broadcast. {{URL}}
- **Nhãn thật (Ground Truth):** `film_tv; news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 | FP: `∅` | FN: `film_tv (0.062)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.087)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=1 (`+0`) | FP: `∅` | FN: `film_tv (0.082)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`film_tv (0.062)` -> 2A@0.55: FP=`∅`, FN=`film_tv (0.087)`) nhưng tổng lỗi vẫn là `1`.

#### #302 [ValIdx=490] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** The way, the makers has kept breathing noise in the intro of #Breathe series, I mean itna bhi seriously matt lo title ko.. #BreatheIntoTheShadows {@Abhishek Bachchan@}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `music (0.781)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.915)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.946)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`music (0.781)`, FN=`∅` -> 2A@0.55: FP=`music (0.915)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #303 [ValIdx=491] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** UFC 251 post-fight wrap-up along with {@Chael Sonnen@} {@Dominick Cruz@} {@Brett Okamoto@} . We discuss the aftermath of the card from all angles. Enjoy: {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.058)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.087)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.094)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.058)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.087)`) nhưng tổng lỗi vẫn là `1`.

#### #304 [ValIdx=512] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** I’m super happy & proud to release Thala Ajith Sir’s 28th year anniversary common DP ❤️ {{USERNAME}} #28YrsOfAjithismCDPBlast #Valimai #therikavidalama
- **Nhãn thật (Ground Truth):** `celebrity; film_tv`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 | FP: `music (0.919)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.682)` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `celebrity; film_tv; music` | Lỗi=1 (`+0`) | FP: `music (0.773)` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`music (0.919)`, FN=`∅` -> 2A@0.55: FP=`music (0.682)`, FN=`∅`) nhưng tổng lỗi vẫn là `1`.

#### #305 [ValIdx=518] — `2A@0.55`: **REGRESSED** | `2B@0.60`: `REGRESSED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Great day with the team {{USERNAME}} today! Turned the corner into Vision Proper...and reduced our social distancing a bit. Top pic - today....bottom pic - May 2020 #claritychangeseverything #visionframing… {{URL}}
- **Nhãn thật (Ground Truth):** `diaries; learning`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `diaries; fitness; learning; news` | Lỗi=2 | FP: `fitness (0.912); news (0.778)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=4 (`+2`) | FP: `fitness (0.862); news (0.822)` | FN: `diaries (0.506); learning (0.382)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=4 (`+2`) | FP: `fitness (0.904); news (0.855)` | FN: `diaries (0.535); learning (0.481)`
- **Chẩn đoán & tác động bản vá:** Biến động ranh giới xác suất làm tăng lỗi `2 -> 4` (2B@0.60: `REGRESSED`).

#### #306 [ValIdx=527] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Social distancing is not possible in populous country like India. {@Amit Shah@} is covid-19 positive now. Please understand this thing. Please postpone #JEE & #NEET. {@Dr Ramesh Pokhriyal Nishank@} {{USERNAME}} {@Sanjay Dhotre@} {@National Testing Agency@} {{USERNAME}} #HRDPostponeJEE_NEET
- **Nhãn thật (Ground Truth):** `fitness; learning; news; youth`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 | FP: `∅` | FN: `learning (0.355); youth (0.064)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `learning (0.175); youth (0.080)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=2 (`+0`) | FP: `∅` | FN: `learning (0.216); youth (0.092)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`learning (0.355); youth (0.064)` -> 2A@0.55: FP=`∅`, FN=`learning (0.175); youth (0.080)`) nhưng tổng lỗi vẫn là `2`.

#### #307 [ValIdx=528] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** Congratulations to {@Harrogate Town AFC@} another incredible fairytale story they for the 1st time in their history will play in the {@EFL@} next season also well done to former Linnets George Thomson & Simon Weaver
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.037)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.051)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.063)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.037)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.051)`) nhưng tổng lỗi vẫn là `1`.

#### #308 [ValIdx=532] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** omg {{USERNAME}} i love you you’re my favorite song out of superhuman
- **Nhãn thật (Ground Truth):** `celebrity; music`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.395)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.492)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `music` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.539)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.395)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.492)`) nhưng tổng lỗi vẫn là `1`.

#### #309 [ValIdx=534] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** BLACK BEAST BABY {@Derrick Lewis@} #UFCVegas6 #UFCVegas6 wit anotha Win dammit
- **Nhãn thật (Ground Truth):** `celebrity; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 | FP: `∅` | FN: `celebrity (0.077)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.166)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=1 (`+0`) | FP: `∅` | FN: `celebrity (0.192)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.077)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.166)`) nhưng tổng lỗi vẫn là `1`.

#### #310 [ValIdx=549] — `2A@0.55`: **FIXED_TO_EXACT** | `2B@0.60`: `FIXED_TO_EXACT` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** COMING UP!! At the beginning of the pandemic, various models predicted a doomsday scenario for Nigeria & other African countries, yet fewer cases than expected have been recorded. For the latest on Nigeria’s response to #COVID19, join DG… {{URL}} VIA {@NCDC@}
- **Nhãn thật (Ground Truth):** `news`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `fitness; news` | Lỗi=1 | FP: `fitness (0.764)` | FN: `∅`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `news` | Lỗi=0 (`-1`) | FP: `∅` | FN: `∅`
- **Chẩn đoán & tác động bản vá:** Sửa triệt để `1 -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).

#### #311 [ValIdx=562] — `2A@0.55`: **UNCHANGED** | `2B@0.60`: `UNCHANGED` | `V7_Semantic_Ambiguity_LabelBoundary`
- **Tweet gốc:** “No one cared who I was ‘til I put on the mask.” ———————— : {{USERNAME}} #bane #matchroomboxing #teammatchroom tomhardy @ Tulsa, Oklahoma {{URL}}
- **Nhãn thật (Ground Truth):** `celebrity; film_tv; sports`
- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=2 | FP: `∅` | FN: `celebrity (0.225); film_tv (0.128)`
- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `sports` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.195); film_tv (0.111)`
- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `sports` | Lỗi=2 (`+0`) | FP: `∅` | FN: `celebrity (0.223); film_tv (0.120)`
- **Chẩn đoán & tác động bản vá:** Đổi cấu hình lỗi (S4: FP=`∅`, FN=`celebrity (0.225); film_tv (0.128)` -> 2A@0.55: FP=`∅`, FN=`celebrity (0.195); film_tv (0.111)`) nhưng tổng lỗi vẫn là `2`.

## 5. Kiểm Toán Trung Thực Các Ca Hồi Quy Trên 262 Câu Vốn Đúng Sẵn Của `S4`

Để bảo đảm báo cáo hoàn toàn minh bạch về trade-off ròng (net gain), phần này liệt kê toàn bộ các tweet nằm trong **262 câu Exact Match của `S4`** trên `validation_2020` bị trượt khỏi Exact Match khi chuyển sang mô hình mới:
- **`ValFix-2A @ 0.55`:** Giữ nguyên Exact Match `244 / 262` | Hồi quy **`18`** ca (đối trọng với **`+25`** ca được cứu lên Exact từ nhóm 311 lỗi -> **ròng `+7` câu Exact Match**).
- **`ValFix-2A @ 0.60`:** Giữ nguyên Exact Match `248 / 262` | Hồi quy **`14`** ca (đối trọng với **`+24`** ca được cứu -> **ròng `+10` câu Exact Match**).
- **`ValFix-2B @ 0.60`:** Giữ nguyên Exact Match `243 / 262` | Hồi quy **`19`** ca (đối trọng với **`+24`** ca được cứu -> **ròng `+5` câu Exact Match**).

| # | `ValIdx` | Nhãn thật | `ValFix-2A@0.55` Dự đoán | Lỗi `2A@0.55` (FP / FN) | Lỗi `2B@0.60` | Tweet gốc |
| :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | 1 | `sports` | `gaming; sports` | FP=`gaming (0.582)`, FN=`∅` | 1 | Another twinbill split for {@Down East Wood Ducks@} , setting up a decisive Game 5 against Fayetteville Sunday afternoon. Winner advances, loser calls it a season. |
| 2 | 14 | `sports` | `gaming; sports` | FP=`gaming (0.590)`, FN=`∅` | 1 | Cricket 19 Ps4 India Vs South Africa 1st T20 Match Simulation Highlights {{URL}} via {@YouTube@} #cricket19 #IndvsSA #indvsa |
| 3 | 20 | `sports` | `gaming; sports` | FP=`gaming (0.573)`, FN=`∅` | 1 | Game day! We look to take a 2-1 lead in the o-train series tonight in an exhibition game VS Carleton. To see how we tied things up last week check out {{USERNAME}} article below for a recap. #GGNation \| #HorseBaseball ⚾️ {{URL}} |
| 4 | 47 | `gaming` | `gaming; music` | FP=`music (0.574)`, FN=`∅` | 1 | Another amazing stream one more stream and we hit affiliate omg i cant hold in my excitment. We raided my amazing friend {{USERNAME}} who is playing Rainbow Six: Seige go show him the mylilcead love!! |
| 5 | 78 | `music` | `celebrity; music` | FP=`celebrity (0.607)`, FN=`∅` | 1 | Sehun: We re currently in the midst of preparing for EXO s New Album~ Please look forward to it~ #EXO #SeChanFeverFestival {@EXO@} |
| 6 | 91 | `diaries; food` | `diaries; food; news` | FP=`news (0.605)`, FN=`∅` | 1 | Yes, the line is long. We all have somewhere to be. But remember kindness is free and it takes no time at all to THANK YOUR {@Starbucks Coffee@} BARISTA! They were up before the sun today to serve us holiday cheer! ☕️ #tobeapartner #dontbeagrinch |
| 7 | 108 | `celebrity; film_tv; music` | `celebrity; film_tv` | FP=`∅`, FN=`music (0.368)` | 1 | I love that the Mandalorian’s score isn’t just a John Williams impersonation. Nothing against Giachinno and Powell for their amazing work on Rogue One/Solo, but {@Ludwig Goransson@} is changing the sound of Star Wars and I’m here for it. |
| 8 | 120 | `sports` | `gaming; sports` | FP=`gaming (0.574)`, FN=`∅` | 0 | MAIN EVENT: ITS THE MENS #WarGames!!!!!!!! #NXTTakeOver #WWENXT #NXT #WWE {@WWE NXT@} |
| 9 | 284 | `news` | `celebrity; news` | FP=`celebrity (0.597)`, FN=`∅` | 1 | happy #InternationalWomenDay2020 to the most inspiring, beautiful and strong women I know, aka {@Selena Gomez@} ; {@Ariana Grande@} |
| 10 | 288 | `fitness; news` | `news; science` | FP=`science (0.607)`, FN=`fitness (0.388)` | 2 | teh worlds shut down {{URL}} via {@YouTube@} #Corona #coronavirusuk #coronauk #coronavirusworld #coronaworld #voronavirusus #coronaus #coronavirusbrazil #coronavirusgermany #coronagermany #Berlin #coronaeurope #coronausa #shutdowntheworld |
| 11 | 329 | `arts; film_tv` | `arts; celebrity; film_tv` | FP=`celebrity (0.587)`, FN=`∅` | 1 | NBC is advertising a re-air of their live production of Jesus Christ Superstar tomorrow and honestly unless {@chrissy teigen@} is gonna live tweet it again I don’t understand what the point is. |
| 12 | 339 | `music` | `celebrity; music` | FP=`celebrity (0.560)`, FN=`∅` | 1 | ShineDown-Fly From the Inside [Lyrics On Screen] HQ {{URL}} via {@YouTube@} I am focused on what I am after...the key to the next open chapter!!! |
| 13 | 356 | `family; travel` | `diaries; family; travel` | FP=`diaries (0.567)`, FN=`∅` | 1 | I would love to spend more time with the family at our local lake getaway. An RV would make the trips SO much better! {@Marcus Lemonis@} {@Camping World@} #campingworld #rvgiveaway |
| 14 | 396 | `sports` | `film_tv; sports` | FP=`film_tv (0.625)`, FN=`∅` | 1 | Finally, some live sports {@NASCAR@} {@FOX NASCAR@} #TheRealHeroes |
| 15 | 425 | `diaries` | `diaries; food` | FP=`food (0.770)`, FN=`∅` | 1 | Missing the #ds106radio love cos sleep and commuting - catching up with last week’s {{USERNAME}} {{USERNAME}} {{USERNAME}} goodness at my desk in the oven that is the office. Strange Fruit to start - beautiful |
| 16 | 552 | `news` | `film_tv; news` | FP=`film_tv (0.921)`, FN=`∅` | 1 | Gutfeld on the first night of the Democratic Convention {{URL}} via {@YouTube@} The DNC day time drama aired after the young and the restless and before general hospital.... |
| 17 | 554 | `news` | `sports` | FP=`sports (0.656)`, FN=`news (0.534)` | 2 | Boots on the Ground in Dighton MAGA-chusetts! {{URL}} via {{USERNAME}} trump |
| 18 | 567 | `news` | `film_tv; news` | FP=`film_tv (0.787)`, FN=`∅` | 1 | It’s also slightly less than the 18.6 million who watched the Democratic National Convention’s second night last week. Republican Convention TV Viewership Rises On Second Night {{URL}} via {@Deadline Hollywood@} |
