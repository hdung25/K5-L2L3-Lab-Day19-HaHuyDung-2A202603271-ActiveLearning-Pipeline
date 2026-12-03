# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26s.pt` (trọng số COCO tiền huấn luyện, giữ cố định cho `baseline`, `round0`, `round1` và `round2` cùng cấu hình chuẩn `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (10 ảnh/đoạn ghi từ `R04`, `R05`, `R06`; có 4 ảnh không chứa vật đạt ngưỡng 16 px là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`, vẫn được đánh dấu Đã duyệt với 0 box). Tổng cộng **103 box** gồm:
  - `car`: **85 box**
  - `truck`: **7 box**
  - `pedestrian`: **11 box**
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `tools/al.py init --seed 42` để lấy mẫu phân tầng (stratified round-robin) trải đều trên toàn bộ **7 đoạn ghi** trong pool (`R01`: 3 ảnh, `R02`: 3 ảnh, `R03`: 3 ảnh, `R07`: 3 ảnh, `R08`: 3 ảnh, `R09`: 3 ảnh, `R10`: 2 ảnh), đảm bảo mọi ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train khởi đầu không bị dồn vào 4 đoạn ghi dài (`R01, R03, R07, R08`) mà vẫn bao phủ cả 3 đoạn ghi ngắn/hiếm (`R02, R09, R10`) vốn chứa nhiều bối cảnh giao lộ, ánh sáng chiều và người đi bộ, đồng thời có đủ cả 3 lớp (`car`: 34, `truck`: 4, `pedestrian`: 5).
- **Quy ước tôi tự thêm khi gán nhãn:**
  - **Rơ-moóc khung lưới và biển mũi tên công trường kéo sau xe** (`d19_007.jpg`, `d19_047.jpg`, `d19_137.jpg`, `d19_191.jpg`, `d19_219.jpg`, `d19_230.jpg`, `d19_258.jpg`, `d19_264.jpg`): bỏ hẳn phần khung lưới/thùng kéo và biển mũi tên công trường có bánh xe; chỉ gán xe kéo nếu nhìn thấy đủ rõ để nhận ra lớp.
  - **Xe đầu kéo có thùng rơ-moóc** (`d19_168.jpg`): chỉ kéo box ôm sát phần cabin đầu kéo (`truck`), cắt bỏ phần thùng rơ-moóc phía sau theo đúng guideline.
  - **Phân biệt pickup và truck** (`d19_037.jpg`, `d19_084.jpg`, `d19_184.jpg`, `d19_212.jpg`, `d19_220.jpg`, `d19_258.jpg`, `d19_129.jpg`, `d19_219.jpg`, `d19_230.jpg`): mọi xe pickup thùng thấp tiêu chuẩn (kể cả có giá chở hàng dạng khung hở như ở `d19_037.jpg`) đều gán nhất quán là `car`; chỉ gán `truck` khi có thùng chuyên dụng/hộp dụng cụ cao hơn cabin (như xe công trình ở `d19_070.jpg`).
  - **Người đạp xe và người ngồi trong xe** (`d19_037.jpg`, `d19_253.jpg`): loại bỏ triệt để người ngồi trong cabin pickup (`d19_037.jpg`) và người đang ngồi trên yên đạp xe đạp (`d19_253.jpg`).
  - **Vật bị cắt sát mép ảnh hoặc chìm trong bóng râm** (`d19_084.jpg`, `d19_115.jpg`, `d19_170.jpg`, `d19_205.jpg`): chỉ gán khi vẫn nhận diện rõ lớp xe/người và phần nhìn thấy đạt chiều cao ≥ 16 px; bỏ các mảng tối không rõ hình dạng hoặc vật thể gây nhiễu như trụ phân cách (`d19_088.jpg`), biển báo gỗ (`d19_272.jpg`), gốc cây (`d19_042.jpg`).

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.765 | 0.840 | 0.864 | 0.852 | 0.936 | 0.423 | 0.936 |
| round0 | 20 | 0.833 | 0.925 | 0.835 | 0.878 | 0.951 | 0.651 | 0.897 |
| round1 | 35 | 0.893 | 0.902 | 0.893 | 0.898 | 0.965 | 0.869 | 0.844 |
| round2 | 50 | 0.878 | 0.894 | 0.903 | 0.899 | 0.984 | 0.804 | 0.845 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 22 / 40 / 1 / 12 / 7 | `d19_177.jpg` (uncertainty `0.8047`, 7 box): hàng xe đỗ chồng lấp liên tiếp kết hợp người đi bộ trong bóng râm đậm bên phải; `d19_258.jpg` (`0.7515`): có đồng thời xe pickup trắng cỡ lớn (dễ phân vân giữa `car` và `truck`) và rơ-moóc khung lưới lớn chiếm trung tâm ảnh. |
| round2 | 15 / 15 | 16 / 20 / 1 / 1 / 6 | `d19_264.jpg` (uncertainty `0.7117`, 4 box): rơ-moóc lưới lớn che khuất một phần xe con và xe tải thùng phía sau khiến độ tin cậy dao động quanh 0,5; `d19_086.jpg` (`0.6314`, 8 box): cảnh ngược sáng hoàng hôn với nhiều xe chồng lấp và xe tải thùng nằm sát dãy xe con. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - So với `baseline` COCO chưa huấn luyện (`mAP50 = 0.765`, `F1 = 0.852`), tất cả các vòng sau khi huấn luyện trên nhãn theo guideline đều tăng mạnh và ổn định: `round0` đạt `mAP50 = 0.833` (`+0.068`), `round1` đạt đỉnh `mAP50 = 0.893` (`+0.128`), và `round2` đạt `mAP50 = 0.878` (`+0.113`) với **Recall cao nhất (`0.903`)** và **F1 cao nhất (`0.899`)**.
  - Theo từng lớp (so sánh `baseline` → `round2`):
    - `car`: `0.936` → `0.984` (`+0.048`, tăng đơn điệu qua mọi vòng; `TP` tăng từ `73/85` lên `80/85`, `FN` giảm từ `12` xuống `5`).
    - `truck`: `0.423` → `0.804` (`+0.381`, đạt đỉnh `0.869` ở `round1`; `FP` giảm mạnh từ `10` ở baseline xuống còn `3`).
    - `pedestrian`: `0.936` → `0.845` (`-0.091`; `TP` từ `11/11` xuống `8/11`, `FP` giữ ở mức `2`).
  - Hiệu quả thực tế của pre-label cũng cải thiện rõ rệt: từ `round1` sang `round2`, số box bị model bỏ sót phải vẽ thêm giảm mạnh từ **12 box** xuống chỉ còn **1 box** trên 15 ảnh khó.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất: `truck` (`+0.381` AP50 so với baseline, `+0.446` ở `round1`).** Nguyên nhân chính là sự lệch định nghĩa giữa COCO và guideline Day 19: model COCO gốc thường gán xe pickup tiêu chuẩn, rơ-moóc và đôi khi xe buýt/SUV lớn vào `truck` (tạo tới `10 FP` ở baseline trên chỉ `7 GT`). Khi được học nhất quán rằng pickup chuẩn thuộc `car` và bỏ rơ-moóc, số `FP` của `truck` giảm 70%, kéo AP50 tăng vọt.
  - **Kém nhất so với baseline: `pedestrian` (`0.936` → `0.845`).** Nguyên nhân là dữ liệu mất cân bằng lớp rất mạnh: trong 50 ảnh train tích lũy đến `round2`, chỉ có tổng cộng **14 box `pedestrian`** (5 ở `round0`, 6 ở `round1`, 3 ở `round2`) so với 131 box `car`. Khi fine-tune đầu phân loại với ít mẫu người đi bộ (đặc biệt thiếu các mẫu nhỏ ở mép ảnh hoặc gần người đi xe đạp), model bị suy giảm nhẹ khả năng khái quát hóa vốn có từ COCO cho lớp `pedestrian`.

- **Lỗi theo ID ảnh (phân tích trên `round2`, ngưỡng `conf >= 0.25`, `IoU >= 0.50`):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_024.jpg` (lớp `pedestrian`, box GT `[5.8, 153.8, 14.8, 175.4]`, cao `21.6 px`, rộng chỉ `9 px`): người đi bộ đứng sát mép trái ảnh với dáng hẹp ngang và độ tương phản thấp so với nền tối, khiến điểm tin cậy dự đoán rơi dưới ngưỡng `0.25`.
    - `d19_170.jpg` (lớp `car`, 2 box GT `[281.4, 143.9, 318.8, 165.2]` và `[357.0, 148.8, 397.1, 173.2]`): hai xe con đỗ sâu bên phải, một xe bị tán cây che khuất phần lớn thân xe và một xe chìm trong bóng râm đậm, làm đặc trưng biên xe yếu.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_253.jpg` (lớp `pedestrian`, dự đoán `conf = 0.796` tại `[438.2, 121.6, 468.0, 183.8]`): model nhận nhầm **người đang đạp xe đạp** sát mép phải là `pedestrian`. Giả thuyết: trọng số COCO tiền huấn luyện vốn gán mọi người (kể cả cyclist) là `person`, còn tập train 50 ảnh hầu như không có mẫu âm tính "người đang đạp xe" để đầu phát hiện học cách loại trừ theo guideline.
    - `d19_184.jpg` (lớp `truck`, dự đoán `conf = 0.699` tại `[1.4, 130.2, 24.9, 174.5]`): model nhận nhầm phần đuôi một chiếc **xe buýt/shuttle** bị cắt ở mép trái là `truck` vì cấu trúc thân hộp lớn gần giống xe tải thùng.
    - Ngoài ra, ở `d19_168.jpg`, model dự đoán box `truck` (`conf = 0.439`, `[82.4, 148.6, 136.0, 182.2]`) bao trùm sang cả thùng rơ-moóc phía sau thay vì chỉ ôm cabin đầu kéo (`[73.3, 148.9, 110.0, 190.7]`), làm `IoU < 0.50` và gây ra đồng thời 1 FP + 1 FN.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, tôi lấy mẫu phân tầng đều trên cả 7 đoạn ghi nên có nhiều cảnh đường thoáng (4/20 ảnh trống 0 box) và các xe đi đơn lẻ dễ nhận diện.
  - Ngược lại, ở `round1` và `round2`, cơ chế chọn theo độ bất định tập trung mạnh vào các cảnh khó có mật độ vật thể cao, ngược sáng hoàng hôn, chồng lấp nhiều xe (`R03`, `R01`, `R08`) và đặc biệt là các khung hình chứa **rơ-moóc khung lưới, xe tải thùng và pickup cỡ lớn** (`R07` chiếm 3 ảnh ở `round1` và 4 ảnh ở `round2`), với điểm bất định giảm dần từ đỉnh `0.8047` (`round1`) xuống `0.7117` (`round2`) khi model tự tin hơn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Quy mô bộ test nhỏ (30 ảnh, tổng 103 box), đặc biệt hai lớp thiểu số chỉ có **7 box `truck`** và **11 box `pedestrian`**. Do đó phương sai phép đo rất lớn: chỉ cần 1 box `truck` thay đổi trạng thái đúng/sai (như ở `d19_168.jpg` hoặc `d19_272.jpg`) đã làm `AP50 truck` dao động khoảng `0.06 - 0.14` (giải thích việc `AP50 truck` giảm từ `0.869` ở `round1` xuống `0.804` ở `round2` dù `AP50 car` và `F1` tổng đều tăng).
  - Toàn bộ ảnh test chỉ đến từ 3 đoạn ghi (`R04, R05, R06`) trong cùng điều kiện ban ngày, khô ráo của tập Udacity, nên chỉ số chưa phản ánh độ bền của model trong điều kiện ban đêm, trời mưa, hay góc camera khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau **vòng 2 (`round2`, 50 ảnh train)** vì đã hoàn thành đầy đủ lộ trình 3 phase huấn luyện theo yêu cầu bài lab, `AP50 car` đã đạt rất cao (`0.984`), `F1` đạt `0.899`, và tốc độ cải thiện bắt đầu bão hòa (thể hiện qua `mAP50` dao động nhẹ `0.893` → `0.878` do nhiễu trên tập test nhỏ).
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` kết hợp **lọc ưu tiên theo lớp thiểu số** (chủ động bổ sung các ảnh có `pedestrian`, `truck` và mẫu âm tính khó như người đi xe đạp, xe buýt, rơ-moóc kéo); (2) mở rộng bộ kiểm thử nội bộ (validation set) thêm ảnh từ nhiều điều kiện ánh sáng hơn để đánh giá ổn định hơn trước khi quyết định dừng; và (3) thử nghiệm mở khóa thêm vài tầng cuối của neck/backbone (`freeze` nhỏ hơn 23) trên tập thí nghiệm riêng khi số lượng ảnh train vượt mốc 80–100 ảnh.

---

*Ghi chú sử dụng AI: Bài làm có sử dụng trợ lý AI Antigravity (Gemini) kết hợp mô hình `yolo26x.pt` để hỗ trợ tạo đề xuất khung nhãn ban đầu, kiểm tra đối chiếu chất lượng nhãn trực quan theo guideline, tự động hóa chạy huấn luyện trên Google Colab và tổng hợp phân tích số liệu.*
