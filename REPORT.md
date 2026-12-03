# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh cố định (`data/test/images/`), tổng cộng 105 box gồm `car`: 88, `truck`: 7, `pedestrian`: 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng lệnh khởi tạo tự động `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh trải đều qua các đoạn ghi trong pool (`selections/round0.txt`), không chỉnh sửa hay chọn tay thủ công nhằm đảm bảo tính khách quan và đa dạng bối cảnh cho tập huấn luyện ban đầu.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Tuân thủ nghiêm ngặt hướng dẫn chuẩn trong `docs/GUIDELINE.md`, không bổ sung quy ước ngoại lệ riêng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.684 | 0.827 | 0.771 | 0.798 | 0.849 | 0.385 | 0.819 |
| round0 | 20 | 0.799 | 0.881 | 0.848 | 0.864 | 0.917 | 0.727 | 0.751 |
| round1 | 35 | 0.831 | 0.888 | 0.829 | 0.857 | 0.915 | 0.740 | 0.837 |
| round2 | 50 | 0.814 | 0.879 | 0.895 | 0.887 | 0.925 | 0.714 | 0.802 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 10 / 5 / 10 / 12 | `d19_119.jpg` (uncertainty: `0.9464`, 8 box), `d19_025.jpg` (`0.9454`, 8 box), `d19_167.jpg` (`0.9234`, 5 box), `d19_086.jpg` (`0.9119`, 9 box) — Sau `round0` (mới học trên 20 ảnh ngẫu nhiên), model gặp khó khăn ở các khung hình giao thông đông đúc có nhiều đối tượng chồng lấp hoặc xe tải/xe bán tải dễ nhầm với `car`, khiến độ tin cậy của nhiều box dao động sát ngưỡng `0,5`. |
| round2 | 15 / 15 | 36 / 4 / 0 / 6 / 2 | `d19_177.jpg` (uncertainty: `0.8399`, 5 box), `d19_093.jpg` (`0.7784`, 8 box), `d19_107.jpg` (`0.7549`, 6 box), `d19_048.jpg` (`0.5000`, 0 box) — Model phân vân ở các khung hình có phương tiện đan xen, kích thước nhỏ ở xa (`d19_177.jpg`, `d19_093.jpg`) và chọn thêm 2 khung hình trống không phát hiện được đối tượng nào (`d19_048.jpg`, `d19_061.jpg` có `boxes_conf_005 = 0`, nhận điểm bất định mặc định `0.5000`) để kiểm tra khả năng bỏ sót. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) So với `baseline` (0 ảnh train, mAP50 = `0.684`, F1 = `0.798`), cả ba vòng huấn luyện đều cải thiện rõ rệt hiệu năng trên bộ test. Cụ thể, mAP50 tăng từ `0.684` lên `0.799` ở `round0` (+0,115), đạt đỉnh `0.831` ở `round1` (+0,147) và đạt `0.814` ở `round2` (+0,130). Chỉ số cân bằng F1 đạt mức cao nhất `0.887` ở `round2` (+0,089 so với baseline) nhờ Recall tăng mạnh từ `0.771` lên `0.895` (+0,124) và Precision tăng từ `0.827` lên `0.879` (+0,052).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? 
  - **Cải thiện nhiều nhất:** Lớp `truck` tăng vọt từ AP50 `0.385` (`baseline`) lên `0.727` (`round0`), `0.740` (`round1`) và `0.714` (`round2`) — tăng gần gấp đôi (+0,329 đến +0,355). Trọng số COCO gốc thường phân loại nhầm các dòng xe tải/xe thùng đặc thù trong bộ dữ liệu sang `car`; khi được bổ sung nhãn chuẩn xác qua các vòng train (5 box vòng 0, 9 box vòng 1), model nắm bắt tốt đặc trưng của `truck` (số lỗi đổi lớp giảm từ `5` ở vòng 1 xuống `0` ở vòng 2).
  - **Kém nhất / biến động nhất:** Lớp `pedestrian` gần như đi ngang và dao động qua các vòng (`0.819` ở `baseline` → `0.751` ở `round0` → `0.837` ở `round1` → `0.802` ở `round2`, trong đó `round2` có `recall = 0.70`, bỏ sót 3/10 người đi bộ). Nguyên nhân là số lượng mẫu `pedestrian` trong tập train rất ít (chỉ 5 box vòng 0, 4 box vòng 1, 3 box vòng 2) và người đi bộ có kích thước nhỏ, dễ bị che khuất bởi biển báo hoặc cột đèn.

- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) (trên `round2`, tổng `FP = 13`, `FN = 11`):
  - **Ví dụ bỏ sót (`FN`):** Trên ảnh `d19_253.jpg` (khung hình góc dưới bên phải của `preview.jpg`), model bỏ sót đối tượng `pedestrian` nhỏ đứng gần cột đèn giao thông/vỉa hè bên phải (khu vực có nhiều người đi bộ và vật cản đan xen), và trên ảnh `d19_068.jpg` chỉ phát hiện được 1 box `car` dù mật độ giao thông có thể còn xe ở xa/bị che khuất một phần. Giả thuyết: đối tượng ở xa có diện tích pixel quá nhỏ nên đặc trưng bị mờ khi resize về `640px` và đóng băng backbone (`freeze=23`).
  - **Ví dụ nhận nhầm (`FP`):** Trên ảnh `d19_253.jpg`, model dự đoán trùng hai box khác lớp cho cùng một phương tiện ở tọa độ gần như y hệt (`truck` conf `0.6737` tại `[103.8, 128.4, 141.2, 170.8]` và `car` conf `0.5368` tại `[104.0, 129.0, 140.8, 170.4]`). Tương tự, trên `d19_266.jpg` (khung hình góc dưới bên phải `preview.jpg`), model sinh thêm box `pedestrian` conf `0.3315` ở nhóm người trên vỉa hè bên phải và box `car` conf `0.2892` bao trùm chồng chéo lên vùng xe đang đỗ (`[235.4, 129.7, 332.4, 189.6]`). Giả thuyết: do ngưỡng lọc thấp và sự tương đồng hình dáng giữa xe bán tải/xe tải nhỏ với `car`, model chưa triệt tiêu hoàn toàn các box chồng lấp khác lớp (NMS mặc định chỉ lọc trong cùng một lớp).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
  - Ở `round0`, 20 ảnh được lấy mẫu ngẫu nhiên phân tầng đều theo thời gian (`seed 42`), gồm nhiều khung hình thông thoáng, ít đối tượng (tổng 53 box, trung bình `2,65` box/ảnh).
  - Ngược lại, ở `round1` và `round2`, cơ chế Active Learning chủ động chọn các khung hình có độ bất định cao (confidence gần `0,5` hoặc 0 box), tập trung vào bối cảnh giao thông phức tạp, nhiều phương tiện chồng lấp ở `round1` (74 box / 15 ảnh, trung bình `4,93` box/ảnh) và các ca biên khó nhận diện ở `round2` (46 box / 15 ảnh, trung bình `3,07` box/ảnh, kèm 2 ảnh 0 box). Nhờ học từ các ca khó này, tỷ lệ box model dự đoán giữ nguyên tăng từ `49/76` (~64,5%) ở vòng 1 lên `36/42` (~85,7%) ở vòng 2 và lỗi đổi lớp giảm về `0`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?
  - Cỡ mẫu test nhỏ (30 ảnh, 105 box) và mất cân bằng lớp nghiêm trọng (`car` chiếm 88 box, trong khi `truck` chỉ có 7 box và `pedestrian` có 10 box) khiến AP50 của `truck` và `pedestrian` biến động mạnh chỉ với 1–2 dự đoán đúng/sai (ví dụ chỉ 1 FP hay FN ở `truck` đã làm AP50 thay đổi đáng kể).
  - Ngoài ra, 30 ảnh chỉ trích từ 3 đoạn ghi cố định nên chưa đại diện cho đa dạng điều kiện ánh sáng (ban đêm, ngược sáng), thời tiết hay góc máy khác nhau; kết quả tốt trên bộ test này chưa phản ánh đầy đủ độ ổn định khi triển khai thực tế.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?
  - Tôi dừng ở **vòng 2 (`round2`)** vì đã hoàn thành đầy đủ quy trình chuẩn 2 vòng Active Learning theo yêu cầu bài lab (tổng 50 ảnh huấn luyện), chỉ số tổng hợp F1 đạt đỉnh `0.887` và chất lượng nhãn gợi ý đã ổn định (85,7% box giữ nguyên, 0 lỗi đổi lớp).
  - Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp **vòng 3 (`round3`)** trên 15 ảnh đã được gợi ý sẵn trong `selections/round3.txt` (`d19_008.jpg`, `d19_245.jpg`, `d19_142.jpg`...) để kiểm tra xem mAP50 có vượt qua mức đỉnh `0.831` của `round1` hay không; (2) áp dụng Class-Agnostic NMS hoặc tinh chỉnh ngưỡng confidence riêng cho từng lớp nhằm loại bỏ lỗi dự đoán đè hai lớp (`car` và `truck`) lên cùng một vật thể như ở `d19_253.jpg` và `d19_070.jpg`.
