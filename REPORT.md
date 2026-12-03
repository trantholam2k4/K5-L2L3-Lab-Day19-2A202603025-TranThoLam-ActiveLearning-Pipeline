# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số pretrained COCO, huấn luyện 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, tổng 86 box gồm `car`: 72, `truck`: 8, `pedestrian`: 6.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy lệnh `python tools/al.py init --seed 42` để lấy mẫu ngẫu nhiên trải đều qua các đoạn ghi trong `data/pool/images/`, đảm bảo các khung hình trong cùng một đoạn ghi cách nhau tối thiểu 3 giây nhằm tránh trùng lặp bối cảnh và tạo tập khởi đầu đại diện.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ nghiêm ngặt ngưỡng chiều cao box tối thiểu $\ge 16\text{ px}$ (loại bỏ các đối tượng quá nhỏ ở xa như trên `d19_024.jpg`, `d19_035.jpg`, `d19_267.jpg`) và loại bỏ các box chồng lấn trùng lặp có $\text{IoU} > 0,85$ giữa các lớp.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.678 | 0.684 | 0.779 | 0.728 | 0.784 | 0.305 | 0.944 |
| round0 | 20 | 0.632 | 0.793 | 0.802 | 0.798 | 0.834 | 0.222 | 0.841 |
| round1 | 35 | 0.618 | 0.691 | 0.779 | 0.732 | 0.777 | 0.200 | 0.878 |
| round2 | 50 | 0.655 | 0.705 | 0.779 | 0.740 | 0.781 | 0.300 | 0.882 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 10 / 42 / 3 / 18 / 8 | `d19_051.jpg`, `d19_124.jpg` — các phương tiện có kích thước lớn hoặc nằm gần nhau gây chồng lấn dự đoán giữa lớp `car` và `truck` (nhiều cặp box trùng $\text{IoU} > 0,90$). |
| round2 | 15 / 15 | 10 / 23 / 3 / 6 / 12 | `d19_129.jpg`, `d19_199.jpg` — xuất hiện nhiều xe di chuyển nối đuôi hoặc che khuất một phần khiến độ tin cậy dự đoán dao động quanh ngưỡng 0,5 và chồng lấn box giữa các lớp. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` (`mAP50 = 0.678`, `F1 = 0.728`), model sau 2 vòng active learning (`round2`, 50 ảnh train) đạt `mAP50 = 0.655` (thấp hơn `0.023`), nhưng **Precision** cải thiện từ `0.684` lên `0.705` và **F1** tăng từ `0.728` lên `0.740` (đạt đỉnh `F1 = 0.798` tại `round0`). Nguyên nhân chính là trọng số COCO gốc dự đoán cả những phương tiện rất nhỏ ở xa (vốn bị loại khỏi ground-truth test theo quy tắc $\ge 16\text{ px}$), trong khi model fine-tune học được giới hạn kích thước nên giảm dự đoán dư thừa (FP).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện rõ nhất qua các vòng AL:** `truck` (tăng từ `0.222` ở `round0` và `0.200` ở `round1` lên `0.300` ở `round2`, tiệm cận mức `0.305` của baseline) và `pedestrian` (tăng đều qua cả 3 vòng: `0.841 → 0.878 → 0.882`). Do ở `round0` số mẫu của hai lớp này rất ít (`truck` 4 box, `pedestrian` 2 box), các vòng chọn mẫu bất định đã bổ sung thêm nhiều mẫu khó giúp model học lại đặc trưng tốt hơn.
  - **Kém nhất:** `truck` (`AP50 = 0.300`) do số lượng mẫu trong cả tập test (8 box) lẫn tập train đều rất ít so với `car`, đồng thời hình dáng xe tải nhỏ/bán tải dễ gây nhầm lẫn đặc trưng với `car` khi đóng băng backbone (`freeze=23`).
- **Lỗi theo ID ảnh:**
  - *Ví dụ bỏ sót (FN):* Trên `d19_184.jpg` (khung hình dưới-trái trong `preview.jpg`), cụm xe xếp hàng ở làn bên trái có xe nằm sát nhau và bị che khuất một phần khiến model bỏ sót khung nhãn ground-truth (box xanh lá không có box đỏ chồng khớp)[cite: 2].
  - *Ví dụ nhận nhầm (FP):* Trên `d19_024.jpg` (khung hình trên-trái trong `preview.jpg`), model dự đoán dư 2 box `car` màu đỏ ở phía bên phải ngã tư trong khi ground-truth không có nhãn do vật thể bị che khuất/nằm ngoài tiêu chí gán nhãn; ngoài ra trên `d19_253.jpg` (dưới-phải), model dự đoán thêm box `pedestrian` ở mép phải cho người đi xe đạp[cite: 2].
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 được lấy ngẫu nhiên đều theo thời gian nên nhiều khung hình thông thoáng, ít đối tượng (trung bình `1,75` box/ảnh ở `round0`). Ngược lại, ảnh model chọn ở `round1` và `round2` tập trung vào các khung hình đông phương tiện, nhiều xe chồng lấn hoặc có xe tải/người đi bộ ở vị trí khó (trung bình `4,87` box/ảnh ở `round1` và `3,60` box/ảnh ở `round2`), nơi độ tin cậy dự đoán gần `0,5`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Quy mô bộ test nhỏ (30 ảnh) và chỉ lấy từ 3 đoạn ghi khiến bối cảnh (góc camera, ánh sáng, mật độ giao thông) bị cố định; đặc biệt lớp `truck` (8 box) và `pedestrian` (6 box) có mẫu rất ít nên chỉ cần model đoán đúng hoặc sai lệch 1–2 box là chỉ số `AP50` của lớp đó đã biến động mạnh, chưa phản ánh đầy đủ khả năng tổng quát hóa ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở `round2` (tổng 50 ảnh train) vì đã hoàn thành đủ các vòng tiêu chuẩn của bài thực hành và chỉ số `mAP50` đã phục hồi rõ rệt từ `0.618` lên `0.655`. Nếu có thêm hai giờ, tôi sẽ thực hiện tiếp `round3` kết hợp rà soát thủ công kỹ hơn các nhãn lớp `truck` và `pedestrian` (những lớp đang thiếu mẫu), sau đó thử mở khóa một phần các tầng cuối của backbone (giảm `freeze`) để model phân biệt tốt hơn giữa `car` và `truck`.