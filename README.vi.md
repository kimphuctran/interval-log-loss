# Chặn phần tổn thất logarit tăng thêm trên từng khoảng khi dự báo chuỗi

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Kim Duc Tran · Kim Phuc Tran

[Kết quả](https://kimphuctran.github.io/interval-log-loss/?lang=vi) · [Mô phỏng](https://kimphuctran.github.io/interval-log-loss/?lang=vi#sandbox) · [Colab](https://colab.research.google.com/github/kimphuctran/interval-log-loss/blob/master/Interval_Bounds_Colab.ipynb) · [Tái lập](REPRODUCTION.md)

Mô hình có thể giảm tổn thất trung bình nhưng vẫn gán xác suất rất thấp cho một đoạn ngắn. Bộ lọc giới hạn phần tổn thất tăng thêm tích lũy trên mọi khoảng liên tiếp và dành một ngân sách riêng cho các token chứa chữ số.

[![Qwen2.5 · GSM8K](assets/preview.png)](https://kimphuctran.github.io/interval-log-loss/?lang=vi)

## Đọc một dự báo đã ghi lại

Tại bước 23, mô hình hỗn hợp Bayes tích lũy thêm 5,099 nat kể từ bước 17. Với bộ lọc kết hợp, mức tăng lớn nhất trên các khoảng kết thúc tại bước này là 0,389 nat. Ví dụ được chọn vì có mức tăng toàn cục lớn nhất của hỗn hợp Bayes trong nhóm 120 đoạn. Đổi mô hình hoặc ngữ liệu để xem tần suất vượt ngưỡng. Có thể xuất 45 bản tổng hợp ra CSV.

Mỗi tổ hợp giữa Pythia-70M, SmolLM2-135M, Qwen2.5-0.5B và ba nguồn gồm WikiText-2, câu hỏi GSM8K, phần đầu truyện LAMBADA có 120 đoạn với 32 mục tiêu được chấm điểm mỗi đoạn. Một đoạn được tính tối đa một lần cho mỗi cột.

| Phương pháp | Vượt ngưỡng chung trên 1.080 đoạn | Vượt ngưỡng chữ số trên 502 đoạn |
| --- | ---: | ---: |
| Phát lại | 485 | 156 |
| Hỗn hợp Bayes | 81 | 67 |
| Hiệu chỉnh nhiệt độ | 495 | 63 |
| Co giãn theo tia | 0 | 0 |
| Bộ lọc kết hợp | 0 | 0 |

Bộ lọc kết hợp giảm tổn thất trung bình so với mô hình gốc ở 7 trong 9 phép so sánh. Năm khoảng bootstrap ghép cặp vẫn nằm hoàn toàn dưới 0 sau hiệu chỉnh Bonferroni. Trong [thử nghiệm bổ sung](compare/README.md), phép chiếu KL có tổn thất trung bình thấp hơn trên từng mô hình nhưng đảo chiều một số thay đổi đề xuất. Bộ lọc giữ nguyên chiều thay đổi. Một sai lệch nhỏ ở lô Qwen đầu tiên vẫn chưa giải thích được.

## Thay đổi ngân sách

[![7 → 7 → 2](assets/simulator.png)](https://kimphuctran.github.io/interval-log-loss/?lang=vi#sandbox)

Chọn 7 hai lần rồi chọn 2. Tổn thất trên 7 tiêu hao cả hai ngân sách, còn mức cải thiện trên 2 hoàn lại một phần. Năm xác suất này chỉ dùng minh họa. Với token quan sát y, tổn thất tăng thêm là `ln(p(y) / q(y))`, trong đó p là xác suất tham chiếu và q là dự báo. Mỗi nhóm theo dõi mức tăng lớn nhất, lấy tối thiểu bằng 0, trên các khoảng kết thúc tại đây. Ngân sách còn lại xác định sàn xác suất cho bước tiếp theo. Khối lượng xác suất giải phóng được phân bổ theo tỷ lệ các mức tăng đề xuất.

Chặn chỉ áp dụng cho tổn thất logarit trên cùng lịch sử. Chặn này không bảo đảm tính đúng của dữ kiện, phép tính hay chất lượng văn bản sinh ra. Cắt bớt phân phối sau đó có thể vi phạm các mức sàn.

## Chạy tại máy

Mở [trang cục bộ](docs/index.html) khi ngoại tuyến. Dùng Python 3.12 từ thư mục gốc để kiểm tra kết quả và tạo lại dữ liệu.

```bash
python -m pip install numpy pandas scipy matplotlib
python verify_all.py
python build_metrics.py
```

[NumPy](src/interval.py) · [Ví dụ](REPRODUCTION.md#try-the-filter) · [Số liệu](recorded/) · [Bootstrap](recorded/summary/bootstrap.csv) · [Nhiệt độ](thermal/README.md) · [Từ cuối](lastword/README.md) · [Lịch sử dài](longrun/README.md)

Kim Duc Tran là tác giả thứ nhất và Kim Phuc Tran là tác giả liên hệ. [Trích dẫn](CITATION.cff)
