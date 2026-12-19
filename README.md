# Dự đoán và giải thích quyết định phê duyệt khoản vay

Nhóm 13 nghiên cứu cách dự đoán và giải thích quyết định phê duyệt khoản vay trên 50.000 hồ sơ mô phỏng, gồm 20 cột trong tệp `Loan_approval_data_2025.csv`. Nhãn biểu thị quyết định duyệt hoặc từ chối. Dữ liệu không cho biết kết quả trả nợ sau giải ngân.

## Chạy nhanh trên Windows

Mở PowerShell ở thư mục có `requirements.txt`. Môi trường đã kiểm tra dùng Python 3.13.12. Chỉ nạp tệp joblib từ nguồn tin cậy. Có thể tự huấn luyện lại bằng các lệnh ở phần sau.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run BaiThiKetThuc/code/app.py
```

Gói ZIP có sẵn mô hình và bảng tra cứu. Trên nhánh Git, chạy thêm lệnh sau trước khi mở ứng dụng lần đầu để tạo hai tệp kiểm tra bổ sung tại máy. Lệnh này huấn luyện lại các mô hình đối chứng theo cấu hình đã lưu và tính TreeSHAP trên Test.

```powershell
.\.venv\Scripts\python.exe BaiThiKetThuc/code/audit.py
```

Thẻ 1 cho phép nhập một hồ sơ mô phỏng. Thẻ 2 đối chiếu các mô hình và đồ thị toàn cục. Thẻ 3 so sánh kết quả theo tuổi và nghề nghiệp. Thẻ 4 tra cứu 7.500 hồ sơ Test bằng mã. Thử CUST126834 và CUST143012. Với hồ sơ thứ nhất, xác suất 62,34% không đổi khi quyết định chuyển từ duyệt sang từ chối. Thẻ 5 đối chiếu mô tả Kaggle với CSV và thử điều kiện DTI trên tập Test.

## Tái lập từ dữ liệu

Trong môi trường đã cài thư viện ở trên, chạy lần lượt các lệnh dưới đây. Không cần chạy lại phần này mỗi lần trình diễn. Các bước sẽ ghi lại tệp mô hình, JSON, biểu đồ, macro và notebook.

```powershell
.\.venv\Scripts\python.exe BaiThiKetThuc/code/run_experiments_final.py --jobs 4
.\.venv\Scripts\python.exe BaiThiKetThuc/code/run_xai_fairness.py
.\.venv\Scripts\python.exe BaiThiKetThuc/code/audit.py
.\.venv\Scripts\python.exe BaiThiKetThuc/code/generate_report_macros.py
.\.venv\Scripts\python.exe BaiThiKetThuc/code/check_report.py
.\.venv\Scripts\python.exe BaiThiKetThuc/code/generate_notebooks_final.py
```

Các notebook đọc kết quả đã tạo và minh họa từng bước, không thay thế hai chương trình thực nghiệm chính. Nếu Jupyter đang dùng môi trường khác, chọn kernel Python của môi trường vừa cài. Thời gian chạy thay đổi theo máy.

## Biên dịch báo cáo

Trong thư mục `BaiThiKetThuc/Nhom13_bao_cao_cuoi_ky`, chạy `xelatex Nhom13_bao_cao_cuoi_ky.tex` đến khi các tham chiếu ổn định, hoặc `tectonic --untrusted Nhom13_bao_cao_cuoi_ky.tex`. Tệp `results.tex`, logo và thư mục ảnh phải có mặt. Để dùng Overleaf, tạo dự án gồm hai tệp .tex, logo.png và thư mục images chứa 14 PNG rồi chọn XeLaTeX. Kiểm tra tĩnh không thay thế biên dịch.

## Thiết kế và kết quả

- Chia phân tầng với seed 42 thành 35.000 Train, 7.500 Validation và 7.500 Test. Tiền xử lý được học trong từng fold. Kiểm định chéo 5 fold trên Train cho 15 cấu hình, trong đó có 24 tổ hợp tham số cho bước dò HGB. Việc dò tham số và báo cáo CV dùng cùng fold.
- HGB đạt ROC-AUC 0,98343 và Accuracy 92,87% ở ngưỡng 0,50. Logistic gốc đạt 0,94404 và 86,65%. Gradient Boosting chuẩn đạt 0,98259 và 92,65%. HGB sửa 652 lỗi Logistic và gây thêm 186 lỗi.
- Kịch bản phạt FP gấp 5 lần FN. Lưới ban đầu trên Validation chọn 0,85. Trên Test, số FP từ 286 còn 64, số FN từ 249 lên 792 và điểm phạt từ 1.679 còn 1.112. Lưới mịn trên Validation chọn 0,82, chỉ dùng để khảo sát. Đây là điểm phạt giả định.
- PI và SHAP của HGB có Spearman 0,9061, trùng 5 biến đầu. Các phép hoán vị trước và sau khi tạo biến dẫn xuất trả lời hai câu hỏi khác nhau. PDP và ICE được tính trên dữ liệu sau tạo biến, không cho biết tác động nhân quả.
- Tỷ số tỷ lệ dự đoán duyệt thấp nhất so với cao nhất giữa các nhóm tuổi giảm từ 0,396 xuống 0,307 khi tăng ngưỡng từ 0,50 lên 0,85. Chênh lệch TPR tăng từ 0,118 lên 0,259.

## Tệp đối chiếu

- `models/final_experiment_summary.json` chứa kết quả 15 cấu hình, tìm kiếm lưới, hiệu chuẩn và ngưỡng.
- `models/xai_fairness_summary.json` chứa PI, PDP/ICE, SHAP, độ nhất quán và phân tích theo nhóm.
- `models/audit.json` lưu ví dụ nhân ma trận, lỗi theo cặp, đối chứng 16 biến, lưới ngưỡng mịn, PI trước và sau tạo biến và chênh lệch nhóm ở hai ngưỡng.
- `models/shap_test.csv` có 7.500 dòng. Cộng 23 cột bắt đầu bằng shap_ với base_log_odds rồi áp dụng sigmoid để kiểm tra p_hgb. Hai cột pred_050 và pred_085 là nhãn theo hai ngưỡng. Các đóng góp được lưu theo log-odds.
- Nguồn dữ liệu [Realistic Loan Approval Dataset](https://www.kaggle.com/datasets/parthpatel2130/realistic-loan-approval-dataset-us-and-canada).

## Đối chiếu Kaggle

Dữ liệu mô phỏng do Parth Patel2130 công bố, phiên bản 1, giữ nguyên CSV. Trường giấy phép trong metadata ghi [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), còn phần mô tả ghi CC BY 4.0. Dự án dùng cho mục đích học tập phi thương mại. Nhóm tạo thêm năm đặc trưng khi chạy, huấn luyện mô hình và tính SHAP.

Sau khi chạy audit.py, dùng lệnh python BaiThiKetThuc/code/kaggle_check.py hoặc mở thẻ Đối chiếu Kaggle. Kiểm tra mã SHA-256, số lượng và tỷ lệ duyệt theo nhóm. Trong 5.524 hồ sơ có DTI trên 50%, có 375 hồ sơ được duyệt. Thử áp điều kiện từ chối sau dự đoán ở hai ngưỡng. Mô phỏng này không thay đổi nhãn gốc, quá trình huấn luyện hay tiêu chí chọn mô hình.
