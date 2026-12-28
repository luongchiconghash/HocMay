# Nhóm 13 | Dự đoán và giải thích quyết định phê duyệt khoản vay

Mở **Demo_Nhom13.html** bằng Chrome hoặc Edge. Không cần cài đặt, không cần mạng, không gửi dữ liệu ra ngoài. Hồ sơ CUST126834 có nhãn từ chối, GB cho 57,79%. Đổi ngưỡng 0,50 sang 0,77 rồi xem thẻ Ngưỡng & công bằng. Quay về 0,50 và thử sửa điểm tín dụng 606 thành 735. Hồ sơ đã sửa không còn nhãn quan sát.

Web có bốn thẻ gồm Hồ sơ vay, Ngưỡng & công bằng, So sánh mô hình và Giải thích toàn cục. Bảng so sánh mặc định có năm cấu hình. Có thể mở toàn bộ kết quả Test và CV khi cần. Bốn biểu đồ phục vụ trình diễn được chọn từ 14 hình của báo cáo.

## Tái lập trên Windows

Chạy từ thư mục chứa **core.py**. Đã thử với Python 3.13.12 trên Windows, scikit-learn 1.9.1. Chỉ nạp các tệp joblib từ nguồn tin cậy.

~~~powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python verify.py
.venv\Scripts\python -m streamlit run app.py
~~~

Mở notebook bằng lệnh sau. Chọn kernel của môi trường vừa cài.

~~~powershell
.venv\Scripts\python -m jupyter lab
~~~

Muốn chạy toàn bộ từ CSV, hãy sử dụng bản sao dự án vì chương trình ghi lại các kết quả trong cùng thư mục. Chạy lệnh sau khi đã dừng Streamlit để tránh đọc nhầm mô hình trong bộ nhớ đệm.

~~~powershell
.venv\Scripts\python run.py
~~~

- **train.py 3** chạy tối đa ba tiến trình song song. Có thể giảm còn 1 khi ít RAM. Tệp metrics.csv ghi 69 lượt CV và 14 cấu hình trên mỗi tập Validation và Test. Cột điểm SVM là decision_function với ngưỡng 0. Các xác suất dùng ngưỡng mặc định 0,50.
- **stability.py** thay seed của GB, giữ nguyên phân hoạch. Dòng GB-d3 là đối chứng độ sâu riêng.
- **analyse.py** kiểm tra ma trận, VIF, chi phí, hiệu chuẩn, chênh lệch theo nhóm và kiểm định ghép cặp. Mở analysis.json, groups.csv và gaps.csv trong results để xem số liệu đầy đủ.
- **explain.py** tính PI, PDP, ICE, TreeSHAP và SHAP tuyến tính. Tệp shap_GB.csv gộp 27 cột về 18 biến gốc. shap_LR-plus.csv có 17 biến. Điểm nền lưu trong xai.json.
- **figures.py** xuất 14 hình. **tables.py** cập nhật các bảng LaTeX. **export.py** xuất HTML độc lập. **verify.py** kiểm tra dự đoán và mốc số liệu của bản phát hành. Có thể chạy thêm **node web/check.cjs** bằng Node.js 24 để so toàn bộ xác suất và đóng góp SHAP của web với Python.
- Năm notebook đã chạy và lưu kết quả. Chúng dùng lại kết quả thực nghiệm để giảm thời gian trên lớp. Ô huấn luyện lại GB trong notebook 02 có cờ refit. Để lưu đầu ra mới sau khi thay cấu hình, chạy lại từng notebook. Dùng bản sao và cập nhật kiểm tra hồi quy nếu thay đổi thiết kế nghiên cứu.

## Dữ liệu và giao thức

[Realistic Loan Approval Dataset | US & Canada](https://www.kaggle.com/datasets/parthpatel2130/realistic-loan-approval-dataset-us-and-canada), tác giả Parth Patel2130, bản v1. Metadata Kaggle ghi [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Sử dụng cho học tập phi thương mại. Bản CSV giữ nguyên byte. Các mô hình, bảng phân tích và demo là sản phẩm xử lý từ dữ liệu mô phỏng. Nhãn loan_status mô tả quyết định duyệt, không quan sát hoàn trả. Không dùng để ra quyết định tín dụng thật.

- data/Loan_approval_data_2025.csv có 50.000 dòng, 20 cột. SHA-256 là 1a71788f41d4b36a85a9b3f1f7f861971f5b30317ff4a22c2d99d34edf6e13d9. Việc lưu lại CSV qua Excel có thể làm thay đổi dấu vân tay.
- Phân tầng 35.000 / 7.500 / 7.500 với seed 42. CV ba phần trên Train, ngưỡng học trên Validation. Tập Test cùng nguồn đã được khảo sát trước đó, cần đánh giá độc lập trên nguồn mới.
- GB chính có 300 cây, max_depth 4, learning_rate 0,1, subsample 0,8, min_samples_leaf 60. GB-d3 có AUC CV nhỉnh hơn. HGB-FE, SVM RBF, LR-plus và các phương án khác là đối chứng. LR-plus dùng log1p bốn biến tiền, bỏ PTI và C bằng 10.
- Test tại 0,50 có TN 3.090, FP 282, FN 246 và TP 3.882. Accuracy 92,96%, ROC-AUC 0,984317. Ngưỡng 0,77 cho 1.106 điểm phạt theo tỷ lệ 5 trên 1 và 702 lỗi. Không chọn lại ngưỡng theo Test. Khác phiên bản, hệ điều hành hoặc thứ tự dữ liệu có thể làm một số điểm chia của cây khác đi.

## Hồ sơ học tập

Bản ZIP nộp kèm PDF, nguồn LaTeX và tài liệu ôn tập. Trong report, biên dịch main.tex bằng XeLaTeX nhiều lượt hoặc Tectonic. Phần văn bản định lượng cần được rà lại khi thay cấu hình. Nhánh Git chứa mã, notebook, tệp mô hình, đầu ra, hình và web. Bản in và thông tin sinh viên được giữ trong bộ tài liệu riêng.

Nhóm sử dụng trợ lý lập trình và OpenAI Codex để hỗ trợ viết và kiểm tra mã, chạy thí nghiệm, đối chiếu kết quả, xây dựng ứng dụng và soạn tài liệu. Người trình bày cần kiểm tra và giải thích được các phần đã sử dụng.

