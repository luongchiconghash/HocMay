# Dự đoán và giải thích quyết định phê duyệt khoản vay

Đề tài Học phần **Học máy** (Học kỳ 1, năm học 2026–2027, Khoa CNTT – ICTU) của **Nhóm 13** (**Kiều Việt Anh** – `DTC235200026` & **Lương Chí Công** – `DTC235200092`, lớp **CNTT K22H**, GVHD: **Nguyễn Tuấn Anh**).

Đề tài xây dựng hệ thống phân loại nhị phân phê duyệt hồ sơ tín dụng, kiểm soát tổn thất bất đối xứng, giải thích quyết định ở cả cấp toàn cục và cục bộ (XAI), kiểm toán tính công bằng (Fairness) và đóng gói ứng dụng demo bảo vệ trực tiếp.

## Dữ liệu và quy trình chống rò rỉ

- **Tập dữ liệu:** `Loan_approval_data_2025.csv` (*Realistic Loan Approval Dataset – US & Canada*, Kaggle, giấy phép CC BY-NC 4.0) gồm **50.000 hồ sơ**, 18 đặc trưng đầu vào (15 biến số, 3 biến phân loại), 1 nhãn nhị phân `loan_status` (`55,05%` duyệt / `44,95%` từ chối), **0 giá trị thiếu**, **0 bản ghi trùng**.
- **Phân hoạch cố định (`random_state = 42`, phân tầng):** **70% Train (35.000)** – **15% Validation (7.500)** – **15% Test (7.500)**.
- **Chống rò rỉ dữ liệu:** Toàn bộ thiết kế 5 đặc trưng tài chính mới, chuẩn hóa Z-score (`StandardScaler`) và mã hóa One-Hot (`OneHotEncoder`) được đóng gói trong `Pipeline` + `ColumnTransformer` và chỉ `fit` trên tập huấn luyện từng fold.

## Tiến trình 9 tuần trong kho mã

| Giai đoạn | Thư mục | Nội dung chính |
| --- | --- | --- |
| Kiểm tra 1 (Tuần 4) | [Kiemtra1/](Kiemtra1/) | Khám phá EDA, từ điển dữ liệu, kiểm định chất lượng dữ liệu và quy trình tiền xử lý. |
| Kiểm tra 2 (Tuần 6) | [Kiemtra2/](Kiemtra2/) | Xây dựng mô hình cơ sở và họ tuyến tính (Dummy, PLA, SGD, Logistic Regression), 5-fold CV và phân tích lỗi FP/FN. |
| Kiểm tra 3 (Tuần 8) | [Kiemtra3/](Kiemtra3/) | Thiết kế 5 đặc trưng tài chính, thử nghiệm cây & tổ hợp, tối ưu GridSearchCV cho HistGradientBoosting, Ablation Study và Permutation Importance. |
| **Bài thi kết thúc (Tuần 9)** | **[BaiThiKetThuc/](BaiThiKetThuc/)** | **Hoàn thiện trọn vẹn đề tài:** tự cài ma trận NumPy (Bài 4, 5, 9), so sánh **15 mô hình** (bổ sung MLP, AdaBoost, GradientBoosting chuẩn), hiệu chuẩn xác suất & tối ưu ngưỡng chi phí, XAI đầy đủ (**Permutation Importance, PDP/ICE, SHAP toàn cục & cục bộ**), đo độ nhất quán XAI, kiểm toán **Fairness & Proxy Bias**, ứng dụng **Demo Streamlit** và quyển báo cáo tiểu luận LaTeX chuẩn ICTU. |

## Tóm tắt kết quả chính (Bài thi kết thúc – Tuần 9)

- **Kiểm chứng đại số ma trận NumPy (Bài 4, 5, 9):** `LogisticRegressionMatrixGD` có sai số gradient giải tích vs sai phân số chỉ $1{,}25 \times 10^{-10}$, Val ROC-AUC `0,94779` khớp `0,94776` của `scikit-learn` (trùng nhãn `99,93%`); kiểm chứng lan truyền ngược MLP đạt sai số $5{,}24 \times 10^{-11}$.
- **Hiệu năng trên tập Test độc lập (7.500 hồ sơ, ngưỡng $\tau = 0{,}50$):**
  - `DummyClassifier (Baseline)`: ROC-AUC **0,50000**, Accuracy **55,04%**, F1-Macro **0,3550**.
  - `Logistic Regression (KT2)`: ROC-AUC **0,94404**, Accuracy **86,65%**, F1-Macro **0,8650**, 1.001 lỗi (525 FP, 476 FN).
  - `Mạng nơ-ron MLP (ANN)`: ROC-AUC **0,97391**, Accuracy **90,69%**, F1-Macro **0,9059**.
  - `Random Forest (Bagging)`: ROC-AUC **0,96858**, Accuracy **90,16%**, F1-Macro **0,9002**.
  - `GradientBoosting chuẩn`: ROC-AUC **0,98259**, Accuracy **92,65%**, F1-Macro **0,9256**.
  - **`HistGradientBoosting + FE, tối ưu` (mô hình chọn cuối):** ROC-AUC **0,98343**, PR-AUC **0,9866**, Accuracy **92,87%**, F1-Macro **0,9279**, Brier **0,05139**, giảm **466 lỗi (46,55%)** so với Logistic KT2.
- **Cải tiến tối ưu ngưỡng theo chi phí tín dụng ($c_{\text{FP}}:c_{\text{FN}} = 5:1$):** Ngưỡng chọn trên Validation $\tau^* = 0{,}85$ giúp giảm số ca duyệt nhầm (FP) trên Test từ **286 xuống 64**, cắt giảm **33,77%** tổn thất dự kiến.
- **Diễn giải mô hình (XAI) & độ nhất quán:**
  - Trong nội bộ HGB tối ưu, `Permutation Importance` và `Mean |SHAP|` nhất quán rất cao (Spearman $\rho = 0{,}9061$, trùng **5/5** đặc trưng Top-5: `credit_score`, `debt_to_income_ratio`, `loan_intent`, `credit_risk_score`, `credit_history_years`).
  - Biểu đồ PDP/ICE chỉ ra các ngưỡng bậc thang sắc nét theo hạng điểm FICO ($600, 650, 700$) và ngưỡng DTI ($0{,}36; 0{,}50; 0{,}55$), giải thích vì sao xếp hạng giữa HGB và Logistic phân kỳ ($\rho = 0{,}4585$).
  - Giải thích cục bộ SHAP cho 4 hồ sơ Test thực tế: TP (`CUST133839`), TN (`CUST109265`), FP (`CUST126834`), FN (`CUST143012`).
- **Kiểm toán công bằng (Fairness) & Proxy Bias:**
  - Theo nghề nghiệp (`occupation_status`): công bằng cao (`DIR = 0,961`, `EOD = 0,005`).
  - Theo độ tuổi (`age`): `DIR = 0,396` (do chênh lệch phân bố gốc từ 32,35% ở nhóm 18–25 tới 76,12% ở nhóm >50). Khi **xóa bỏ hoàn toàn biến `age`** và `employment_stability`, ROC-AUC Test hầu như giữ nguyên (`0,98321`) nhưng `DIR` vẫn là `0,385` do rò rỉ gián tiếp qua các biến đại diện (`credit_history_years` $r = +0{,}636$, `years_employed` $r = +0{,}627$).

## Hướng dẫn cài đặt, tái lập kết quả và chạy Demo

Yêu cầu **Python ≥ 3.10** (đã kiểm chứng trên Python 3.13.12). Từ thư mục gốc của kho mã:

```bash
# 1. Cài đặt toàn bộ thư viện
pip install -r requirements.txt

# 2. Tái lập 15 mô hình, GridSearchCV, hiệu chuẩn xác suất, tối ưu ngưỡng và kiểm thử Test
python BaiThiKetThuc/code/run_experiments_final.py --jobs 4

# 3. Tái lập toàn bộ XAI (PI, PDP/ICE, SHAP), kiểm toán Fairness và xuất 14 biểu đồ PNG
python BaiThiKetThuc/code/run_xai_fairness.py

# 4. Sinh lại tệp macro số liệu LaTeX và kiểm tra toàn vẹn báo cáo
python BaiThiKetThuc/code/generate_report_macros.py
python BaiThiKetThuc/code/check_report.py

# 5. Chạy lại bộ 5 notebook Jupyter từ đầu đến cuối (tùy chọn)
python BaiThiKetThuc/code/generate_notebooks_final.py

# 6. Khởi chạy ứng dụng Demo tương tác phục vụ bảo vệ trực tiếp
streamlit run BaiThiKetThuc/code/app.py
```

## Biên dịch báo cáo LaTeX cuối kỳ

Tệp nguồn báo cáo theo đúng chuẩn bộ môn KHMT – ICTU nằm tại [BaiThiKetThuc/Nhom13_bao_cao_cuoi_ky/Nhom13_bao_cao_cuoi_ky.tex](BaiThiKetThuc/Nhom13_bao_cao_cuoi_ky/Nhom13_bao_cao_cuoi_ky.tex) (tự động nhúng số liệu từ `results.tex`).

- **Biên dịch trên máy có TeX Live / MiKTeX:** chạy `xelatex` hai lần trong thư mục `BaiThiKetThuc/Nhom13_bao_cao_cuoi_ky/`.
- **Biên dịch trên Overleaf:** tải lên `Nhom13_bao_cao_cuoi_ky.tex`, `results.tex`, `logo.png` và toàn bộ 14 ảnh trong `BaiThiKetThuc/images/` (đặt trong thư mục `images/`), chọn **Menu → Compiler → XeLaTeX** rồi nhấn **Recompile**.
