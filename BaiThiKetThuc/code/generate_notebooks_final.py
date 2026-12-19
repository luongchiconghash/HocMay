"""Tạo và thực thi bộ 5 sổ tay Jupyter cho Bài thi kết thúc (Tuần 9 – Nhóm 13)."""

import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

CODE_DIR = Path(__file__).resolve().parent


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src):
    return nbf.v4.new_code_cell(src.strip())


def build_notebooks():
    notebooks = {}

    # ------------------------------------------------------------------
    # Notebook 01: EDA, Tiền xử lý & Kiểm chứng phép toán ma trận NumPy
    # ------------------------------------------------------------------
    notebooks["01_eda_va_tien_xu_ly_ma_tran.ipynb"] = [
        md("""
# 01. Khám phá dữ liệu (EDA), Tiền xử lý và Kiểm chứng phép toán Ma trận (Bài 4, 5, 9)

Notebook này tổng hợp:
1. Kiểm tra bộ dữ liệu `Loan_approval_data_2025.csv` ($N = 50.000$, $d = 18$ đặc trưng gốc, nhãn nhị phân `loan_status`).
2. Phân hoạch tầng 70% Train / 15% Validation / 15% Test cố định `random_state = 42`.
3. Cài đặt **Hồi quy Logistic bằng phép toán ma trận NumPy** theo công thức Bài 4 & Bài 5:
   $$\\mathcal{L}(\\mathbf{w}) = -\\frac{1}{N}\\sum_{i=1}^{N}\\big[y_i\\ln a_i + (1-y_i)\\ln(1-a_i)\\big] + \\frac{\\lambda}{2N}\\lVert\\mathbf{w}_{1:}\\rVert_2^2, \\qquad \\nabla_{\\mathbf{w}}\\mathcal{L}(\\mathbf{w}) = \\frac{1}{N}\\bar{\\mathbf{X}}^T\\big(\\sigma(\\bar{\\mathbf{X}}\\mathbf{w}) - \\mathbf{y}\\big) + \\frac{\\lambda}{N}\\tilde{\\mathbf{w}}$$
4. Kiểm chứng một bước **lan truyền xuôi và lan truyền ngược mạng nơ-ron (MLP)** bằng nhân ma trận theo Bài 9.
        """),
        code("""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from workflow_final import (
    DATA_PATH, SUMMARY_PATH, load_raw_data, load_splits,
    make_candidates, LogisticRegressionMatrixGD, verify_mlp_matrix_backprop,
)

df, X, y = load_raw_data()
print(f"Tập dữ liệu: {DATA_PATH.name} | Kích thước: {df.shape}")
print(f"Số ô khuyết: {int(df.isna().sum().sum())} | Số dòng trùng (bỏ customer_id): {int(df.drop(columns=['customer_id']).duplicated().sum())}")
print("Phân bố nhãn loan_status:")
display(df["loan_status"].value_counts().rename_axis("loan_status").to_frame("Số hồ sơ").assign(Tỷ_lệ=lambda t: (t["Số hồ sơ"]/len(df)*100).round(2)))
        """),
        code("""
from kaggle_check import describe_source
source = describe_source(df)
print("Nguồn Kaggle", source["source"])
print("Khớp tệp phiên bản 1", source["matches"])
for name, key in [("DTI > 50%", "dti"), ("Từng vỡ nợ", "default")]:
    n, approved = source[key]
    print(f"{name} có {approved}/{n} hồ sơ được duyệt ({approved/n:.2%})")
display(df.groupby("product_type").loan_status.agg(["size","sum","mean"]))
# Đây là đối chiếu mô tả. Không sử dụng nhãn làm đầu vào dự đoán.
        """),
        code("""
# Thống kê mô tả các đặc trưng số chính và kiểm tra đa cộng tuyến
num_cols = ["age", "annual_income", "credit_score", "credit_history_years",
            "debt_to_income_ratio", "interest_rate", "loan_amount",
            "loan_to_income_ratio", "payment_to_income_ratio"]
display(df[num_cols].describe().T[["min", "25%", "50%", "mean", "75%", "max"]].round(3))

print(f"Tương quan Pearson(loan_to_income_ratio, payment_to_income_ratio) = {df['loan_to_income_ratio'].corr(df['payment_to_income_ratio']):.5f}")
print(f"Tương quan Pearson(age, credit_history_years)                     = {df['age'].corr(df['credit_history_years']):.4f}")
print(f"Tương quan Pearson(age, years_employed)                           = {df['age'].corr(df['years_employed']):.4f}")
        """),
        code("""
# Phân hoạch dữ liệu 70/15/15 và kiểm chứng phép toán ma trận NumPy (Bài 4, 5, 9)
train, val, test = load_splits()
print(f"Train: {train.X.shape} (tỷ lệ duyệt {train.y.mean():.4f})")
print(f"Val  : {val.X.shape} (tỷ lệ duyệt {val.y.mean():.4f})")
print(f"Test : {test.X.shape} (tỷ lệ duyệt {test.y.mean():.4f})")

summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
mv = summary["matrix_verification"]
print("\\n--- Kiểm chứng LogisticRegressionMatrixGD (NumPy) vs Scikit-learn ---")
print(f"Kích thước ma trận X_train sau tiền xử lý: ({mv['n_samples_train']}, {mv['n_features_encoded']})")
print(f"Hàm mất mát L(w): {mv['loss_init']:.4f} (ln 2) -> {mv['loss_final']:.4f} sau {mv['n_iters']} vòng lặp (η={mv['eta']}, λ={mv['reg_lambda']})")
print(f"Sai số gradient giải tích vs sai phân số : {mv['max_grad_diff']:.2e}")
print(f"Val ROC-AUC (NumPy GD)                   : {mv['val_auc_numpy_gd']:.5f}")
print(f"Val ROC-AUC (Scikit-learn L-BFGS)        : {mv['val_auc_sklearn']:.5f}")
print(f"Tỷ lệ khớp nhãn dự đoán trên Validation  : {mv['val_pred_agreement']:.2%}")

mlp_chk = mv["mlp_backprop_check"]
print("\\n--- Kiểm chứng 1 bước Lan truyền xuôi & ngược MLP (NumPy – Bài 9) ---")
print(f"Batch: {mlp_chk['batch_shape']} | Ẩn: {mlp_chk['hidden_units']} nơ-ron | Tổng tham số: {mlp_chk['n_params']}")
print(f"Sai số gradient ∂L/∂W^(2) vs sai phân số : {mlp_chk['max_grad_diff_W2']:.2e}")
print(f"Mất mát sau 1 bước cập nhật              : {mlp_chk['loss_before']:.4f} -> {mlp_chk['loss_after']:.4f}")
        """),
    ]

    # ------------------------------------------------------------------
    # Notebook 02: So sánh 15 mô hình, GridSearchCV và Ablation Study
    # ------------------------------------------------------------------
    notebooks["02_so_sanh_15_mo_hinh_va_ablation.ipynb"] = [
        md("""
# 02. So sánh 15 Mô hình (Bài 4–9), Tối ưu Siêu tham số và Ablation Study

So sánh 15 cấu hình trên cùng **5-fold Stratified CV (Train, $N = 35.000$)**:
- Mô hình cơ sở và tuyến tính: Dummy, Perceptron (PLA), SGD Log-loss, Logistic gốc, Logistic + FE.
- Cây, SVM và mạng nơ-ron (Bài 6, 7, 9.1): Decision Tree (CART), Linear SVM, **MLP (ANN)**.
- Học tổ hợp (Bài 9.2): Random Forest (Bagging), **AdaBoost**, **GradientBoosting chuẩn**, **HistGradientBoosting** (gốc / +FE / GridSearchCV), Stacking 4 họ.
        """),
        code("""
import json
import pandas as pd
from IPython.display import Image, display
from workflow_final import IMAGES_DIR, SUMMARY_PATH

summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
cv_df = pd.DataFrame(summary["cv_results"])[
    ["Mô hình", "Train AUC", "CV ROC-AUC", "CV ROC-AUC std", "CV Accuracy", "CV F1-Macro", "CV Time (s)"]
]
display(cv_df.style.format({
    "Train AUC": "{:.5f}", "CV ROC-AUC": "{:.5f}", "CV ROC-AUC std": "{:.5f}",
    "CV Accuracy": "{:.2%}", "CV F1-Macro": "{:.4f}", "CV Time (s)": "{:.2f}"
}))
print(f"Mô hình được chọn theo 5-fold CV: {summary['selection']['model_name']}")
print(f"Siêu tham số tối ưu GridSearchCV: {summary['grid_search_hgb']['best_params']}")
        """),
        code("""
# Nghiên cứu bóc tách theo từng cặp (Ablation Study)
ab_df = pd.DataFrame(summary["ablation_study"])[
    ["So sánh", "AUC trước", "AUC sau", "Δ ROC-AUC", "Δ Accuracy (điểm %)", "Δ F1-Macro"]
]
display(ab_df.style.format({
    "AUC trước": "{:.5f}", "AUC sau": "{:.5f}", "Δ ROC-AUC": "{:+.5f}",
    "Δ Accuracy (điểm %)": "{:+.2f}", "Δ F1-Macro": "{:+.4f}"
}))

display(Image(filename=str(IMAGES_DIR / "fig04_cv_15_models.png"), width=880))
display(Image(filename=str(IMAGES_DIR / "fig05_ablation_study.png"), width=860))
        """),
    ]

    # ------------------------------------------------------------------
    # Notebook 03: Hiệu chuẩn xác suất, Ngưỡng chi phí & Đánh giá Test
    # ------------------------------------------------------------------
    notebooks["03_hieu_chuan_va_nguong_chi_phi.ipynb"] = [
        md("""
# 03. Đánh giá Tập Test, Hiệu chuẩn Xác suất và Tối ưu Ngưỡng Chi phí Tín dụng

1. So sánh hiệu năng trên cùng tập Test ($N = 7.500$) giữa các họ mô hình tiêu biểu.
2. Kiểm tra chất lượng hiệu chuẩn xác suất (Brier Score, Log-Loss, Reliability Curve) giữa HGB gốc, Platt Sigmoid và Isotonic Regression trên Validation.
3. Tối ưu ngưỡng phân loại $\\tau^*$ dưới kịch bản điểm phạt giả định ($c_{\\text{FP}} : c_{\\text{FN}} = 5:1$) trên Validation và kiểm chứng trên Test.
        """),
        code("""
import json
import pandas as pd
from IPython.display import Image, display
from workflow_final import IMAGES_DIR, SUMMARY_PATH

summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
test_df = pd.DataFrame(summary["test_results"])[
    ["Mô hình", "ROC-AUC", "PR-AUC", "Accuracy", "F1-Macro", "Precision", "Recall", "Specificity", "FP", "FN", "Brier"]
]
display(test_df.style.format({
    "ROC-AUC": "{:.5f}", "PR-AUC": "{:.4f}", "Accuracy": "{:.2%}", "F1-Macro": "{:.4f}",
    "Precision": "{:.4f}", "Recall": "{:.4f}", "Specificity": "{:.4f}", "Brier": "{:.5f}"
}))

print("\\n--- Hiệu chuẩn xác suất trên Validation ---")
cal_df = pd.DataFrame(summary["calibration_validation"]).T
display(cal_df)
        """),
        code("""
print("--- Độ nhạy ngưỡng tối ưu theo tỷ lệ chi phí c_FP : c_FN trên Validation ---")
display(pd.DataFrame(summary["cost_sensitivity_validation"]))

# Thực hành tại chỗ: thử 1, 3 hoặc 5. Chỉ tìm ngưỡng trên Validation.
import joblib
import numpy as np
from workflow_final import load_splits, MODELS_DIR, cost_threshold_analysis
fp_cost = 5
_, val, _ = load_splits()
hgb = joblib.load(MODELS_DIR / "best_hgb_pipeline.joblib")
proba = hgb.predict_proba(val.X)[:, 1]
fine = cost_threshold_analysis(val.y, proba, fp_cost=fp_cost, fn_cost=1.0,
                               thresholds=np.arange(1,100)/100)
display(fine.nsmallest(5, "Tổng chi phí"))
print("Bảng Test phía dưới giữ ngưỡng đã chọn trên lưới ban đầu, bước 0,05.")
ct = summary["cost_threshold_test"]
print(f"\\nKiểm chứng ngưỡng tối ưu τ* = {ct['optimal_threshold']:.2f} trên Test (c_FP=5, c_FN=1):")
print(f"  Ngưỡng 0,50 : FP={ct['default_metrics']['FP']}, FN={ct['default_metrics']['FN']}, Tổng chi phí={ct['test_cost_default']:.0f}")
print(f"  Ngưỡng {ct['optimal_threshold']:.2f} : FP={ct['optimal_metrics']['FP']}, FN={ct['optimal_metrics']['FN']}, Tổng chi phí={ct['test_cost_optimal']:.0f} (giảm {ct['test_cost_reduction_pct']:.2f}%)")

display(Image(filename=str(IMAGES_DIR / "fig07_test_roc_pr_cm.png"), width=860))
display(Image(filename=str(IMAGES_DIR / "fig08_calibration_and_cost.png"), width=860))
        """),
    ]

    # ------------------------------------------------------------------
    # Notebook 04: Diễn giải toàn cục, cục bộ (XAI) & Độ nhất quán
    # ------------------------------------------------------------------
    notebooks["04_dien_giai_mo_hinh_xai.ipynb"] = [
        md("""
# 04. Diễn giải Mô hình Toàn cục & Cục bộ (Permutation Importance, PDP/ICE, SHAP) và Độ nhất quán

Thực hiện trọn vẹn các yêu cầu 1, 3 và 4 của đề tài:
- **Toàn cục:** Permutation Importance (10 lần lặp), PDP & ICE (120 hồ sơ cá nhân, so sánh Logistic vs HGB), SHAP Global (Bar & Beeswarm trên 2.000 hồ sơ).
- **Cục bộ:** SHAP phân rã đóng góp chi tiết cho 4 hồ sơ mô phỏng trên tập Test (TP, TN, FP, FN).
- **Nhất quán:** Ma trận tương quan hạng Spearman $\\rho$, Kendall $\\tau$ và tỷ lệ trùng Top-$k$ giữa 5 phương pháp XAI.
        """),
        code("""
import json
import pandas as pd
from IPython.display import Image, display
from workflow_final import IMAGES_DIR, XAI_SUMMARY_PATH

xai = json.loads(XAI_SUMMARY_PATH.read_text(encoding="utf-8"))
print("--- Top-10 đặc trưng và đối chiếu thứ hạng giữa 5 phương pháp XAI ---")
rank_df = pd.DataFrame(xai["xai_consistency"]["rank_table_top10"])
display(rank_df)

methods = xai["xai_consistency"]["methods"]
spearman_df = pd.DataFrame(xai["xai_consistency"]["spearman_matrix"], index=methods, columns=methods)
print("\\n--- Ma trận tương quan hạng Spearman (ρ) ---")
display(spearman_df.round(4))
        """),
        code("""
# Chi tiết 4 hồ sơ giải thích cục bộ bằng SHAP trên tập Test
cases_df = pd.DataFrame([
    {
        "Loại": c["case"], "Mã KH": c["customer_id"], "Nhãn thật": c["true_label"],
        "Dự đoán": c["pred_label"], "P(Duyệt)": round(c["pred_proba"], 4),
        "Điểm tín dụng": c["credit_score"], "DTI": round(c["dti"], 3),
        "Thu nhập": c["annual_income"], "Nợ xấu": c["defaults_on_file"],
        "Mục đích": c["loan_intent"],
        "Đặc trưng SHAP mạnh nhất": f"{c['top_contributions'][0]['feature']} ({c['top_contributions'][0]['shap']:+.2f})"
    }
    for c in xai["shap_local_cases"]
])
display(cases_df)

for img in [
    "fig09_permutation_importance.png",
    "fig10_pdp_ice_comparison.png",
    "fig11_shap_global_hgb.png",
    "fig12_shap_local_cases.png",
    "fig13_xai_consistency.png",
]:
    display(Image(filename=str(IMAGES_DIR / img), width=860))
        """),
    ]

    # ------------------------------------------------------------------
    # Notebook 05: Kiểm toán Công bằng (Fairness) & Thực hành Bảo vệ
    # ------------------------------------------------------------------
    notebooks["05_kiem_toan_cong_bang_va_thuc_hanh_bao_ve.ipynb"] = [
        md("""
# 05. Kiểm toán Công bằng (Fairness), Hiệu ứng Biến đại diện (Proxy Bias) & Thực hành Bảo vệ

1. Đánh giá công bằng thuật toán trên tập Test ($N = 7.500$) theo hai thuộc tính nhạy cảm: **Độ tuổi (`age`)** và **Nghề nghiệp (`occupation_status`)**.
2. Kiểm chứng chiến lược *"Công bằng bằng cách làm ngơ"* (Fairness Through Unawareness) bằng cách huấn luyện lại HGB bỏ biến `age` và `employment_stability` để kiểm tra khả năng tồn tại biến đại diện (*Proxy Bias*).
3. Ô thực hành trực tiếp phục vụ vấn đáp bảo vệ: dự đoán và giải thích SHAP cho một hồ sơ khách hàng mới bất kỳ.
        """),
        code("""
import json
import joblib
import numpy as np
import pandas as pd
import shap
from IPython.display import Image, display
from workflow_final import IMAGES_DIR, MODELS_DIR, XAI_SUMMARY_PATH, CAT_COLUMNS, engineer_features

xai = json.loads(XAI_SUMMARY_PATH.read_text(encoding="utf-8"))
fair = xai["fairness"]

print("--- Kiểm toán theo nhóm tuổi (age): HGB đủ biến vs HGB bỏ biến age ---")
for model_key, label in [
    ("logistic_baseline", "Logistic gốc"),
    ("hgb_full", "HGB tối ưu (đủ biến)"),
    ("hgb_no_age", "HGB tối ưu (bỏ biến age)"),
]:
    fa = fair["age"][model_key]
    print(f"{label:<28} | DIR={fa['disparate_impact']:.4f} | DPD={fa['dp_diff']:.4f} | EOD(TPR gap)={fa['eo_diff']:.4f} | FPR gap={fa['fpr_diff']:.4f}")

print("\\nBảng chi tiết từng nhóm tuổi (HGB tối ưu đủ biến):")
display(pd.DataFrame(fair["age"]["hgb_full"]["groups"]).round(4))

print("\\nBảng chi tiết theo nghề nghiệp (HGB tối ưu đủ biến):")
display(pd.DataFrame(fair["occupation_status"]["hgb_full"]["groups"]).round(4))

print(f"\\nHiệu năng Test của HGB bỏ biến age: ROC-AUC = {fair['hgb_no_age_test_eval']['ROC-AUC']:.5f}, Accuracy = {fair['hgb_no_age_test_eval']['Accuracy']:.2%}")
display(Image(filename=str(IMAGES_DIR / "fig14_fairness_audit.png"), width=860))
        """),
        code("""
# Thực hành nhanh tại buổi bảo vệ: dự đoán và giải thích SHAP cho 1 hồ sơ mới
hgb_pipe = joblib.load(MODELS_DIR / "best_hgb_pipeline.joblib")
lr_pipe = joblib.load(MODELS_DIR / "logistic_baseline_pipeline.joblib")
explainer = shap.TreeExplainer(hgb_pipe.named_steps["clf"])

sample_profile = pd.DataFrame([{
    "age": 29, "occupation_status": "Employed", "years_employed": 4.5,
    "annual_income": 54000, "credit_score": 685, "credit_history_years": 6.0,
    "savings_assets": 8500, "current_debt": 12000, "defaults_on_file": 0,
    "delinquencies_last_2yrs": 0, "derogatory_marks": 0,
    "product_type": "Personal Loan", "loan_intent": "Business",
    "loan_amount": 15000, "interest_rate": 12.8, "debt_to_income_ratio": 0.25,
    "loan_to_income_ratio": round(15000 / 54000, 3),
    "payment_to_income_ratio": round((15000 / 54000) / 3.0, 3),
}])

p_hgb = float(hgb_pipe.predict_proba(sample_profile)[0, 1])
p_lr = float(lr_pipe.predict_proba(sample_profile)[0, 1])
print(f"Dự đoán hồ sơ mới -> HGB tối ưu: P(Duyệt) = {p_hgb:.2%} | Logistic gốc: P(Duyệt) = {p_lr:.2%}")

row_fe = engineer_features(sample_profile)
features_23 = list(row_fe.columns)
prep = hgb_pipe.named_steps["prep"]
sv = explainer.shap_values(prep.transform(row_fe))
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
agg = np.zeros(len(features_23))
for j, raw_name in enumerate(prep.get_feature_names_out()):
    clean = raw_name.split("__", 1)[-1]
    if clean in features_23:
        agg[features_23.index(clean)] += sv[0, j]
    else:
        for cat in CAT_COLUMNS:
            if clean.startswith(cat + "_"):
                agg[features_23.index(cat)] += sv[0, j]
                break

top_explain = sorted(zip(features_23, agg), key=lambda kv: abs(kv[1]), reverse=True)[:6]
print("Top-6 đặc trưng giải thích (SHAP log-odds):")
for feat, val in top_explain:
    direction = "ủng hộ Duyệt" if val > 0 else "đẩy về Từ chối"
    print(f"  - {feat:<26}: {val:+.3f} ({direction})")
        """),
    ]

    for filename, cells in notebooks.items():
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"] = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
        path = CODE_DIR / filename
        nbf.write(nb, path)
        client = NotebookClient(
            nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(CODE_DIR)}}
        )
        client.execute()
        nbf.write(nb, path)
        print(f"Đã tạo và chạy sạch notebook: {path.name}", flush=True)


if __name__ == "__main__":
    build_notebooks()
