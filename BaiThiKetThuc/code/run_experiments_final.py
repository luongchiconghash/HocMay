"""Chạy toàn bộ thực nghiệm Bài thi kết thúc (Tuần 9): EDA, kiểm chứng ma trận NumPy,
15 mô hình trên 5-fold CV, GridSearchCV, hiệu chuẩn xác suất, tối ưu ngưỡng chi phí và kiểm thử Test."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import streamlit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_validate, learning_curve, validation_curve
from threadpoolctl import threadpool_limits

from workflow_final import (
    CAT_COLUMNS,
    DATA_PATH,
    HGB_GRID,
    MODEL_NAMES,
    MODELS_DIR,
    NEW_COLUMNS,
    SCORING,
    SEED,
    SUMMARY_PATH,
    LogisticRegressionMatrixGD,
    cost_threshold_analysis,
    evaluate,
    get_model_score,
    load_raw_data,
    load_splits,
    make_candidates,
    make_stacking,
    stratified_cv,
    verify_mlp_matrix_backprop,
)

matplotlib.use("Agg")

MODEL_FILES = {
    "baseline": "logistic_baseline_pipeline.joblib",
    "logistic_fe": "logistic_fe_pipeline.joblib",
    "mlp": "mlp_pipeline.joblib",
    "rf": "rf_pipeline.joblib",
    "hgb_tuned": "best_hgb_pipeline.joblib",
}


def compute_eda_summary():
    """Tổng hợp thống kê khám phá và kiểm tra chất lượng dữ liệu từ file CSV chốt."""
    df, X, y = load_raw_data()
    num_cols = [c for c in X.columns if c not in CAT_COLUMNS]
    outlier_summary = []
    for col in ["annual_income", "savings_assets", "current_debt", "loan_amount", "debt_to_income_ratio", "credit_score"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[col] < low) | (df[col] > high)).sum())
        outlier_summary.append({
            "feature": col,
            "q1": float(q1),
            "median": float(df[col].median()),
            "q3": float(q3),
            "iqr": float(iqr),
            "outliers": count,
            "outlier_pct": float(count / len(df) * 100.0),
        })

    corrs = (
        df[num_cols + ["loan_status"]]
        .corr(numeric_only=True)["loan_status"]
        .drop("loan_status")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    default_rates = df.groupby("defaults_on_file")["loan_status"].agg(["count", "mean"]).reset_index()
    lti_pti_corr = float(df["loan_to_income_ratio"].corr(df["payment_to_income_ratio"]))
    age_history_corr = float(df["age"].corr(df["credit_history_years"]))
    age_emp_corr = float(df["age"].corr(df["years_employed"]))

    return {
        "n_rows": int(len(df)),
        "n_cols_raw": int(df.shape[1]),
        "n_features_raw": int(X.shape[1]),
        "n_num_raw": int(len(num_cols)),
        "n_cat_raw": int(len(CAT_COLUMNS)),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicate_ids": int(df["customer_id"].duplicated().sum()),
        "n_duplicate_rows_no_id": int(df.drop(columns=["customer_id"]).duplicated().sum()),
        "approved_count": int((y == 1).sum()),
        "rejected_count": int((y == 0).sum()),
        "approved_rate": float(y.mean()),
        "lti_pti_corr": lti_pti_corr,
        "age_credit_history_corr": age_history_corr,
        "age_years_employed_corr": age_emp_corr,
        "defaults_approval": [
            {
                "defaults_on_file": int(r["defaults_on_file"]),
                "count": int(r["count"]),
                "approval_rate": float(r["mean"]),
            }
            for _, r in default_rates.iterrows()
        ],
        "top_pearson_with_target": [
            {"feature": str(k), "pearson_r": float(v)} for k, v in corrs.head(10).items()
        ],
        "outliers_iqr": outlier_summary,
        "age_stats": {
            "min": int(df["age"].min()),
            "max": int(df["age"].max()),
            "mean": float(df["age"].mean()),
            "std": float(df["age"].std()),
        },
        "credit_score_stats": {
            "min": int(df["credit_score"].min()),
            "max": int(df["credit_score"].max()),
            "mean": float(df["credit_score"].mean()),
            "std": float(df["credit_score"].std()),
        },
        "annual_income_stats": {
            "min": int(df["annual_income"].min()),
            "max": int(df["annual_income"].max()),
            "mean": float(df["annual_income"].mean()),
            "median": float(df["annual_income"].median()),
        },
        "dti_stats": {
            "min": float(df["debt_to_income_ratio"].min()),
            "max": float(df["debt_to_income_ratio"].max()),
            "mean": float(df["debt_to_income_ratio"].mean()),
            "median": float(df["debt_to_income_ratio"].median()),
        },
    }


def run_matrix_verification(train, validation, baseline_pipe):
    """Kiểm chứng cài đặt ma trận NumPy (Bài 4, 5, 9) so với scikit-learn."""
    prep = clone(baseline_pipe.named_steps["prep"])
    X_tr = prep.fit_transform(train.X)
    X_va = prep.transform(validation.X)

    t0 = perf_counter()
    gd_model = LogisticRegressionMatrixGD(eta=2.0, reg_lambda=1.0, n_iters=3500)
    gd_model.fit(X_tr, train.y)
    gd_time = perf_counter() - t0
    grad_check = gd_model.check_gradient(X_tr[:500], train.y.iloc[:500])

    sk_pipe = clone(baseline_pipe).fit(train.X, train.y)
    sk_clf = sk_pipe.named_steps["clf"]
    w_sk = np.concatenate([sk_clf.intercept_, sk_clf.coef_[0]])

    p_gd = gd_model.predict_proba(X_va)[:, 1]
    p_sk = sk_pipe.predict_proba(validation.X)[:, 1]

    mlp_check = verify_mlp_matrix_backprop(X_tr[:256], train.y.iloc[:256], hidden=16, eta=0.1, seed=SEED)

    # Lấy mẫu đường cong mất mát để vẽ hình (mỗi 25 vòng lặp)
    iters = list(range(0, len(gd_model.loss_history), 25))
    loss_curve = [float(gd_model.loss_history[i]) for i in iters]

    return {
        "n_samples_train": int(X_tr.shape[0]),
        "n_features_encoded": int(X_tr.shape[1]),
        "eta": float(gd_model.eta),
        "reg_lambda": float(gd_model.reg_lambda),
        "n_iters": int(gd_model.n_iters),
        "fit_seconds": float(gd_time),
        "loss_init": float(gd_model.loss_history[0]),
        "loss_final": float(gd_model.loss_history[-1]),
        "max_grad_diff": float(grad_check),
        "val_auc_numpy_gd": float(roc_auc_score(validation.y, p_gd)),
        "val_auc_sklearn": float(roc_auc_score(validation.y, p_sk)),
        "val_proba_mae": float(np.mean(np.abs(p_gd - p_sk))),
        "val_pred_agreement": float(np.mean((p_gd >= 0.5) == (p_sk >= 0.5))),
        "max_weight_diff": float(np.max(np.abs(gd_model.w - w_sk))),
        "loss_curve_iters": iters,
        "loss_curve_values": loss_curve,
        "mlp_backprop_check": mlp_check,
    }


def score_cv(estimator, train, cv, jobs):
    """Đánh giá một pipeline trên kiểm định chéo 5-fold phân tầng."""
    t0 = perf_counter()
    scores = cross_validate(
        estimator,
        train.X,
        train.y,
        scoring=SCORING,
        cv=cv,
        n_jobs=jobs,
        return_train_score=True,
        error_score="raise",
    )
    elapsed = perf_counter() - t0
    row = {
        "Train AUC": float(scores["train_roc_auc"].mean()),
        "CV Time (s)": float(elapsed),
    }
    for metric, label in {
        "roc_auc": "ROC-AUC",
        "accuracy": "Accuracy",
        "f1_macro": "F1-Macro",
    }.items():
        fold_scores = scores[f"test_{metric}"]
        row[f"CV {label}"] = float(fold_scores.mean())
        row[f"CV {label} std"] = float(fold_scores.std())
    row["Fold ROC-AUC"] = [float(v) for v in scores["test_roc_auc"]]
    return row


def tune_hgb(estimator, train, cv, jobs):
    """Tìm kiếm lưới 24 cấu hình siêu tham số cho HistGradientBoosting trên 5-fold CV của Train."""
    search = GridSearchCV(
        estimator, HGB_GRID, scoring="roc_auc", cv=cv, n_jobs=jobs, error_score="raise"
    )
    search.fit(train.X, train.y)
    results = search.cv_results_
    grid_rows = [
        {
            "rank": int(rank),
            "params": params,
            "mean_roc_auc": float(mean),
            "std_roc_auc": float(std),
        }
        for rank, params, mean, std in zip(
            results["rank_test_score"],
            results["params"],
            results["mean_test_score"],
            results["std_test_score"],
        )
    ]
    return search.best_estimator_, search.best_params_, sorted(grid_rows, key=lambda r: r["rank"])


def measure_batch_ms(estimator, batch, repeats=7):
    """Đo độ trễ suy luận trung vị (ms) cho 1.000 hồ sơ."""
    estimator.predict(batch)
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        estimator.predict(batch)
        durations.append((perf_counter() - start) * 1000.0)
    return float(median(durations))


def paired_ablation(cv_by_model):
    """Nghiên cứu bóc tách theo từng cặp trên cùng 5-fold CV."""
    comparisons = [
        ("Dummy → Logistic KT2", "dummy", "baseline"),
        ("Thêm 5 đặc trưng mới cho Logistic", "baseline", "logistic_fe"),
        ("Tuyến tính → Mạng nơ-ron MLP", "logistic_fe", "mlp"),
        ("CART → Random Forest (Bagging)", "cart", "rf"),
        ("Random Forest → AdaBoost", "rf", "adaboost"),
        ("Random Forest → GradientBoosting chuẩn", "rf", "gbdt"),
        ("GradientBoosting chuẩn → HGB + FE", "gbdt", "hgb_fe"),
        ("Thêm 5 đặc trưng mới cho HGB", "hgb_raw", "hgb_fe"),
        ("Tối ưu siêu tham số HGB (GridSearchCV)", "hgb_fe", "hgb_tuned"),
        ("HGB tối ưu → Stacking (4 họ)", "hgb_tuned", "stacking"),
    ]
    rows = []
    for label, before, after in comparisons:
        old = cv_by_model[before]
        new = cv_by_model[after]
        rows.append({
            "So sánh": label,
            "Trước": before,
            "Sau": after,
            "AUC trước": old["CV ROC-AUC"],
            "AUC sau": new["CV ROC-AUC"],
            "Δ ROC-AUC": new["CV ROC-AUC"] - old["CV ROC-AUC"],
            "Δ Accuracy (điểm %)": 100.0 * (new["CV Accuracy"] - old["CV Accuracy"]),
            "Δ F1-Macro": new["CV F1-Macro"] - old["CV F1-Macro"],
        })
    return rows


def baseline_error_profile(baseline, validation):
    """Phân tích hồ sơ dự đoán sai FP/FN của mô hình đối chứng Logistic trên Validation."""
    prediction = baseline.predict(validation.X)
    columns = ["credit_score", "debt_to_income_ratio", "annual_income", "interest_rate"]
    rows = []
    for name, mask in [
        ("FP (Duyệt nhầm)", (validation.y == 0) & (prediction == 1)),
        ("FN (Từ chối nhầm)", (validation.y == 1) & (prediction == 0)),
        ("Toàn bộ Validation", np.ones(len(validation.y), dtype=bool)),
    ]:
        group = validation.X.loc[mask, columns]
        rows.append({"Nhóm": name, "Số hồ sơ": int(len(group)), **group.median().to_dict()})
    return rows


def run_calibration_experiment(hgb_estimator, train, validation, cv):
    """Thử nghiệm hiệu chuẩn xác suất (Platt Sigmoid & Isotonic) trên Train và đánh giá trên Validation."""
    raw_fitted = clone(hgb_estimator).fit(train.X, train.y)
    cal_sigmoid = CalibratedClassifierCV(clone(hgb_estimator), method="sigmoid", cv=cv)
    cal_sigmoid.fit(train.X, train.y)
    cal_isotonic = CalibratedClassifierCV(clone(hgb_estimator), method="isotonic", cv=cv)
    cal_isotonic.fit(train.X, train.y)

    results = {}
    for key, label, model in [
        ("raw", "HGB tối ưu (gốc)", raw_fitted),
        ("sigmoid", "HGB + Hiệu chuẩn Sigmoid (Platt)", cal_sigmoid),
        ("isotonic", "HGB + Hiệu chuẩn Isotonic", cal_isotonic),
    ]:
        probs = model.predict_proba(validation.X)[:, 1]
        clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
        results[key] = {
            "label": label,
            "val_roc_auc": float(roc_auc_score(validation.y, probs)),
            "val_brier": float(brier_score_loss(validation.y, clipped)),
            "val_log_loss": float(log_loss(validation.y, clipped)),
        }
    return results, cal_isotonic


def make_curves(baseline, mlp_model, selected, tuned_hgb, train, cv, jobs):
    """Sinh đường cong học tập (Learning Curve) và đường cong kiểm định (Validation Curve)."""
    learning = {}
    for key, model in [("baseline", baseline), ("mlp", mlp_model), ("selected", selected)]:
        sizes, scores_train, scores_cv = learning_curve(
            model,
            train.X,
            train.y,
            cv=cv,
            scoring="roc_auc",
            train_sizes=[0.1, 0.325, 0.55, 0.775, 1.0],
            shuffle=True,
            random_state=SEED,
            n_jobs=jobs,
            error_score="raise",
        )
        learning[key] = {
            "sizes": sizes.tolist(),
            "Train ROC-AUC": scores_train.mean(axis=1).tolist(),
            "CV ROC-AUC": scores_cv.mean(axis=1).tolist(),
            "CV std": scores_cv.std(axis=1).tolist(),
        }

    validation = {}
    for parameter, values in [
        ("clf__learning_rate", [0.03, 0.05, 0.08, 0.12, 0.16]),
        ("clf__max_depth", [3, 4, 6, 8, 10]),
    ]:
        scores_train, scores_cv = validation_curve(
            tuned_hgb,
            train.X,
            train.y,
            param_name=parameter,
            param_range=values,
            cv=cv,
            scoring="roc_auc",
            n_jobs=jobs,
            error_score="raise",
        )
        validation[parameter] = {
            "values": values,
            "picked": tuned_hgb.get_params()[parameter],
            "Train ROC-AUC": scores_train.mean(axis=1).tolist(),
            "CV ROC-AUC": scores_cv.mean(axis=1).tolist(),
            "CV std": scores_cv.std(axis=1).tolist(),
        }
    return learning, validation


def run(jobs):
    print("1. Tổng hợp EDA & kiểm tra chất lượng dữ liệu...", flush=True)
    eda_summary = compute_eda_summary()
    train, validation, test = load_splits()
    cv = stratified_cv(5)
    candidates = make_candidates(train.X.columns)
    print(
        f"   Dữ liệu: {DATA_PATH.name} | Train/Val/Test: "
        f"{len(train.y)}/{len(validation.y)}/{len(test.y)}",
        flush=True,
    )

    print("2. Kiểm chứng phép toán ma trận NumPy (Bài 4, 5, 9)...", flush=True)
    matrix_check = run_matrix_verification(train, validation, candidates["baseline"])
    print(
        f"   Logistic NumPy GD: grad_diff={matrix_check['max_grad_diff']:.2e}, "
        f"Val AUC={matrix_check['val_auc_numpy_gd']:.5f} vs sklearn={matrix_check['val_auc_sklearn']:.5f}",
        flush=True,
    )
    print(
        f"   MLP NumPy Backprop: grad_diff={matrix_check['mlp_backprop_check']['max_grad_diff_W2']:.2e}, "
        f"loss {matrix_check['mlp_backprop_check']['loss_before']:.4f} -> "
        f"{matrix_check['mlp_backprop_check']['loss_after']:.4f}",
        flush=True,
    )

    print("3. Tìm kiếm lưới siêu tham số HGB (24 cấu hình, 5-fold CV trên Train)...", flush=True)
    tuned_hgb, best_params, grid_rows = tune_hgb(candidates["hgb_fe"], train, cv, jobs)
    candidates["hgb_tuned"] = tuned_hgb
    candidates["stacking"] = make_stacking(candidates)
    print(f"   Cấu hình tối ưu: {best_params}", flush=True)

    print("4. Đánh giá kiểm định chéo 5-fold cho cả 15 mô hình trên tập Train...", flush=True)
    cv_results = {}
    for key, estimator in candidates.items():
        row = score_cv(estimator, train, cv, jobs)
        cv_results[key] = {"id": key, "Mô hình": MODEL_NAMES[key], **row}
        print(
            f"   {MODEL_NAMES[key]:<38} | CV AUC={row['CV ROC-AUC']:.5f} ± {row['CV ROC-AUC std']:.5f} "
            f"| F1={row['CV F1-Macro']:.4f} | {row['CV Time (s)']:.2f}s",
            flush=True,
        )

    # Khóa mô hình tốt nhất strictly trên CV của Train (không nhìn Test)
    selected = max(cv_results, key=lambda k: cv_results[k]["CV ROC-AUC"])
    print(f"   => Mô hình chọn theo 5-fold CV: {MODEL_NAMES[selected]}", flush=True)

    print("5. Huấn luyện trên toàn bộ Train (35.000 mẫu) & đánh giá trên Validation (7.500 mẫu)...", flush=True)
    fitted = {key: clone(model).fit(train.X, train.y) for key, model in candidates.items()}
    val_results = []
    latency = {}
    batch = validation.X.iloc[:1000]
    for key, estimator in fitted.items():
        has_proba = hasattr(estimator, "predict_proba")
        score = get_model_score(estimator, validation.X)
        val_results.append({
            "id": key,
            "Mô hình": MODEL_NAMES[key],
            **evaluate(validation.y, estimator.predict(validation.X), score, is_proba=has_proba),
        })
        latency[key] = measure_batch_ms(estimator, batch)

    print("6. Hiệu chuẩn xác suất & Tối ưu ngưỡng quyết định theo chi phí FP/FN trên Validation...", flush=True)
    cal_results, cal_isotonic = run_calibration_experiment(candidates[selected], train, validation, cv)
    val_probs_selected = fitted[selected].predict_proba(validation.X)[:, 1]
    cost_grid = np.round(np.arange(0.30, 0.851, 0.05), 2)
    cost_df_5to1 = cost_threshold_analysis(
        validation.y, val_probs_selected, fp_cost=5.0, fn_cost=1.0, thresholds=cost_grid
    )
    best_cost_row = cost_df_5to1.loc[cost_df_5to1["Tổng chi phí"].idxmin()]
    optimal_threshold = float(best_cost_row["Ngưỡng"])

    # Độ nhạy của ngưỡng tối ưu theo tỷ lệ chi phí c_FP / c_FN = 1, 3, 5
    cost_sensitivity = []
    for ratio in (1.0, 3.0, 5.0):
        df_r = cost_threshold_analysis(
            validation.y, val_probs_selected, fp_cost=ratio, fn_cost=1.0, thresholds=cost_grid
        )
        best_r = df_r.loc[df_r["Tổng chi phí"].idxmin()]
        default_r = df_r.loc[df_r["Ngưỡng"] == 0.50].iloc[0]
        cost_sensitivity.append({
            "fp_fn_ratio": float(ratio),
            "optimal_threshold": float(best_r["Ngưỡng"]),
            "val_cost_default": float(default_r["Tổng chi phí"]),
            "val_cost_optimal": float(best_r["Tổng chi phí"]),
            "val_cost_reduction_pct": float(
                (default_r["Tổng chi phí"] - best_r["Tổng chi phí"]) / default_r["Tổng chi phí"] * 100.0
            ),
            "val_fp_default": int(default_r["FP"]),
            "val_fp_optimal": int(best_r["FP"]),
            "val_fn_default": int(default_r["FN"]),
            "val_fn_optimal": int(best_r["FN"]),
        })
    print(f"   Ngưỡng tối ưu trên lưới ban đầu (c_FP:c_FN = 5:1) trên Val: tau* = {optimal_threshold:.2f}", flush=True)

    print("7. Tính đường cong học tập & kiểm định trên Train...", flush=True)
    learning, validation_curves = make_curves(
        candidates["baseline"], candidates["mlp"], candidates[selected], tuned_hgb, train, cv, jobs
    )

    print("8. Đánh giá trên tập Test dùng chung với KT2 và KT3 (7.500 mẫu)...", flush=True)
    test_keys = list(dict.fromkeys(("dummy", "baseline", "logistic_fe", "mlp", "rf", "gbdt", selected, "stacking")))
    test_results = []
    for key in test_keys:
        estimator = fitted[key]
        has_proba = hasattr(estimator, "predict_proba")
        score = get_model_score(estimator, test.X)
        test_results.append({
            "id": key,
            "Mô hình": MODEL_NAMES[key],
            **evaluate(test.y, estimator.predict(test.X), score, is_proba=has_proba),
        })

    # Đánh giá ngưỡng chi phí tau* (chọn trên Val) trên tập Test giữ lại
    test_probs_selected = fitted[selected].predict_proba(test.X)[:, 1]
    test_pred_default = (test_probs_selected >= 0.50).astype(int)
    test_pred_opt = (test_probs_selected >= optimal_threshold).astype(int)
    eval_default = evaluate(test.y, test_pred_default, test_probs_selected, is_proba=True)
    eval_opt = evaluate(test.y, test_pred_opt, test_probs_selected, is_proba=True)
    cost_default_test = 5.0 * eval_default["FP"] + 1.0 * eval_default["FN"]
    cost_opt_test = 5.0 * eval_opt["FP"] + 1.0 * eval_opt["FN"]

    cost_test_comparison = {
        "fp_cost": 5.0,
        "fn_cost": 1.0,
        "default_threshold": 0.50,
        "optimal_threshold": optimal_threshold,
        "default_metrics": eval_default,
        "optimal_metrics": eval_opt,
        "test_cost_default": float(cost_default_test),
        "test_cost_optimal": float(cost_opt_test),
        "test_cost_reduction_pct": float((cost_default_test - cost_opt_test) / cost_default_test * 100.0),
    }

    # Lưu mô hình và tóm tắt kết quả
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved_files = dict(MODEL_FILES)
    saved_files.setdefault(selected, "selected_pipeline.joblib")
    for key, filename in saved_files.items():
        joblib.dump(fitted[key], MODELS_DIR / filename)
    joblib.dump(cal_isotonic, MODELS_DIR / "hgb_calibrated_isotonic_pipeline.joblib")

    # Trọng số chuẩn hóa Logistic Regression (KT2) phục vụ đối chiếu diễn giải
    lr_prep = fitted["baseline"].named_steps["prep"]
    lr_clf = fitted["baseline"].named_steps["clf"]
    lr_names = [n.split("__", 1)[-1] for n in lr_prep.get_feature_names_out()]
    lr_weights = [
        {"feature": name, "coef": float(coef), "odds_ratio": float(np.exp(coef))}
        for name, coef in zip(lr_names, lr_clf.coef_[0])
    ]
    lr_weights.sort(key=lambda item: abs(item["coef"]), reverse=True)

    summary = {
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "shap": shap.__version__,
            "streamlit": streamlit.__version__,
            "joblib": joblib.__version__,
        },
        "eda": eda_summary,
        "dataset": {
            "source_file": DATA_PATH.name,
            "total_samples": int(len(train.y) + len(validation.y) + len(test.y)),
            "train_samples": int(len(train.y)),
            "val_samples": int(len(validation.y)),
            "test_samples": int(len(test.y)),
            "features_raw": int(train.X.shape[1]),
            "cat_features": int(len(CAT_COLUMNS)),
            "features_engineered": int(train.X.shape[1] + len(NEW_COLUMNS)),
        },
        "matrix_verification": matrix_check,
        "selection": {
            "model_id": selected,
            "model_name": MODEL_NAMES[selected],
            "criterion": "Mean ROC-AUC, StratifiedKFold 5-fold trên tập Train",
            "seed": SEED,
            "artifact": saved_files[selected],
        },
        "cv_results": list(cv_results.values()),
        "val_results": val_results,
        "test_results": test_results,
        "ablation_study": paired_ablation(cv_results),
        "grid_search_hgb": {"space": HGB_GRID, "rows": grid_rows, "best_params": best_params},
        "latency_ms_per_1000_samples": latency,
        "baseline_val_error_profile": baseline_error_profile(fitted["baseline"], validation),
        "calibration_validation": cal_results,
        "cost_threshold_validation": cost_df_5to1.to_dict(orient="records"),
        "cost_sensitivity_validation": cost_sensitivity,
        "cost_threshold_test": cost_test_comparison,
        "logistic_weights": lr_weights,
        "learning_curves": learning,
        "validation_curves": validation_curves,
    }

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sel_test = next(r for r in test_results if r["id"] == selected)
    base_test = next(r for r in test_results if r["id"] == "baseline")
    print("\n=== TÓM TẮT KẾT QUẢ TẬP TEST (7.500 HỒ SƠ) ===", flush=True)
    print(
        f"  Logistic KT2 : AUC={base_test['ROC-AUC']:.5f}, Acc={base_test['Accuracy']:.2%}, "
        f"F1={base_test['F1-Macro']:.4f}, FP={base_test['FP']}, FN={base_test['FN']}",
        flush=True,
    )
    print(
        f"  {MODEL_NAMES[selected]} (τ=0.50): AUC={sel_test['ROC-AUC']:.5f}, "
        f"Acc={sel_test['Accuracy']:.2%}, F1={sel_test['F1-Macro']:.4f}, "
        f"FP={sel_test['FP']}, FN={sel_test['FN']}, Brier={sel_test['Brier']:.5f}",
        flush=True,
    )
    print(
        f"  {MODEL_NAMES[selected]} (τ*={optimal_threshold:.2f}, 5:1): "
        f"FP={eval_opt['FP']}, FN={eval_opt['FN']}, "
        f"giảm chi phí {cost_test_comparison['test_cost_reduction_pct']:.2f}%",
        flush=True,
    )
    print(f"Đã lưu kết quả tại: {SUMMARY_PATH}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, joblib.cpu_count()),
        help="Số tiến trình chạy kiểm định chéo và GridSearchCV",
    )
    args = parser.parse_args()
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(1):
        run(args.jobs)


if __name__ == "__main__":
    main()
