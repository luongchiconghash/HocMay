"""Chạy toàn bộ phân tích XAI (Permutation Importance, PDP/ICE, SHAP toàn cục & cục bộ,
so sánh nhất quán), kiểm toán công bằng (Fairness & Proxy Bias) và sinh 14 hình cho báo cáo Tuần 9."""

import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import kendalltau, spearmanr
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

from workflow_final import (
    CAT_COLUMNS,
    IMAGES_DIR,
    MODEL_SHORT_NAMES,
    MODELS_DIR,
    NEW_COLUMNS,
    SEED,
    SUMMARY_PATH,
    XAI_SUMMARY_PATH,
    engineer_features,
    evaluate,
    get_model_score,
    load_raw_data,
    load_splits,
    make_hgb,
)

matplotlib.use("Agg")

BLUE = "#1763A6"
ORANGE = "#C85A17"
GREEN = "#1F7A63"
RED = "#B8332A"
PURPLE = "#6A4C93"
GRAY = "#6C7A89"


def save_fig(fig, filename):
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGES_DIR / filename
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"   Đã lưu hình: {path.name}", flush=True)


def aggregate_encoded_to_23(values_matrix, encoded_names, target_features):
    """Gộp giá trị SHAP (hoặc trọng số) từ cột sau One-Hot về đúng 23 đặc trưng gốc + thiết kế.

    Nhờ tính cộng tính của giá trị Shapley: phi_cat = sum_{k in cat} phi_k là chính xác tuyệt đối.
    """
    agg = np.zeros((values_matrix.shape[0], len(target_features)), dtype=float)
    name_to_idx = {f: idx for idx, f in enumerate(target_features)}
    for col_idx, raw_name in enumerate(encoded_names):
        clean = raw_name.split("__", 1)[-1]
        if clean in name_to_idx:
            agg[:, name_to_idx[clean]] += values_matrix[:, col_idx]
        else:
            matched = False
            for cat in CAT_COLUMNS:
                if clean.startswith(cat + "_"):
                    agg[:, name_to_idx[cat]] += values_matrix[:, col_idx]
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Không ánh xạ được đặc trưng đã mã hóa: {raw_name}")
    return agg


def aggregate_coef_to_23(coefs, encoded_names, target_features):
    """Gộp độ lớn trọng số |w_j| của Logistic từ cột OHE về 23 đặc trưng (dùng chuẩn L2 theo nhóm)."""
    buckets = {f: [] for f in target_features}
    for col_idx, raw_name in enumerate(encoded_names):
        clean = raw_name.split("__", 1)[-1]
        if clean in buckets:
            buckets[clean].append(float(coefs[col_idx]))
        else:
            for cat in CAT_COLUMNS:
                if clean.startswith(cat + "_"):
                    buckets[cat].append(float(coefs[col_idx]))
                    break
    return {
        f: float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0
        for f, vals in buckets.items()
    }


def compute_subgroup_fairness(y_true, y_pred, y_prob, group_series, group_order):
    """Tính đầy đủ chỉ số công bằng theo từng phân nhóm thuộc tính nhạy cảm."""
    rows = []
    for g in group_order:
        mask = (group_series == g).to_numpy()
        n = int(mask.sum())
        yt, yp, ypr = y_true.to_numpy()[mask], y_pred[mask], y_prob[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        sel_rate = float(yp.mean())
        base_rate = float(yt.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
        acc = float(accuracy_score(yt, yp))
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) == 2 else float("nan")
        rows.append({
            "group": str(g),
            "count": n,
            "base_rate": base_rate,
            "selection_rate": sel_rate,
            "tpr": tpr,
            "fpr": fpr,
            "accuracy": acc,
            "roc_auc": auc,
        })
    sels = [r["selection_rate"] for r in rows]
    tprs = [r["tpr"] for r in rows]
    fprs = [r["fpr"] for r in rows]
    disparate_impact = float(min(sels) / max(sels)) if max(sels) > 0 else 0.0
    dp_diff = float(max(sels) - min(sels))
    eo_diff = float(max(tprs) - min(tprs))
    fpr_diff = float(max(fprs) - min(fprs))
    return {
        "groups": rows,
        "disparate_impact": disparate_impact,
        "dp_diff": dp_diff,
        "eo_diff": eo_diff,
        "fpr_diff": fpr_diff,
    }


def plot_eda_and_corr(df):
    """Sinh Hình 1 (Tổng quan EDA 4 ô) và Hình 2 (Ma trận tương quan)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), layout="constrained")

    # (a) Phân bố nhãn mục tiêu
    counts = df["loan_status"].value_counts().sort_index()
    bars = axes[0, 0].bar(
        ["Từ chối (0)", "Phê duyệt (1)"],
        counts.values,
        color=[RED, BLUE],
        width=0.52,
    )
    for bar, val in zip(bars, counts.values):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 450,
            f"{val:,}\n({val / len(df):.2%})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0, 0].set(
        title="(a) Phân bố nhãn phê duyệt khoản vay (N = 50.000)",
        ylabel="Số lượng hồ sơ",
        ylim=(0, 32500),
    )

    # (b) Điểm tín dụng theo nhãn
    for status, label, color in [(0, "Từ chối (0)", RED), (1, "Phê duyệt (1)", BLUE)]:
        sub = df.loc[df["loan_status"] == status, "credit_score"]
        axes[0, 1].hist(sub, bins=35, alpha=0.55, color=color, density=True, label=label)
    axes[0, 1].set(
        title="(b) Phân bố mật độ điểm tín dụng theo nhãn",
        xlabel="Điểm tín dụng (credit_score)",
        ylabel="Mật độ xác suất",
    )
    axes[0, 1].legend()

    # (c) Tỷ lệ phê duyệt theo tiền sử nợ xấu
    def_rates = df.groupby("defaults_on_file")["loan_status"].agg(["mean", "count"])
    bars_c = axes[1, 0].bar(
        ["Không có nợ xấu (0)", "Có nợ xấu (1)"],
        def_rates["mean"].values * 100.0,
        color=[GREEN, RED],
        width=0.5,
    )
    for bar, (rate, cnt) in zip(bars_c, zip(def_rates["mean"].values * 100.0, def_rates["count"].values)):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1.5,
            f"{rate:.2f}%\n(n = {cnt:,})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1, 0].set(
        title="(c) Tỷ lệ phê duyệt theo tiền sử vỡ nợ (defaults_on_file)",
        ylabel="Tỷ lệ được phê duyệt (%)",
        ylim=(0, 72),
    )

    # (d) Phân tán DTI vs Lãi suất (lấy mẫu ngẫu nhiên 3.000 điểm để dễ quan sát)
    sample = df.sample(n=3000, random_state=SEED)
    for status, label, color in [(0, "Từ chối (0)", RED), (1, "Phê duyệt (1)", BLUE)]:
        sub = sample[sample["loan_status"] == status]
        axes[1, 1].scatter(
            sub["debt_to_income_ratio"],
            sub["interest_rate"],
            s=10,
            alpha=0.35,
            color=color,
            label=label,
        )
    axes[1, 1].set(
        title="(d) Quan hệ Tỷ lệ nợ/thu nhập (DTI) và Lãi suất",
        xlabel="Tỷ lệ nợ trên thu nhập (DTI)",
        ylabel="Lãi suất danh nghĩa (%)",
    )
    axes[1, 1].legend(markerscale=2)

    fig.suptitle("Khảo sát phân bố dữ liệu và đặc trưng tài chính cốt lõi", fontsize=13, fontweight="bold")
    save_fig(fig, "fig01_eda_overview.png")

    # Hình 2: Ma trận tương quan Pearson các biến số chính
    corr_cols = [
        "loan_status",
        "credit_score",
        "debt_to_income_ratio",
        "defaults_on_file",
        "delinquencies_last_2yrs",
        "derogatory_marks",
        "interest_rate",
        "credit_history_years",
        "age",
        "years_employed",
        "annual_income",
        "loan_to_income_ratio",
        "payment_to_income_ratio",
    ]
    corr_mat = df[corr_cols].corr()
    fig2, ax2 = plt.subplots(figsize=(10.2, 8.2), layout="constrained")
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.4,
        annot_kws={"size": 8.2},
        ax=ax2,
    )
    ax2.set_title("Ma trận tương quan Pearson giữa các đặc trưng số chính và biến mục tiêu", fontsize=12)
    plt.setp(ax2.get_xticklabels(), rotation=40, ha="right", fontsize=8.8)
    plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=8.8)
    save_fig(fig2, "fig02_correlation_heatmap.png")


def plot_benchmark_figures(summary, test_split, fitted_models):
    """Sinh Hình 3 đến Hình 8: Ma trận GD, 15 mô hình CV, Ablation, Learning/Val curves, Test ROC/PR/CM, Calibration & Cost."""
    # Hình 3: Hội tụ hàm mất mát Logistic NumPy GD (Bài 4 & 5)
    mv = summary["matrix_verification"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    axes[0].plot(mv["loss_curve_iters"], mv["loss_curve_values"], color=BLUE, linewidth=2.2)
    axes[0].axhline(mv["loss_final"], color=ORANGE, linestyle="--", linewidth=1.2,
                    label=f"Mất mát cuối = {mv['loss_final']:.4f}")
    axes[0].set(
        title=f"(a) Hội tụ hàm mất mát $\\mathcal{{L}}(\\mathbf{{w}})$ ($\\eta={mv['eta']}, \\lambda={mv['reg_lambda']}$)",
        xlabel="Số vòng lặp Gradient Descent",
        ylabel=r"Hàm mất mát $\mathcal{L}(\mathbf{w})$",
    )
    axes[0].legend()

    # So sánh xác suất dự đoán giữa NumPy GD tự cài và sklearn trên 500 mẫu Validation đầu
    train_s, val_s, _ = load_splits()
    base_pipe = fitted_models["baseline"]
    prep = clone(base_pipe.named_steps["prep"])
    X_tr = prep.fit_transform(train_s.X)
    X_va = prep.transform(val_s.X)
    from workflow_final import LogisticRegressionMatrixGD
    gd = LogisticRegressionMatrixGD(eta=mv["eta"], reg_lambda=mv["reg_lambda"], n_iters=mv["n_iters"]).fit(X_tr, train_s.y)
    p_gd = gd.predict_proba(X_va)[:, 1]
    p_sk = base_pipe.predict_proba(val_s.X)[:, 1]
    idx = np.arange(0, len(p_gd), 8)
    axes[1].scatter(p_sk[idx], p_gd[idx], s=10, alpha=0.45, color=GREEN)
    axes[1].plot([0, 1], [0, 1], "--", color=RED, linewidth=1.3, label="Đường đồng nhất $y=x$")
    axes[1].set(
        title=f"(b) Đối chiếu xác suất: NumPy GD vs Scikit-learn (MAE = {mv['val_proba_mae']:.4f})",
        xlabel="Xác suất Scikit-learn (L-BFGS)",
        ylabel="Xác suất NumPy GD tự cài đặt",
    )
    axes[1].legend()
    save_fig(fig, "fig03_matrix_gd_convergence.png")

    # Hình 4: So sánh 14 mô hình học trên 5-fold CV (đối chiếu Dummy = 0,5000 ở tiêu đề để nhìn rõ chênh lệch)
    cv_rows = [r for r in summary["cv_results"] if r["id"] != "dummy"]
    selected = summary["selection"]["model_id"]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12.4, 6.2), layout="constrained")
    names = [MODEL_SHORT_NAMES[r["id"]] for r in cv_rows]
    pos = np.arange(len(names))
    colors = [
        ORANGE if r["id"] == selected else (PURPLE if r["id"] == "mlp" else BLUE)
        for r in cv_rows
    ]
    for ax, metric, xlim in zip(
        axes,
        ("ROC-AUC", "Accuracy", "F1-Macro"),
        ((0.900, 0.996), (0.810, 0.945), (0.805, 0.945)),
    ):
        means = [r[f"CV {metric}"] for r in cv_rows]
        stds = [r[f"CV {metric} std"] for r in cv_rows]
        ax.errorbar(means, pos, xerr=stds, fmt="none", ecolor=GRAY, capsize=2.8, linewidth=1.2)
        ax.scatter(means, pos, c=colors, s=42, zorder=4)
        for y_i, m_val in zip(pos, means):
            ax.text(m_val + 0.0025, y_i, f"{m_val:.4f}", va="center", ha="left", fontsize=7.8, color="#222222")
        ax.set(title=metric, xlabel="Trung bình ± độ lệch chuẩn", xlim=xlim)
    axes[0].set_yticks(pos, names)
    axes[0].invert_yaxis()
    fig.suptitle(
        "So sánh 14 mô hình học trên 5-fold CV (Train, N = 35.000) · Mốc Dummy: AUC = 0,5000, F1 = 0,3550",
        fontsize=12.0,
        fontweight="bold",
    )
    save_fig(fig, "fig04_cv_15_models.png")

    # Hình 5: Ablation study theo từng cặp (tách bước Dummy -> Logistic lên tiêu đề để nhìn rõ 9 bước tinh chỉnh)
    ab_rows = [r for r in summary["ablation_study"] if r["Trước"] != "dummy"]
    dummy_step = next(r for r in summary["ablation_study"] if r["Trước"] == "dummy")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True, layout="constrained")
    labels = [r["So sánh"] for r in ab_rows]
    pos = np.arange(len(labels))
    for ax, col, fmt in zip(axes, ("Δ ROC-AUC", "Δ Accuracy (điểm %)"), ("{:+.4f}", "{:+.2f}")):
        vals = [r[col] for r in ab_rows]
        c_list = [GREEN if v >= 0 else RED for v in vals]
        ax.barh(pos, vals, color=c_list, height=0.6)
        ax.axvline(0, color=GRAY, linewidth=1.0)
        span = max(abs(min(vals)), abs(max(vals)))
        ax.set_xlim(min(min(vals) - span * 0.28, -span * 0.12), max(vals) + span * 0.28)
        for y_i, v in zip(pos, vals):
            offset = span * 0.025 if v >= 0 else -span * 0.025
            ax.text(v + offset, y_i, fmt.format(v), va="center", ha="left" if v >= 0 else "right", fontsize=8.3, fontweight="bold")
        ax.set_xlabel(col)
    axes[0].set_yticks(pos, labels)
    axes[0].invert_yaxis()
    fig.suptitle(
        f"Nghiên cứu bóc tách (Ablation Study) 9 bước cải tiến trên 5-fold CV · "
        f"(Dummy → Logistic: ΔAUC = {dummy_step['Δ ROC-AUC']:+.4f}, ΔAcc = {dummy_step['Δ Accuracy (điểm %)']:+.2f}%)",
        fontsize=11.4,
        fontweight="bold",
    )
    save_fig(fig, "fig05_ablation_study.png")

    # Hình 6: Đường cong học tập (3 họ) & đường cong kiểm định HGB
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), layout="constrained")
    lc = summary["learning_curves"]
    for idx_m, (key, title) in enumerate([
        ("baseline", "(a) Learning Curve: Logistic Regression (KT2)"),
        ("selected", "(b) Learning Curve: HistGradientBoosting tối ưu"),
    ]):
        c = lc[key]
        cv_m, cv_s = np.array(c["CV ROC-AUC"]), np.array(c["CV std"])
        axes[0, idx_m].plot(c["sizes"], c["Train ROC-AUC"], "o-", color=BLUE, label="Train")
        axes[0, idx_m].plot(c["sizes"], cv_m, "s-", color=ORANGE, label="5-fold CV")
        axes[0, idx_m].fill_between(c["sizes"], cv_m - cv_s, cv_m + cv_s, color=ORANGE, alpha=0.16)
        axes[0, idx_m].set(title=title, xlabel="Số mẫu huấn luyện mỗi fold", ylabel="ROC-AUC", ylim=(0.935, 1.002))
        axes[0, idx_m].legend(loc="lower right")

    vc = summary["validation_curves"]
    for idx_p, (param, title) in enumerate([
        ("clf__learning_rate", "(c) Độ nhạy HGB theo tốc độ học (learning_rate)"),
        ("clf__max_depth", "(d) Độ nhạy HGB theo độ sâu tối đa (max_depth)"),
    ]):
        c = vc[param]
        cv_m, cv_s = np.array(c["CV ROC-AUC"]), np.array(c["CV std"])
        axes[1, idx_p].plot(c["values"], c["Train ROC-AUC"], "o-", color=BLUE, label="Train")
        axes[1, idx_p].plot(c["values"], cv_m, "s-", color=ORANGE, label="5-fold CV")
        axes[1, idx_p].fill_between(c["values"], cv_m - cv_s, cv_m + cv_s, color=ORANGE, alpha=0.16)
        axes[1, idx_p].axvline(c["picked"], color=GREEN, linestyle="--", label=f"GridSearchCV chọn {c['picked']}")
        axes[1, idx_p].set(title=title, xlabel=param.replace("clf__", ""), ylabel="ROC-AUC")
        axes[1, idx_p].legend(loc="best")
    save_fig(fig, "fig06_learning_validation_curves.png")

    # Hình 7: ROC, PR và Ma trận nhầm lẫn trên Test
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), layout="constrained")
    test_by_id = {r["id"]: r for r in summary["test_results"]}
    plot_models = [
        ("baseline", "Logistic KT2", BLUE),
        ("mlp", "MLP (ANN)", PURPLE),
        ("rf", "Random Forest", GREEN),
        (selected, "HGB tối ưu", ORANGE),
    ]
    for key, label, color in plot_models:
        score = get_model_score(fitted_models[key], test_split.X)
        fpr, tpr, _ = roc_curve(test_split.y, score)
        prec, rec, _ = precision_recall_curve(test_split.y, score)
        axes[0, 0].plot(fpr, tpr, color=color, linewidth=2.0,
                        label=f"{label} (AUC={test_by_id[key]['ROC-AUC']:.4f})")
        axes[0, 1].plot(rec, prec, color=color, linewidth=2.0,
                        label=f"{label} (AP={test_by_id[key]['PR-AUC']:.4f})")
    axes[0, 0].plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1.0)
    axes[0, 0].set(title="(a) Đường cong ROC trên tập Test (N = 7.500)", xlabel="FPR", ylabel="TPR")
    axes[0, 0].legend(loc="lower right", fontsize=8.8)
    axes[0, 1].axhline(test_split.y.mean(), linestyle="--", color=GRAY, linewidth=1.0, label="Baseline tỷ lệ lớp 1")
    axes[0, 1].set(title="(b) Đường cong Precision–Recall trên tập Test", xlabel="Recall", ylabel="Precision", ylim=(0.50, 1.02))
    axes[0, 1].legend(loc="lower left", fontsize=8.8)

    for ax, key, title, cmap in [
        (axes[1, 0], "baseline", f"(c) Ma trận nhầm lẫn Logistic KT2 ({test_by_id['baseline']['FP'] + test_by_id['baseline']['FN']} lỗi)", "Blues"),
        (axes[1, 1], selected, f"(d) Ma trận nhầm lẫn HGB tối ưu ({test_by_id[selected]['FP'] + test_by_id[selected]['FN']} lỗi)", "Greens"),
    ]:
        row = test_by_id[key]
        mat = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
        sns.heatmap(
            mat, annot=True, fmt="d", cmap=cmap, cbar=False, vmin=0, vmax=4200,
            xticklabels=["Từ chối (0)", "Duyệt (1)"], yticklabels=["Từ chối (0)", "Duyệt (1)"],
            annot_kws={"size": 12, "weight": "bold"}, ax=ax,
        )
        ax.tick_params(axis="y", labelrotation=0)
        ax.set(title=title, xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế")
    save_fig(fig, "fig07_test_roc_pr_cm.png")

    # Hình 8: Hiệu chuẩn xác suất & Tối ưu ngưỡng chi phí tín dụng
    _, val_split, _ = load_splits()
    cal_iso = joblib.load(MODELS_DIR / "hgb_calibrated_isotonic_pipeline.joblib")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), layout="constrained")

    for label, model, color, style in [
        ("Logistic KT2", fitted_models["baseline"], BLUE, "--"),
        ("HGB tối ưu (gốc)", fitted_models[selected], ORANGE, "-"),
        ("HGB + Hiệu chuẩn Isotonic", cal_iso, GREEN, "-."),
    ]:
        probs = model.predict_proba(val_split.X)[:, 1]
        frac_pos, mean_pred = calibration_curve(val_split.y, probs, n_bins=10, strategy="uniform")
        brier = float(np.mean((probs - val_split.y.to_numpy()) ** 2))
        axes[0].plot(mean_pred, frac_pos, marker="o", linestyle=style, color=color, linewidth=1.8,
                     label=f"{label} (Brier={brier:.4f})")
    axes[0].plot([0, 1], [0, 1], ":", color=GRAY, linewidth=1.2, label="Hiệu chuẩn lý tưởng")
    axes[0].set(
        title="(a) Đường cong hiệu chuẩn xác suất trên Validation",
        xlabel="Xác suất dự đoán trung bình",
        ylabel="Tỷ lệ phê duyệt thực tế",
    )
    axes[0].legend(loc="upper left", fontsize=8.5)

    cost_rows = summary["cost_threshold_validation"]
    taus = [r["Ngưỡng"] for r in cost_rows]
    costs = [r["Tổng chi phí"] for r in cost_rows]
    fps = [r["FP"] for r in cost_rows]
    fns = [r["FN"] for r in cost_rows]
    opt_tau = summary["cost_threshold_test"]["optimal_threshold"]
    ax_c = axes[1]
    l1 = ax_c.plot(taus, costs, "o-", color=RED, linewidth=2.2, label="Tổng chi phí (5×FP + 1×FN)")
    ax_c.axvline(0.50, color=GRAY, linestyle="--", linewidth=1.2, label="Ngưỡng mặc định τ = 0,50")
    ax_c.axvline(opt_tau, color=GREEN, linestyle="-.", linewidth=1.8, label=f"Ngưỡng tối ưu τ* = {opt_tau:.2f}")
    ax_c.set(
        title="(b) Tối ưu ngưỡng quyết định theo chi phí tín dụng (5:1)",
        xlabel="Ngưỡng phân loại τ",
        ylabel="Tổng chi phí dự kiến trên Validation",
        ylim=(880, 2980),
    )
    ax_c2 = ax_c.twinx()
    l2 = ax_c2.plot(taus, fps, "s:", color=BLUE, alpha=0.78, label="Số ca duyệt nhầm (FP)")
    l3 = ax_c2.plot(taus, fns, "^:", color=ORANGE, alpha=0.78, label="Số ca từ chối nhầm (FN)")
    ax_c2.set(ylabel="Số hồ sơ lỗi (FP / FN)", ylim=(0, 960))
    ax_c.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
    ax_c2.legend(l2 + l3, [ln.get_label() for ln in l2 + l3], loc="upper right", fontsize=7.8, framealpha=0.92)
    save_fig(fig, "fig08_calibration_and_cost.png")


def run_xai_and_fairness():
    print("Nạp dữ liệu, mô hình đã huấn luyện và tóm tắt thực nghiệm...", flush=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    selected = summary["selection"]["model_id"]
    df_raw, _, _ = load_raw_data()
    train, val, test = load_splits()

    fitted = {
        "baseline": joblib.load(MODELS_DIR / "logistic_baseline_pipeline.joblib"),
        "logistic_fe": joblib.load(MODELS_DIR / "logistic_fe_pipeline.joblib"),
        "mlp": joblib.load(MODELS_DIR / "mlp_pipeline.joblib"),
        "rf": joblib.load(MODELS_DIR / "rf_pipeline.joblib"),
        selected: joblib.load(MODELS_DIR / "best_hgb_pipeline.joblib"),
    }

    print("1. Vẽ biểu đồ EDA, tương quan và kết quả huấn luyện (Hình 1–8)...", flush=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
    plot_eda_and_corr(df_raw)
    plot_benchmark_figures(summary, test, fitted)

    # Chuẩn bị ma trận 23 đặc trưng (sau feature engineering) trên Validation & Test
    val_fe = engineer_features(val.X)
    test_fe = engineer_features(test.X)
    features_23 = list(val_fe.columns)

    hgb_pipe = fitted[selected]
    lr_fe_pipe = fitted["logistic_fe"]
    lr_base_pipe = fitted["baseline"]

    # ------------------------------------------------------------------
    # 2. PERMUTATION IMPORTANCE (Validation, 10 lần lặp cho cả Logistic + FE và HGB tối ưu)
    # ------------------------------------------------------------------
    print("2. Tính Permutation Importance (10 lần lặp trên Validation) cho Logistic + FE và HGB...", flush=True)
    pi_hgb = permutation_importance(
        hgb_pipe[1:], val_fe, val.y, n_repeats=10, random_state=SEED, scoring="roc_auc", n_jobs=4
    )
    pi_lr = permutation_importance(
        lr_fe_pipe[1:], val_fe, val.y, n_repeats=10, random_state=SEED, scoring="roc_auc", n_jobs=4
    )
    pi_hgb_dict = {f: float(m) for f, m in zip(features_23, pi_hgb.importances_mean)}
    pi_hgb_std = {f: float(s) for f, s in zip(features_23, pi_hgb.importances_std)}
    pi_lr_dict = {f: float(m) for f, m in zip(features_23, pi_lr.importances_mean)}
    pi_lr_std = {f: float(s) for f, s in zip(features_23, pi_lr.importances_std)}

    # Hình 9: So sánh Permutation Importance Logistic + FE vs HGB tối ưu
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), layout="constrained")
    for ax, imp_dict, std_dict, title in [
        (axes[0], pi_lr_dict, pi_lr_std, "(a) Logistic Regression + FE (tuyến tính)"),
        (axes[1], pi_hgb_dict, pi_hgb_std, "(b) HistGradientBoosting tối ưu (phi tuyến)"),
    ]:
        top15 = sorted(imp_dict.items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
        names_p = [k for k, _ in top15]
        vals_p = [v for _, v in top15]
        errs_p = [std_dict[k] for k in names_p]
        cols_p = [ORANGE if k in NEW_COLUMNS else BLUE for k in names_p]
        ax.barh(names_p, vals_p, xerr=errs_p, color=cols_p, capsize=2.5)
        ax.set(title=title, xlabel="Mức giảm ROC-AUC trung bình khi hoán vị (± std)")
    fig.suptitle("So sánh độ quan trọng hoán vị (Permutation Importance) · Màu cam là đặc trưng mới", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig09_permutation_importance.png")

    # ------------------------------------------------------------------
    # 3. PDP & ICE (Partial Dependence Plot & Individual Conditional Expectation)
    # ------------------------------------------------------------------
    print("3. Tính và vẽ biểu đồ PDP & ICE cho 4 đặc trưng tài chính hàng đầu...", flush=True)
    pdp_features = [
        ("credit_score", "Điểm tín dụng (credit_score)"),
        ("debt_to_income_ratio", "Tỷ lệ nợ trên thu nhập (DTI)"),
        ("credit_risk_score", "Chỉ số rủi ro lịch sử tín dụng (credit_risk_score)"),
        ("credit_history_years", "Thâm niên lịch sử tín dụng (năm)"),
    ]
    val_sub = val_fe.sample(n=1000, random_state=SEED).copy()
    for col_name in val_sub.columns:
        if col_name not in CAT_COLUMNS:
            val_sub[col_name] = val_sub[col_name].astype(float)
    ice_rng = np.random.default_rng(SEED)
    ice_sample_idx = ice_rng.choice(len(val_sub), size=120, replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4), layout="constrained")
    pdp_summary = {}
    for ax, (feat, label) in zip(axes.ravel(), pdp_features):
        pd_res = partial_dependence(
            hgb_pipe[1:],
            val_sub,
            features=[feat],
            kind="both",
            grid_resolution=35,
            percentiles=(0.02, 0.98),
        )
        grid_vals = pd_res["grid_values"][0]
        hgb_avg = pd_res["average"][0]
        hgb_indiv = pd_res["individual"][0]

        # Vẽ 120 đường ICE cá nhân của HGB
        for idx_row, row_i in enumerate(ice_sample_idx):
            ax.plot(
                grid_vals,
                hgb_indiv[row_i],
                color=BLUE,
                alpha=0.14,
                linewidth=0.75,
                label="ICE – từng hồ sơ (HGB)" if idx_row == 0 else None,
            )

        # Tính PDP của Logistic + FE trên đúng lưới giá trị
        lr_avg = []
        tmp = val_sub.copy()
        for gv in grid_vals:
            tmp[feat] = gv
            lr_avg.append(float(lr_fe_pipe[1:].predict_proba(tmp)[:, 1].mean()))
        lr_avg = np.array(lr_avg)

        ax.plot(grid_vals, hgb_avg, "-", color=ORANGE, linewidth=2.8, label="PDP – HGB tối ưu (phi tuyến)")
        ax.plot(grid_vals, lr_avg, "--", color=GREEN, linewidth=2.4, label="PDP – Logistic + FE (tuyến tính)")
        ax.set(
            title=label,
            xlabel=feat,
            ylabel="Xác suất được phê duyệt dự đoán",
            ylim=(-0.03, 1.04),
        )
        ax.legend(loc="best", fontsize=8.3, framealpha=0.92)

        pdp_summary[feat] = {
            "grid_min": float(grid_vals[0]),
            "grid_max": float(grid_vals[-1]),
            "hgb_pdp_min": float(hgb_avg.min()),
            "hgb_pdp_max": float(hgb_avg.max()),
            "hgb_pdp_range": float(hgb_avg.max() - hgb_avg.min()),
            "lr_pdp_range": float(lr_avg.max() - lr_avg.min()),
            "ice_mean_std": float(np.std(hgb_indiv, axis=0).mean()),
        }
    fig.suptitle(
        "Biểu đồ phụ thuộc một phần (PDP) và kỳ vọng cá nhân (ICE) · So sánh HGB phi tuyến vs Logistic tuyến tính",
        fontsize=12.0,
        fontweight="bold",
    )
    save_fig(fig, "fig10_pdp_ice_comparison.png")

    # ------------------------------------------------------------------
    # 4. SHAP TOÀN CỤC & CỤC BỘ (TreeExplainer cho HGB & LinearExplainer cho Logistic + FE)
    # ------------------------------------------------------------------
    print("4. Tính giá trị SHAP (TreeExplainer cho HGB & LinearExplainer cho Logistic + FE)...", flush=True)
    train_fe = engineer_features(train.X)
    hgb_prep = hgb_pipe.named_steps["prep"]
    hgb_clf = hgb_pipe.named_steps["clf"]
    lr_prep = lr_fe_pipe.named_steps["prep"]
    lr_clf = lr_fe_pipe.named_steps["clf"]

    # Mẫu đại diện 2.000 hồ sơ từ tập Validation cho SHAP toàn cục
    rng = np.random.default_rng(SEED)
    shap_idx = rng.choice(len(val_fe), size=2000, replace=False)
    val_fe_sample = val_fe.iloc[shap_idx]

    X_val_hgb = hgb_prep.transform(val_fe_sample)
    hgb_enc_names = list(hgb_prep.get_feature_names_out())
    tree_explainer = shap.TreeExplainer(hgb_clf)
    shap_hgb_raw = tree_explainer.shap_values(X_val_hgb)
    if isinstance(shap_hgb_raw, list):
        shap_hgb_raw = shap_hgb_raw[1]
    elif shap_hgb_raw.ndim == 3:
        shap_hgb_raw = shap_hgb_raw[:, :, 1]
    shap_hgb_23 = aggregate_encoded_to_23(shap_hgb_raw, hgb_enc_names, features_23)
    hgb_base_val = float(np.atleast_1d(tree_explainer.expected_value)[-1])

    # LinearExplainer cho Logistic Regression + FE trên đúng 2.000 mẫu đó
    X_tr_lr = lr_prep.transform(train_fe.sample(n=3000, random_state=SEED))
    X_val_lr = lr_prep.transform(val_fe_sample)
    lr_enc_names = list(lr_prep.get_feature_names_out())
    lin_explainer = shap.LinearExplainer(lr_clf, X_tr_lr)
    shap_lr_raw = lin_explainer.shap_values(X_val_lr)
    shap_lr_23 = aggregate_encoded_to_23(shap_lr_raw, lr_enc_names, features_23)

    shap_hgb_mean_abs = {f: float(np.mean(np.abs(shap_hgb_23[:, i]))) for i, f in enumerate(features_23)}
    shap_lr_mean_abs = {f: float(np.mean(np.abs(shap_lr_23[:, i]))) for i, f in enumerate(features_23)}
    lr_coef_23 = aggregate_coef_to_23(lr_clf.coef_[0], lr_enc_names, features_23)

    # Hình 11: SHAP Toàn cục cho HGB (Mean |SHAP| + Beeswarm tùy biến rõ ràng)
    top15_shap = sorted(shap_hgb_mean_abs.items(), key=lambda kv: kv[1], reverse=True)[:15]
    top15_names = [k for k, _ in top15_shap]
    top15_idx = [features_23.index(k) for k in top15_names]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.2), layout="constrained")
    # (a) Bar Mean |SHAP|
    y_pos = np.arange(len(top15_names))
    bar_colors = [ORANGE if k in NEW_COLUMNS else BLUE for k in top15_names]
    axes[0].barh(y_pos, [v for _, v in top15_shap], color=bar_colors)
    axes[0].set_yticks(y_pos, top15_names)
    axes[0].invert_yaxis()
    axes[0].set(
        title="(a) Độ quan trọng toàn cục Mean |SHAP| (log-odds)",
        xlabel="Giá trị trung bình |SHAP| (tác động tới log-odds)",
    )

    # (b) Beeswarm tùy biến cho 15 đặc trưng hàng đầu (tô màu theo giá trị đặc trưng chuẩn hóa phân vị)
    cmap = plt.get_cmap("coolwarm")
    jitter_rng = np.random.default_rng(SEED)
    for row_i, (fname, fidx) in enumerate(zip(top15_names, top15_idx)):
        sv = shap_hgb_23[:, fidx]
        if fname in CAT_COLUMNS:
            # Mã hóa thứ tự theo tỷ lệ duyệt trung bình để tô màu trực quan
            codes = val_fe_sample[fname].astype("category").cat.codes.to_numpy(dtype=float)
            c_norm = (codes - codes.min()) / max(codes.max() - codes.min(), 1e-9)
        else:
            vals_num = val_fe_sample[fname].to_numpy(dtype=float)
            lo, hi = np.percentile(vals_num, [2, 98])
            c_norm = np.clip((vals_num - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        y_jit = row_i + jitter_rng.normal(0.0, 0.16, size=len(sv))
        sc = axes[1].scatter(sv, y_jit, c=c_norm, cmap=cmap, s=7, alpha=0.55, edgecolors="none")
    axes[1].axvline(0.0, color=GRAY, linestyle="--", linewidth=1.0)
    axes[1].set_yticks(y_pos, top15_names)
    axes[1].invert_yaxis()
    axes[1].set(
        title="(b) Biểu đồ phân tán SHAP (Beeswarm) · 2.000 hồ sơ",
        xlabel="Giá trị SHAP (đẩy về Từ chối ← 0 → đẩy về Phê duyệt)",
    )
    cbar = fig.colorbar(sc, ax=axes[1], fraction=0.04, pad=0.02)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Thấp", "Cao"])
    cbar.set_label("Giá trị đặc trưng", fontsize=9)
    fig.suptitle("Phân tích diễn giải toàn cục bằng SHAP cho HistGradientBoosting tối ưu", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig11_shap_global_hgb.png")

    # ------------------------------------------------------------------
    # 5. SHAP CỤC BỘ: Giải thích 4 hồ sơ điển hình trên tập Test (TP, TN, FP, FN)
    # ------------------------------------------------------------------
    print("5. Chọn 4 hồ sơ điển hình trên Test (TP, TN, FP, FN) và giải thích cục bộ bằng SHAP...", flush=True)
    test_probs = hgb_pipe.predict_proba(test.X)[:, 1]
    test_preds = (test_probs >= 0.50).astype(int)
    test_y_np = test.y.to_numpy()

    tp_candidates = np.where((test_y_np == 1) & (test_preds == 1) & (test_probs >= 0.92) & (test_probs <= 0.98))[0]
    tn_candidates = np.where((test_y_np == 0) & (test_preds == 0) & (test_probs >= 0.02) & (test_probs <= 0.10))[0]
    fp_candidates = np.where((test_y_np == 0) & (test_preds == 1) & (test_probs >= 0.60) & (test_probs <= 0.85))[0]
    fn_candidates = np.where((test_y_np == 1) & (test_preds == 0) & (test_probs >= 0.18) & (test_probs <= 0.42))[0]

    case_specs = [
        ("TP", "Hồ sơ TP (Duyệt đúng – an toàn cao)", int(tp_candidates[0])),
        ("TN", "Hồ sơ TN (Từ chối đúng – rủi ro cao)", int(tn_candidates[0])),
        ("FP", "Hồ sơ FP (Duyệt nhầm – cần cảnh báo)", int(fp_candidates[0])),
        ("FN", "Hồ sơ FN (Từ chối nhầm – vùng ranh giới)", int(fn_candidates[0])),
    ]

    local_cases = []
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), layout="constrained")
    for ax, (code, title, pos_i) in zip(axes.ravel(), case_specs):
        orig_row_idx = int(test.X.index[pos_i])
        cust_id = str(df_raw.loc[orig_row_idx, "customer_id"])
        row_fe = test_fe.iloc[[pos_i]]
        X_case = hgb_prep.transform(row_fe)
        sv_raw = tree_explainer.shap_values(X_case)
        if isinstance(sv_raw, list):
            sv_raw = sv_raw[1]
        elif sv_raw.ndim == 3:
            sv_raw = sv_raw[:, :, 1]
        sv_23 = aggregate_encoded_to_23(sv_raw, hgb_enc_names, features_23)[0]
        pred_p = float(test_probs[pos_i])
        true_y = int(test_y_np[pos_i])
        log_odds_sum = float(hgb_base_val + sv_23.sum())
        prob_from_shap = float(1.0 / (1.0 + np.exp(-log_odds_sum)))

        order_abs = np.argsort(np.abs(sv_23))[::-1][:8]
        top_contribs = []
        for idx_f in order_abs:
            fname = features_23[idx_f]
            raw_v = row_fe[fname].iloc[0]
            val_str = f"{raw_v:.3f}" if isinstance(raw_v, (float, np.floating)) else str(raw_v)
            top_contribs.append({
                "feature": fname,
                "value": val_str,
                "shap": float(sv_23[idx_f]),
            })

        local_cases.append({
            "case": code,
            "customer_id": cust_id,
            "true_label": true_y,
            "pred_label": int(test_preds[pos_i]),
            "pred_proba": pred_p,
            "base_value_log_odds": hgb_base_val,
            "shap_sum_log_odds": log_odds_sum,
            "reconstructed_proba": prob_from_shap,
            "credit_score": int(test.X.iloc[pos_i]["credit_score"]),
            "dti": float(test.X.iloc[pos_i]["debt_to_income_ratio"]),
            "annual_income": int(test.X.iloc[pos_i]["annual_income"]),
            "defaults_on_file": int(test.X.iloc[pos_i]["defaults_on_file"]),
            "loan_intent": str(test.X.iloc[pos_i]["loan_intent"]),
            "top_contributions": top_contribs,
        })

        # Vẽ biểu đồ đóng góp SHAP (top 8 đặc trưng)
        labels_c = [f"{item['feature']} = {item['value']}" for item in top_contribs[::-1]]
        vals_c = [item["shap"] for item in top_contribs[::-1]]
        cols_c = [GREEN if v >= 0 else RED for v in vals_c]
        y_c = np.arange(len(labels_c))
        bars_l = ax.barh(y_c, vals_c, color=cols_c, height=0.62)
        ax.axvline(0.0, color=GRAY, linewidth=1.0)
        for bar, v in zip(bars_l, vals_c):
            offset = 0.04 if v >= 0 else -0.04
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                    va="center", ha=ha, fontsize=8.3, fontweight="bold")
        xlim_max = max(abs(min(vals_c)), abs(max(vals_c))) * 1.28 + 0.2
        ax.set_xlim(-xlim_max, xlim_max)
        ax.set_yticks(y_c, labels_c, fontsize=8.5)
        ax.set(
            title=f"{title}\n{cust_id} | Nhãn thật: {true_y} | P(Duyệt) = {pred_p:.3f} (E[f]={hgb_base_val:+.2f})",
            xlabel="Đóng góp SHAP vào log-odds phê duyệt",
        )

    fig.suptitle("Giải thích cục bộ bằng SHAP cho 4 hồ sơ điển hình trên tập Test (TP, TN, FP, FN)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig12_shap_local_cases.png")

    # ------------------------------------------------------------------
    # 6. SO SÁNH MỨC ĐỘ NHẤT QUÁN GIỮA CÁC PHƯƠNG PHÁP DIỄN GIẢI
    # ------------------------------------------------------------------
    print("6. Tính mức độ nhất quán (Spearman ρ, Kendall τ, Top-k overlap) giữa 5 thước đo XAI...", flush=True)
    methods_map = {
        "LR |w|": lr_coef_23,
        "LR Perm. Imp.": pi_lr_dict,
        "LR Mean |SHAP|": shap_lr_mean_abs,
        "HGB Perm. Imp.": pi_hgb_dict,
        "HGB Mean |SHAP|": shap_hgb_mean_abs,
    }
    method_names = list(methods_map.keys())
    m_count = len(method_names)
    spearman_mat = np.ones((m_count, m_count), dtype=float)
    kendall_mat = np.ones((m_count, m_count), dtype=float)
    top5_overlap = {}
    top10_overlap = {}

    vecs = {m: np.array([methods_map[m][f] for f in features_23]) for m in method_names}
    top5_sets = {m: set(sorted(features_23, key=lambda f: methods_map[m][f], reverse=True)[:5]) for m in method_names}
    top10_sets = {m: set(sorted(features_23, key=lambda f: methods_map[m][f], reverse=True)[:10]) for m in method_names}

    for i, mi in enumerate(method_names):
        for j, mj in enumerate(method_names):
            if i != j:
                rho, _ = spearmanr(vecs[mi], vecs[mj])
                tau, _ = kendalltau(vecs[mi], vecs[mj])
                spearman_mat[i, j] = float(rho)
                kendall_mat[i, j] = float(tau)
                if i < j:
                    pair_key = f"{mi} vs {mj}"
                    top5_overlap[pair_key] = int(len(top5_sets[mi] & top5_sets[mj]))
                    top10_overlap[pair_key] = int(len(top10_sets[mi] & top10_sets[mj]))

    # Bảng xếp hạng Top-10 theo từng phương pháp
    rank_table = []
    ranks_by_method = {}
    for m in method_names:
        order_m = sorted(features_23, key=lambda f: methods_map[m][f], reverse=True)
        ranks_by_method[m] = {f: idx + 1 for idx, f in enumerate(order_m)}
    top10_hgb_shap = sorted(features_23, key=lambda f: shap_hgb_mean_abs[f], reverse=True)[:10]
    for f in top10_hgb_shap:
        rank_table.append({
            "feature": f,
            "rank_hgb_shap": ranks_by_method["HGB Mean |SHAP|"][f],
            "rank_hgb_pi": ranks_by_method["HGB Perm. Imp."][f],
            "rank_lr_shap": ranks_by_method["LR Mean |SHAP|"][f],
            "rank_lr_pi": ranks_by_method["LR Perm. Imp."][f],
            "rank_lr_w": ranks_by_method["LR |w|"][f],
            "val_hgb_shap": shap_hgb_mean_abs[f],
            "val_hgb_pi": pi_hgb_dict[f],
            "val_lr_shap": shap_lr_mean_abs[f],
        })

    # Hình 13: Ma trận Spearman & Biểu đồ đối chiếu hạng Top-10
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), layout="constrained")
    sns.heatmap(
        spearman_mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.3, vmax=1.0,
        xticklabels=method_names, yticklabels=method_names, annot_kws={"size": 9.5, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title("(a) Tương quan hạng Spearman (ρ) giữa 5 phương pháp XAI")
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right", fontsize=8.8)
    plt.setp(axes[0].get_yticklabels(), rotation=0, fontsize=8.8)

    # (b) Tầm quan trọng chuẩn hóa [0, 1] trên 10 đặc trưng đứng đầu của HGB SHAP
    x_pos = np.arange(len(top10_hgb_shap))
    w_bar = 0.25
    norm_hgb_shap = np.array([shap_hgb_mean_abs[f] for f in top10_hgb_shap])
    norm_hgb_shap /= norm_hgb_shap.max()
    norm_hgb_pi = np.array([max(pi_hgb_dict[f], 0.0) for f in top10_hgb_shap])
    norm_hgb_pi /= norm_hgb_pi.max()
    norm_lr_shap = np.array([shap_lr_mean_abs[f] for f in top10_hgb_shap])
    norm_lr_shap /= norm_lr_shap.max()

    axes[1].barh(x_pos - w_bar, norm_hgb_shap, height=w_bar, color=ORANGE, label="HGB Mean |SHAP|")
    axes[1].barh(x_pos, norm_hgb_pi, height=w_bar, color=BLUE, label="HGB Perm. Imp.")
    axes[1].barh(x_pos + w_bar, norm_lr_shap, height=w_bar, color=GREEN, label="LR Mean |SHAP|")
    axes[1].set_yticks(x_pos, top10_hgb_shap)
    axes[1].invert_yaxis()
    axes[1].set(
        title="(b) Đối chiếu tầm quan trọng chuẩn hóa (Top-10)",
        xlabel="Độ quan trọng chuẩn hóa (chia giá trị lớn nhất = 1,0)",
        xlim=(0.0, 1.08),
    )
    axes[1].legend(loc="center right", bbox_to_anchor=(0.99, 0.25), fontsize=8.4, framealpha=0.94)
    save_fig(fig, "fig13_xai_consistency.png")

    # ------------------------------------------------------------------
    # 7. KIỂM TOÁN CÔNG BẰNG (FAIRNESS) & THÍ NGHIỆM BIẾN ĐẠI DIỆN (PROXY BIAS)
    # ------------------------------------------------------------------
    print("7. Kiểm toán công bằng (age, occupation_status) và thí nghiệm bỏ thuộc tính age...", flush=True)
    best_params_clean = {
        k.replace("clf__", ""): v for k, v in summary["grid_search_hgb"]["best_params"].items()
    }
    hgb_no_age = make_hgb(train.X.columns, add_features=True, drop_age=True, **best_params_clean)
    hgb_no_age.fit(train.X, train.y)
    no_age_prob_test = hgb_no_age.predict_proba(test.X)[:, 1]
    no_age_pred_test = (no_age_prob_test >= 0.50).astype(int)
    no_age_test_eval = evaluate(test.y, no_age_pred_test, no_age_prob_test, is_proba=True)

    age_bins = pd.cut(
        test.X["age"],
        bins=[17, 25, 35, 50, 100],
        labels=["18–25", "26–35", "36–50", ">50"],
    )
    age_order = ["18–25", "26–35", "36–50", ">50"]
    occ_order = ["Employed", "Self-Employed", "Student"]

    lr_base_prob_test = lr_base_pipe.predict_proba(test.X)[:, 1]
    lr_base_pred_test = (lr_base_prob_test >= 0.50).astype(int)

    fairness_age = {
        "logistic_baseline": compute_subgroup_fairness(test.y, lr_base_pred_test, lr_base_prob_test, age_bins, age_order),
        "hgb_full": compute_subgroup_fairness(test.y, test_preds, test_probs, age_bins, age_order),
        "hgb_no_age": compute_subgroup_fairness(test.y, no_age_pred_test, no_age_prob_test, age_bins, age_order),
    }
    fairness_occ = {
        "logistic_baseline": compute_subgroup_fairness(test.y, lr_base_pred_test, lr_base_prob_test, test.X["occupation_status"], occ_order),
        "hgb_full": compute_subgroup_fairness(test.y, test_preds, test_probs, test.X["occupation_status"], occ_order),
        "hgb_no_age": compute_subgroup_fairness(test.y, no_age_pred_test, no_age_prob_test, test.X["occupation_status"], occ_order),
    }

    # Tương quan của age với các biến khác để chứng minh Proxy Bias
    proxy_features = [
        "credit_history_years",
        "years_employed",
        "credit_score",
        "annual_income",
        "savings_assets",
        "current_debt",
        "debt_to_income_ratio",
    ]
    age_proxy_corrs = [
        {"feature": f, "corr_with_age": float(df_raw["age"].corr(df_raw[f]))}
        for f in proxy_features
    ]
    age_proxy_corrs.sort(key=lambda item: abs(item["corr_with_age"]), reverse=True)

    # Hình 14: Kiểm toán công bằng & Proxy Bias
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), layout="constrained")
    x_a = np.arange(len(age_order))
    w = 0.20
    gt_rates = [r["base_rate"] * 100 for r in fairness_age["hgb_full"]["groups"]]
    lr_rates = [r["selection_rate"] * 100 for r in fairness_age["logistic_baseline"]["groups"]]
    hgb_rates = [r["selection_rate"] * 100 for r in fairness_age["hgb_full"]["groups"]]
    noage_rates = [r["selection_rate"] * 100 for r in fairness_age["hgb_no_age"]["groups"]]

    axes[0, 0].bar(x_a - 1.5 * w, gt_rates, width=w, color=GRAY, label="Thực tế (Nhãn gốc)")
    axes[0, 0].bar(x_a - 0.5 * w, lr_rates, width=w, color=BLUE, label="Logistic KT2")
    axes[0, 0].bar(x_a + 0.5 * w, hgb_rates, width=w, color=ORANGE, label="HGB tối ưu (đủ biến)")
    axes[0, 0].bar(x_a + 1.5 * w, noage_rates, width=w, color=GREEN, label="HGB bỏ biến age")
    axes[0, 0].set_xticks(x_a, age_order)
    axes[0, 0].set(
        title=(
            f"(a) Tỷ lệ phê duyệt theo nhóm tuổi trên Test\n"
            f"DIR: HGB đủ={fairness_age['hgb_full']['disparate_impact']:.3f} | "
            f"HGB bỏ age={fairness_age['hgb_no_age']['disparate_impact']:.3f}"
        ),
        xlabel="Nhóm độ tuổi",
        ylabel="Tỷ lệ phê duyệt (%)",
        ylim=(0, 82),
    )
    axes[0, 0].legend(fontsize=8.0, loc="upper left")

    # (b) Equal Opportunity (TPR) và FPR theo nhóm tuổi (HGB đủ vs HGB bỏ age)
    tpr_full = [r["tpr"] * 100 for r in fairness_age["hgb_full"]["groups"]]
    tpr_noage = [r["tpr"] * 100 for r in fairness_age["hgb_no_age"]["groups"]]
    fpr_full = [r["fpr"] * 100 for r in fairness_age["hgb_full"]["groups"]]
    fpr_noage = [r["fpr"] * 100 for r in fairness_age["hgb_no_age"]["groups"]]
    axes[0, 1].plot(age_order, tpr_full, "o-", color=ORANGE, linewidth=2.0, label="TPR – HGB đủ biến")
    axes[0, 1].plot(age_order, tpr_noage, "s--", color=GREEN, linewidth=1.8, label="TPR – HGB bỏ age")
    axes[0, 1].plot(age_order, fpr_full, "^-", color=RED, linewidth=1.8, label="FPR – HGB đủ biến")
    axes[0, 1].plot(age_order, fpr_noage, "v--", color=PURPLE, linewidth=1.6, label="FPR – HGB bỏ age")
    axes[0, 1].set(
        title="(b) Công bằng cơ hội (TPR) và tỷ lệ duyệt nhầm (FPR) theo tuổi",
        xlabel="Nhóm độ tuổi",
        ylabel="Tỷ lệ (%)",
        ylim=(0, 102),
    )
    axes[0, 1].legend(fontsize=8.2, loc="center right")

    # (c) Theo tình trạng nghề nghiệp (occupation_status)
    x_o = np.arange(len(occ_order))
    occ_gt = [r["base_rate"] * 100 for r in fairness_occ["hgb_full"]["groups"]]
    occ_lr = [r["selection_rate"] * 100 for r in fairness_occ["logistic_baseline"]["groups"]]
    occ_hgb = [r["selection_rate"] * 100 for r in fairness_occ["hgb_full"]["groups"]]
    axes[1, 0].bar(x_o - 0.24, occ_gt, width=0.24, color=GRAY, label="Thực tế")
    axes[1, 0].bar(x_o, occ_lr, width=0.24, color=BLUE, label="Logistic KT2")
    axes[1, 0].bar(x_o + 0.24, occ_hgb, width=0.24, color=ORANGE, label="HGB tối ưu")
    axes[1, 0].set_xticks(x_o, occ_order)
    axes[1, 0].set(
        title=(
            f"(c) Tỷ lệ phê duyệt theo nghề nghiệp\n"
            f"DIR (HGB) = {fairness_occ['hgb_full']['disparate_impact']:.3f} | "
            f"EOD = {fairness_occ['hgb_full']['eo_diff']:.3f}"
        ),
        xlabel="Tình trạng nghề nghiệp (occupation_status)",
        ylabel="Tỷ lệ phê duyệt (%)",
        ylim=(0, 78),
    )
    axes[1, 0].legend(fontsize=8.3)

    # (d) Tương quan giữa age và các biến đại diện (Proxy Bias)
    p_names = [item["feature"] for item in age_proxy_corrs][::-1]
    p_vals = [item["corr_with_age"] for item in age_proxy_corrs][::-1]
    p_cols = [RED if abs(v) >= 0.30 else BLUE for v in p_vals]
    axes[1, 1].barh(p_names, p_vals, color=p_cols, height=0.6)
    axes[1, 1].axvline(0, color=GRAY, linewidth=1.0)
    for i, v in enumerate(p_vals):
        axes[1, 1].text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.3f}",
                        va="center", ha="left" if v >= 0 else "right", fontsize=8.8, fontweight="bold")
    axes[1, 1].set(
        title="(d) Tương quan Pearson với độ tuổi (minh chứng biến đại diện)",
        xlabel="Hệ số tương quan r với age",
        xlim=(-0.15, 0.85),
    )

    fig.suptitle("Kiểm toán công bằng thuật toán (Fairness) và hiệu ứng biến đại diện (Proxy Bias)", fontsize=12.5, fontweight="bold")
    save_fig(fig, "fig14_fairness_audit.png")

    # Lưu tóm tắt XAI & Fairness ra JSON
    xai_summary = {
        "permutation_importance_hgb": [
            {"feature": f, "mean": pi_hgb_dict[f], "std": pi_hgb_std[f]}
            for f in sorted(features_23, key=lambda k: pi_hgb_dict[k], reverse=True)
        ],
        "permutation_importance_lr": [
            {"feature": f, "mean": pi_lr_dict[f], "std": pi_lr_std[f]}
            for f in sorted(features_23, key=lambda k: pi_lr_dict[k], reverse=True)
        ],
        "pdp_ice": pdp_summary,
        "shap_global": {
            "sample_size": 2000,
            "hgb_base_value_log_odds": hgb_base_val,
            "hgb_mean_abs": [
                {"feature": f, "mean_abs_shap": shap_hgb_mean_abs[f]}
                for f in sorted(features_23, key=lambda k: shap_hgb_mean_abs[k], reverse=True)
            ],
            "lr_mean_abs": [
                {"feature": f, "mean_abs_shap": shap_lr_mean_abs[f]}
                for f in sorted(features_23, key=lambda k: shap_lr_mean_abs[k], reverse=True)
            ],
        },
        "shap_local_cases": local_cases,
        "xai_consistency": {
            "methods": method_names,
            "spearman_matrix": spearman_mat.tolist(),
            "kendall_matrix": kendall_mat.tolist(),
            "top5_overlap": top5_overlap,
            "top10_overlap": top10_overlap,
            "rank_table_top10": rank_table,
        },
        "fairness": {
            "age": fairness_age,
            "occupation_status": fairness_occ,
            "hgb_no_age_test_eval": no_age_test_eval,
            "age_proxy_correlations": age_proxy_corrs,
        },
    }
    XAI_SUMMARY_PATH.write_text(json.dumps(xai_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== TÓM TẮT XAI & FAIRNESS ===", flush=True)
    print("  Top-5 HGB SHAP:", [r["feature"] for r in xai_summary["shap_global"]["hgb_mean_abs"][:5]])
    print("  Top-5 HGB PI  :", [r["feature"] for r in xai_summary["permutation_importance_hgb"][:5]])
    print(f"  Spearman(HGB SHAP, HGB PI) = {spearman_mat[3, 4]:.4f}")
    print(f"  Spearman(LR SHAP, HGB SHAP) = {spearman_mat[2, 4]:.4f}")
    print(f"  Age DIR: HGB full={fairness_age['hgb_full']['disparate_impact']:.4f}, "
          f"HGB no-age={fairness_age['hgb_no_age']['disparate_impact']:.4f}, "
          f"No-age Test AUC={no_age_test_eval['ROC-AUC']:.5f}")
    print(f"Đã lưu kết quả XAI & Fairness tại: {XAI_SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(1):
        run_xai_and_fairness()
