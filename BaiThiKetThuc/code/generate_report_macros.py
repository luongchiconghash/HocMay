"""Tự động sinh tệp results.tex chứa toàn bộ số liệu và hàng bảng LaTeX từ hai tệp JSON kết quả."""

import json
from pathlib import Path

from workflow_final import MODEL_SHORT_NAMES, ROOT, SUMMARY_PATH, XAI_SUMMARY_PATH

REPORT_DIR = ROOT / "Nhom13_bao_cao_cuoi_ky"
TEX_PATH = REPORT_DIR / "results.tex"
ESCAPE = str.maketrans({"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "→": r"$\rightarrow$", "–": "--"})


def esc(value):
    return str(value).translate(ESCAPE)


def num(value, decimals=4):
    return f"{float(value):.{decimals}f}".replace(".", ",")


def mnum(value, decimals=4):
    """Số thập phân trong môi trường toán LaTeX dùng {,} theo quy cách ICTU."""
    return f"{float(value):.{decimals}f}".replace(".", "{,}")


def smnum(value, decimals=4):
    return f"{float(value):+.{decimals}f}".replace(".", "{,}")


def snum(value, decimals=4):
    return f"{float(value):+.{decimals}f}".replace(".", ",")


def pct(value, decimals=2):
    return num(float(value) * 100.0, decimals) + r"\%"


def spct(value, decimals=2):
    return snum(float(value), decimals) + r"\%"


def intr(value):
    return f"{int(round(value)):,}".replace(",", ".")


def sci(value):
    mantissa, exp = f"{float(value):.2e}".split("e")
    mantissa_vn = mantissa.replace(".", "{,}")
    exp_int = int(exp)
    return rf"${mantissa_vn} \times 10^{{{exp_int}}}$"


def cmd(name, value):
    bs = chr(92)
    return f"{bs}newcommand{{{bs}{name}}}{{{value}}}"


def table_cmd(name, rows):
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    return cmd(name, "%\n" + body + "\n")


def main():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    xai = json.loads(XAI_SUMMARY_PATH.read_text(encoding="utf-8"))

    env = summary["environment"]
    eda = summary["eda"]
    mv = summary["matrix_verification"]
    mlp_chk = mv["mlp_backprop_check"]
    selected = summary["selection"]["model_id"]

    cv = {r["id"]: r for r in summary["cv_results"]}
    val = {r["id"]: r for r in summary["val_results"]}
    test = {r["id"]: r for r in summary["test_results"]}
    latency = summary["latency_ms_per_1000_samples"]

    base_t = test["baseline"]
    fin_t = test[selected]
    fin_cv = cv[selected]
    fin_val = val[selected]
    base_err = base_t["FP"] + base_t["FN"]
    fin_err = fin_t["FP"] + fin_t["FN"]

    grid = summary["grid_search_hgb"]
    best_p = grid["best_params"]
    cal = summary["calibration_validation"]
    ct = summary["cost_threshold_test"]

    # XAI & Consistency
    shap_hgb_top = xai["shap_global"]["hgb_mean_abs"]
    pi_hgb_top = xai["permutation_importance_hgb"]
    cons = xai["xai_consistency"]
    sp_mat = cons["spearman_matrix"]
    kd_mat = cons["kendall_matrix"]
    # Thứ tự methods: 0: LR |w|, 1: LR PI, 2: LR SHAP, 3: HGB PI, 4: HGB SHAP
    cases = {c["case"]: c for c in xai["shap_local_cases"]}

    # Fairness
    fa = xai["fairness"]["age"]
    fo = xai["fairness"]["occupation_status"]
    no_age_eval = xai["fairness"]["hgb_no_age_test_eval"]

    def_map = {r["defaults_on_file"]: r for r in eda["defaults_approval"]}

    macros = {
        # Môi trường
        "EnvPython": esc(env["python"]),
        "EnvSklearn": esc(env["scikit_learn"]),
        "EnvNumpy": esc(env["numpy"]),
        "EnvPandas": esc(env["pandas"]),
        "EnvShap": esc(env["shap"]),
        "EnvStreamlit": esc(env["streamlit"]),
        # EDA
        "EdaTotal": intr(eda["n_rows"]),
        "EdaApproved": intr(eda["approved_count"]),
        "EdaRejected": intr(eda["rejected_count"]),
        "EdaApprovedPct": pct(eda["approved_rate"]),
        "EdaRejectedPct": pct(1.0 - eda["approved_rate"]),
        "EdaLtiPtiCorr": num(eda["lti_pti_corr"], 4),
        "EdaAgeHistCorr": num(eda["age_credit_history_corr"], 3),
        "EdaAgeEmpCorr": num(eda["age_years_employed_corr"], 3),
        "EdaDefaultZeroRate": pct(def_map[0]["approval_rate"]),
        "EdaDefaultOneRate": pct(def_map[1]["approval_rate"]),
        "EdaDefaultOneCount": intr(def_map[1]["count"]),
        "EdaCreditMean": num(eda["credit_score_stats"]["mean"], 2),
        "EdaCreditStd": num(eda["credit_score_stats"]["std"], 2),
        "EdaAgeMean": num(eda["age_stats"]["mean"], 2),
        "EdaAgeStd": num(eda["age_stats"]["std"], 2),
        "EdaIncomeMean": intr(eda["annual_income_stats"]["mean"]),
        "EdaIncomeMedian": intr(eda["annual_income_stats"]["median"]),
        "EdaDtiMean": num(eda["dti_stats"]["mean"], 3),
        "EdaDtiMedian": num(eda["dti_stats"]["median"], 3),
        # Kiểm chứng ma trận NumPy (Bài 4, 5, 9)
        "MatIters": intr(mv["n_iters"]),
        "MatEta": num(mv["eta"], 1),
        "MatLambda": num(mv["reg_lambda"], 1),
        "MatLossInit": num(mv["loss_init"], 4),
        "MatLossFinal": num(mv["loss_final"], 4),
        "MatGradDiff": sci(mv["max_grad_diff"]),
        "MatValAucGD": num(mv["val_auc_numpy_gd"], 5),
        "MatValAucSK": num(mv["val_auc_sklearn"], 5),
        "MatProbaMae": num(mv["val_proba_mae"], 4),
        "MatPredAgree": pct(mv["val_pred_agreement"]),
        "MatWeightDiff": num(mv["max_weight_diff"], 4),
        "MlpGradDiff": sci(mlp_chk["max_grad_diff_W2"]),
        "MlpLossBefore": num(mlp_chk["loss_before"], 4),
        "MlpLossAfter": num(mlp_chk["loss_after"], 4),
        "MlpParams": intr(mlp_chk["n_params"]),
        # Mô hình chính & đối chứng
        "FinalModelName": esc(MODEL_SHORT_NAMES[selected]),
        "FinalTrainAUC": num(fin_cv["Train AUC"], 4),
        "FinalCVAUC": num(fin_cv["CV ROC-AUC"], 5),
        "FinalCVStd": num(fin_cv["CV ROC-AUC std"], 5),
        "FinalValAUC": num(fin_val["ROC-AUC"], 5),
        "FinalTestAUC": num(fin_t["ROC-AUC"], 5),
        "FinalTestAcc": pct(fin_t["Accuracy"]),
        "FinalTestF1": num(fin_t["F1-Macro"], 4),
        "FinalTestPR": num(fin_t["PR-AUC"], 4),
        "FinalTestPrec": num(fin_t["Precision"], 4),
        "FinalTestRec": num(fin_t["Recall"], 4),
        "FinalTestSpec": num(fin_t["Specificity"], 4),
        "FinalTestBrier": num(fin_t["Brier"], 5),
        "FinalTestLogLoss": num(fin_t["LogLoss"], 4),
        "FinalTestFP": intr(fin_t["FP"]),
        "FinalTestFN": intr(fin_t["FN"]),
        "FinalTestErrors": intr(fin_err),
        "FinalLatency": num(latency[selected], 2),
        "BaseCVAUC": num(cv["baseline"]["CV ROC-AUC"], 5),
        "BaseCVStd": num(cv["baseline"]["CV ROC-AUC std"], 5),
        "BaseValAUC": num(val["baseline"]["ROC-AUC"], 5),
        "BaseTestAUC": num(base_t["ROC-AUC"], 5),
        "BaseTestAcc": pct(base_t["Accuracy"]),
        "BaseTestF1": num(base_t["F1-Macro"], 4),
        "BaseTestPR": num(base_t["PR-AUC"], 4),
        "BaseTestPrec": num(base_t["Precision"], 4),
        "BaseTestRec": num(base_t["Recall"], 4),
        "BaseTestSpec": num(base_t["Specificity"], 4),
        "BaseTestBrier": num(base_t["Brier"], 5),
        "BaseTestFP": intr(base_t["FP"]),
        "BaseTestFN": intr(base_t["FN"]),
        "BaseTestErrors": intr(base_err),
        "MlpCVAUC": num(cv["mlp"]["CV ROC-AUC"], 5),
        "MlpTestAUC": num(test["mlp"]["ROC-AUC"], 5),
        "MlpTestAcc": pct(test["mlp"]["Accuracy"]),
        "MlpTestF1": num(test["mlp"]["F1-Macro"], 4),
        "RfCVAUC": num(cv["rf"]["CV ROC-AUC"], 5),
        "RfTestAUC": num(test["rf"]["ROC-AUC"], 5),
        "AdaCVAUC": num(cv["adaboost"]["CV ROC-AUC"], 5),
        "GbdtCVAUC": num(cv["gbdt"]["CV ROC-AUC"], 5),
        "GbdtTestAUC": num(test["gbdt"]["ROC-AUC"], 5),
        "StackCVAUC": num(cv["stacking"]["CV ROC-AUC"], 5),
        "StackTestAUC": num(test["stacking"]["ROC-AUC"], 5),
        "ErrorsReduced": intr(base_err - fin_err),
        "ErrorsReducedPct": pct((base_err - fin_err) / base_err),
        "CVTestGap": num(abs(fin_cv["CV ROC-AUC"] - fin_t["ROC-AUC"]), 5),
        "TrainTestGap": num(abs(fin_cv["Train AUC"] - fin_t["ROC-AUC"]), 5),
        "BestRate": num(best_p["clf__learning_rate"], 2),
        "BestDepth": str(best_p["clf__max_depth"]),
        "BestIter": str(best_p["clf__max_iter"]),
        "BestLTwo": num(best_p["clf__l2_regularization"], 2),
        # Hiệu chuẩn & Ngưỡng chi phí
        "CalRawBrier": num(cal["raw"]["val_brier"], 5),
        "CalSigBrier": num(cal["sigmoid"]["val_brier"], 5),
        "CalIsoBrier": num(cal["isotonic"]["val_brier"], 5),
        "CalRawLogLoss": num(cal["raw"]["val_log_loss"], 4),
        "CalIsoLogLoss": num(cal["isotonic"]["val_log_loss"], 4),
        "OptTau": num(ct["optimal_threshold"], 2),
        "CostTestDefault": intr(ct["test_cost_default"]),
        "CostTestOpt": intr(ct["test_cost_optimal"]),
        "CostTestRedPct": pct(ct["test_cost_reduction_pct"] / 100.0),
        "OptTestFP": intr(ct["optimal_metrics"]["FP"]),
        "OptTestFN": intr(ct["optimal_metrics"]["FN"]),
        "OptTestSpec": num(ct["optimal_metrics"]["Specificity"], 4),
        "OptTestRec": num(ct["optimal_metrics"]["Recall"], 4),
        "OptTestAcc": pct(ct["optimal_metrics"]["Accuracy"]),
        "OptTestF1": num(ct["optimal_metrics"]["F1-Macro"], 4),
        # XAI toàn cục, cục bộ & nhất quán
        "HgbBaseLogOdds": snum(xai["shap_global"]["hgb_base_value_log_odds"], 3),
        "TopOneHgbShap": r"\texttt{" + esc(shap_hgb_top[0]["feature"]) + "}",
        "TopOneHgbShapVal": num(shap_hgb_top[0]["mean_abs_shap"], 3),
        "TopTwoHgbShap": r"\texttt{" + esc(shap_hgb_top[1]["feature"]) + "}",
        "TopTwoHgbShapVal": num(shap_hgb_top[1]["mean_abs_shap"], 3),
        "TopThreeHgbShap": r"\texttt{" + esc(shap_hgb_top[2]["feature"]) + "}",
        "TopThreeHgbShapVal": num(shap_hgb_top[2]["mean_abs_shap"], 3),
        "TopOneHgbPI": r"\texttt{" + esc(pi_hgb_top[0]["feature"]) + "}",
        "TopOneHgbPIVal": num(pi_hgb_top[0]["mean"], 4),
        "SpearmanHgbShapPI": num(sp_mat[3][4], 4),
        "KendallHgbShapPI": num(kd_mat[3][4], 4),
        "SpearmanLrShapHgbShap": num(sp_mat[2][4], 4),
        "SpearmanLrWHgbShap": num(sp_mat[0][4], 4),
        "SpearmanLrShapPI": num(sp_mat[1][2], 4),
        "TopFiveOverlapHgbShapPI": str(cons["top5_overlap"]["HGB Perm. Imp. vs HGB Mean |SHAP|"]),
        "TopTenOverlapHgbShapPI": str(cons["top10_overlap"]["HGB Perm. Imp. vs HGB Mean |SHAP|"]),
        "TopFiveOverlapLrHgbShap": str(cons["top5_overlap"]["LR Mean |SHAP| vs HGB Mean |SHAP|"]),
        "CaseTPId": r"\texttt{" + esc(cases["TP"]["customer_id"]) + "}",
        "CaseTPProb": pct(cases["TP"]["pred_proba"]),
        "CaseTNId": r"\texttt{" + esc(cases["TN"]["customer_id"]) + "}",
        "CaseTNProb": pct(cases["TN"]["pred_proba"]),
        "CaseFPId": r"\texttt{" + esc(cases["FP"]["customer_id"]) + "}",
        "CaseFPProb": pct(cases["FP"]["pred_proba"]),
        "CaseFNId": r"\texttt{" + esc(cases["FN"]["customer_id"]) + "}",
        "CaseFNProb": pct(cases["FN"]["pred_proba"]),
        # Fairness & Proxy Bias
        "AgeDirLR": num(fa["logistic_baseline"]["disparate_impact"], 3),
        "AgeDirHgbFull": num(fa["hgb_full"]["disparate_impact"], 3),
        "AgeDirHgbNoAge": num(fa["hgb_no_age"]["disparate_impact"], 3),
        "AgeDpdHgbFull": num(fa["hgb_full"]["dp_diff"], 3),
        "AgeDpdHgbNoAge": num(fa["hgb_no_age"]["dp_diff"], 3),
        "AgeEodHgbFull": num(fa["hgb_full"]["eo_diff"], 3),
        "AgeEodHgbNoAge": num(fa["hgb_no_age"]["eo_diff"], 3),
        "AgeFprGapHgbFull": num(fa["hgb_full"]["fpr_diff"], 3),
        "NoAgeTestAUC": num(no_age_eval["ROC-AUC"], 5),
        "NoAgeTestAcc": pct(no_age_eval["Accuracy"]),
        "NoAgeAucDelta": snum(no_age_eval["ROC-AUC"] - fin_t["ROC-AUC"], 5),
        "OccDirHgbFull": num(fo["hgb_full"]["disparate_impact"], 3),
        "OccEodHgbFull": num(fo["hgb_full"]["eo_diff"], 3),
    }

    lines = ["% Tệp tự động sinh từ final_experiment_summary.json và xai_fairness_summary.json."]
    lines.extend(cmd(k, v) for k, v in macros.items())

    # Bảng ngoại lai IQR
    lines.append(table_cmd("TableOutliersRows", [
        (
            r"\texttt{" + esc(r["feature"]) + "}",
            num(r["q1"], 2),
            num(r["median"], 2),
            num(r["q3"], 2),
            intr(r["outliers"]),
            num(r["outlier_pct"], 2) + r"\%",
        )
        for r in eda["outliers_iqr"]
    ]))

    # Bảng 15 mô hình trên 5-fold CV
    lines.append(table_cmd("TableCVRows", [
        (
            esc(MODEL_SHORT_NAMES[r["id"]]),
            f"${mnum(r['Train AUC'], 4)}$",
            f"${mnum(r['CV ROC-AUC'], 5)} \\pm {mnum(r['CV ROC-AUC std'], 5)}$",
            pct(r["CV Accuracy"]),
            f"${mnum(r['CV F1-Macro'], 4)}$",
            f"${mnum(r['CV Time (s)'], 2)}$",
        )
        for r in summary["cv_results"]
    ]))

    # Bảng lỗi baseline trên Validation
    lines.append(table_cmd("TableErrorProfileRows", [
        (
            esc(r["Nhóm"]),
            intr(r["Số hồ sơ"]),
            num(r["credit_score"], 1),
            num(r["debt_to_income_ratio"], 3),
            intr(r["annual_income"]),
            num(r["interest_rate"], 2) + r"\%",
        )
        for r in summary["baseline_val_error_profile"]
    ]))

    # Bảng top 5 GridSearchCV
    lines.append(table_cmd("TableGridTopRows", [
        (
            str(r["rank"]),
            f"${mnum(r['params']['clf__learning_rate'], 2)}$",
            str(r["params"]["clf__max_depth"]),
            str(r["params"]["clf__max_iter"]),
            f"${mnum(r['params']['clf__l2_regularization'], 2)}$",
            f"${mnum(r['mean_roc_auc'], 5)} \\pm {mnum(r['std_roc_auc'], 5)}$",
        )
        for r in grid["rows"][:5]
    ]))

    # Bảng Ablation Study
    lines.append(table_cmd("TableAblationRows", [
        (
            esc(r["So sánh"]),
            f"${mnum(r['AUC trước'], 5)}$",
            f"${mnum(r['AUC sau'], 5)}$",
            f"${smnum(r['Δ ROC-AUC'], 5)}$",
            f"${smnum(r['Δ Accuracy (điểm %)'], 2)}$",
            f"${smnum(r['Δ F1-Macro'], 4)}$",
        )
        for r in summary["ablation_study"]
    ]))

    # Bảng đánh giá trên Test độc lập
    lines.append(table_cmd("TableTestRows", [
        (
            esc(MODEL_SHORT_NAMES[r["id"]]),
            f"${mnum(r['ROC-AUC'], 5)}$",
            f"${mnum(r['PR-AUC'], 4)}$",
            pct(r["Accuracy"]),
            f"${mnum(r['F1-Macro'], 4)}$",
            f"${mnum(r['Specificity'], 4)}$",
            intr(r["FP"]),
            intr(r["FN"]),
        )
        for r in summary["test_results"]
    ]))

    # Bảng hiệu chuẩn xác suất trên Validation
    lines.append(table_cmd("TableCalibrationRows", [
        (
            esc(cal[k]["label"]),
            f"${mnum(cal[k]['val_roc_auc'], 5)}$",
            f"${mnum(cal[k]['val_brier'], 5)}$",
            f"${mnum(cal[k]['val_log_loss'], 4)}$",
        )
        for k in ("raw", "sigmoid", "isotonic")
    ]))

    # Bảng độ nhạy ngưỡng theo tỷ lệ chi phí trên Validation
    lines.append(table_cmd("TableCostSensitivityRows", [
        (
            f"${int(r['fp_fn_ratio'])} : 1$",
            f"${mnum(r['optimal_threshold'], 2)}$",
            f"{intr(r['val_fp_default'])} $\\rightarrow$ {intr(r['val_fp_optimal'])}",
            f"{intr(r['val_fn_default'])} $\\rightarrow$ {intr(r['val_fn_optimal'])}",
            f"{intr(r['val_cost_default'])} $\\rightarrow$ {intr(r['val_cost_optimal'])}",
            pct(r["val_cost_reduction_pct"] / 100.0),
        )
        for r in summary["cost_sensitivity_validation"]
    ]))

    # Bảng đánh đổi mô hình cuối
    trade_specs = [
        ("baseline", "Tuyến tính (đọc trực tiếp $\\mathbf{w}$, log-odds)"),
        ("mlp", "Hộp đen phi tuyến (cần hậu kiểm XAI)"),
        ("rf", "Tổ hợp Bagging (Impurity / PI / SHAP)"),
        ("gbdt", "Boosting tuần tự chậm hơn HGB"),
        ("hgb_tuned", "Tổ hợp mạnh nhất + TreeSHAP nhanh"),
        ("stacking", "Đa tầng phức tạp, khó giải thích trực tiếp"),
    ]
    lines.append(table_cmd("TableTradeoffRows", [
        (
            esc(MODEL_SHORT_NAMES[k]),
            f"${mnum(cv[k]['CV ROC-AUC'], 5)}$",
            f"${mnum(cv[k]['CV ROC-AUC std'], 5)}$",
            f"${mnum(latency[k], 2)}$",
            desc,
        )
        for k, desc in trade_specs
    ]))

    # Bảng đối chiếu hạng Top-10 XAI
    lines.append(table_cmd("TableXaiRankRows", [
        (
            r"\texttt{" + esc(r["feature"]) + "}",
            str(r["rank_hgb_shap"]),
            str(r["rank_hgb_pi"]),
            str(r["rank_lr_shap"]),
            str(r["rank_lr_pi"]),
            str(r["rank_lr_w"]),
            f"${mnum(r['val_hgb_shap'], 3)}$",
            f"${mnum(r['val_hgb_pi'], 4)}$",
        )
        for r in cons["rank_table_top10"]
    ]))

    # Bảng 4 hồ sơ cục bộ SHAP trên Test
    lines.append(table_cmd("TableShapLocalRows", [
        (
            esc(c["case"]),
            r"\texttt{" + esc(c["customer_id"]) + "}",
            f"{c['true_label']} / {c['pred_label']}",
            pct(c["pred_proba"]),
            str(c["credit_score"]),
            f"${mnum(c['dti'], 3)}$",
            r"\texttt{" + esc(c["top_contributions"][0]["feature"]) + "} ($" + smnum(c["top_contributions"][0]["shap"], 2) + "$)",
        )
        for c in xai["shap_local_cases"]
    ]))

    # Bảng công bằng theo nhóm tuổi
    lr_age_map = {g["group"]: g for g in fa["logistic_baseline"]["groups"]}
    noage_map = {g["group"]: g for g in fa["hgb_no_age"]["groups"]}
    lines.append(table_cmd("TableFairnessAgeRows", [
        (
            esc(g["group"]),
            intr(g["count"]),
            pct(g["base_rate"]),
            pct(lr_age_map[g["group"]]["selection_rate"]),
            pct(g["selection_rate"]),
            pct(noage_map[g["group"]]["selection_rate"]),
            pct(g["tpr"]),
            pct(g["fpr"]),
        )
        for g in fa["hgb_full"]["groups"]
    ]))

    # Bảng công bằng theo nghề nghiệp
    lr_occ_map = {g["group"]: g for g in fo["logistic_baseline"]["groups"]}
    lines.append(table_cmd("TableFairnessOccRows", [
        (
            esc(g["group"]),
            intr(g["count"]),
            pct(g["base_rate"]),
            pct(lr_occ_map[g["group"]]["selection_rate"]),
            pct(g["selection_rate"]),
            pct(g["tpr"]),
            pct(g["fpr"]),
            f"${mnum(g['roc_auc'], 4)}$",
        )
        for g in fo["hgb_full"]["groups"]
    ]))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã sinh tệp macro LaTeX: {TEX_PATH} ({len(macros)} macro + 13 bảng)")


if __name__ == "__main__":
    main()
