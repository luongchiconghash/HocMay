"""Ứng dụng Demo trực quan (Streamlit) — Bài thi kết thúc Học máy (Tuần 9, Nhóm 13).

Chạy ứng dụng bằng lệnh (từ thư mục gốc của kho mã):
    streamlit run BaiThiKetThuc/code/app.py
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from workflow_final import (
    CAT_COLUMNS,
    IMAGES_DIR,
    MODELS_DIR,
    SUMMARY_PATH,
    XAI_SUMMARY_PATH,
    engineer_features,
)

st.set_page_config(
    page_title="Dự đoán & Giải thích Phê duyệt Khoản vay — Nhóm 13",
    page_icon="🏦",
    layout="wide",
)

GREEN = "#1F7A63"
RED = "#B8332A"
GRAY = "#6C7A89"

PRESETS = {
    "Hồ sơ lành mạnh (khả năng duyệt cao)": dict(
        age=36, occupation_status="Employed", years_employed=10.5,
        annual_income=82000, credit_score=745, credit_history_years=12.0,
        savings_assets=28000, current_debt=12000, defaults_on_file=0,
        delinquencies_last_2yrs=0, derogatory_marks=0,
        product_type="Personal Loan", loan_intent="Home Improvement",
        loan_amount=15000, interest_rate=10.5, debt_to_income_ratio=0.18,
    ),
    "Hồ sơ rủi ro cao (khả năng từ chối)": dict(
        age=23, occupation_status="Student", years_employed=0.8,
        annual_income=22000, credit_score=545, credit_history_years=1.5,
        savings_assets=400, current_debt=14500, defaults_on_file=1,
        delinquencies_last_2yrs=3, derogatory_marks=2,
        product_type="Credit Card", loan_intent="Personal",
        loan_amount=18000, interest_rate=20.8, debt_to_income_ratio=0.58,
    ),
    "Hồ sơ vùng ranh giới (cần giải thích SHAP)": dict(
        age=31, occupation_status="Self-Employed", years_employed=4.2,
        annual_income=46000, credit_score=648, credit_history_years=5.5,
        savings_assets=4500, current_debt=13000, defaults_on_file=0,
        delinquencies_last_2yrs=1, derogatory_marks=0,
        product_type="Personal Loan", loan_intent="Debt Consolidation",
        loan_amount=16000, interest_rate=14.6, debt_to_income_ratio=0.31,
    ),
}


@st.cache_resource
def load_artifacts():
    hgb_pipe = joblib.load(MODELS_DIR / "best_hgb_pipeline.joblib")
    lr_pipe = joblib.load(MODELS_DIR / "logistic_baseline_pipeline.joblib")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    xai = json.loads(XAI_SUMMARY_PATH.read_text(encoding="utf-8")) if XAI_SUMMARY_PATH.exists() else None
    explainer = shap.TreeExplainer(hgb_pipe.named_steps["clf"])
    return hgb_pipe, lr_pipe, summary, xai, explainer


def aggregate_shap_row(shap_vec, encoded_names, features_23):
    agg = np.zeros(len(features_23), dtype=float)
    name_to_idx = {f: idx for idx, f in enumerate(features_23)}
    for col_idx, raw_name in enumerate(encoded_names):
        clean = raw_name.split("__", 1)[-1]
        if clean in name_to_idx:
            agg[name_to_idx[clean]] += float(shap_vec[col_idx])
        else:
            for cat in CAT_COLUMNS:
                if clean.startswith(cat + "_"):
                    agg[name_to_idx[cat]] += float(shap_vec[col_idx])
                    break
    return agg


def main():
    st.title("🏦 Hệ thống Dự đoán & Giải thích Phê duyệt Khoản vay (XAI)")
    st.caption(
        "Bài thi kết thúc Học phần Học máy — Nhóm 13 (Kiều Việt Anh & Lương Chí Công, CNTT K22H, ICTU) · "
        "Mô hình chính: HistGradientBoosting tối ưu vs Logistic Regression đối chứng"
    )

    if not (MODELS_DIR / "best_hgb_pipeline.joblib").exists():
        st.error(
            "Chưa tìm thấy tệp mô hình đã huấn luyện. Hãy chạy lệnh:\n\n"
            "`python BaiThiKetThuc/code/run_experiments_final.py`"
        )
        return

    hgb_pipe, lr_pipe, summary, xai, explainer = load_artifacts()
    opt_tau = float(summary["cost_threshold_test"]["optimal_threshold"])

    st.info("Dữ liệu mô phỏng. Kết quả mô tả nhãn phê duyệt trong CSV, không dự báo vỡ nợ.")
    tab_demo, tab_global, tab_fair, tab_cases, tab_source = st.tabs([
        "1. Dự đoán & Giải thích Hồ sơ (SHAP)",
        "2. So sánh 15 Mô hình & XAI Toàn cục",
        "3. Kiểm toán Công bằng (Fairness)",
        "4. Tra cứu SHAP trên Test",
        "5. Đối chiếu Kaggle",
    ])

    with tab_source:
        from kaggle_check import describe_source, simulate, DATA_PATH
        raw = pd.read_csv(DATA_PATH)
        src = describe_source(raw)
        st.subheader("Mô tả trên Kaggle có khớp dữ liệu?")
        st.markdown(f"[Realistic Loan Approval Dataset | US & Canada]({src['source']}) · Parth Patel2130 · Dữ liệu mô phỏng")
        st.caption("Tệp khớp phiên bản 1 của Kaggle." if src["matches"] else "Tệp khác phiên bản 1 đã đối chiếu.")
        rows = []
        for title, key in [("Toàn bộ", "total"), ("DTI > 50%", "dti"), ("Có tiền sử vỡ nợ", "default")]:
            n, approved = src[key]
            rows.append([title, n, approved, f"{approved/n:.2%}" if n else "—"])
        st.dataframe(pd.DataFrame(rows, columns=["Nhóm", "Hồ sơ", "Được duyệt", "Tỷ lệ duyệt"]), hide_index=True)
        st.write("Tác giả mô tả điều kiện từ chối tự động khi DTI vượt 50%. Dữ liệu có ngoại lệ. Tra CUST115083 ở thẻ 4 để xem SHAP của một hồ sơ có DTI 53,6% và nhãn duyệt.")
        test_file = MODELS_DIR / "shap_test.csv"
        if test_file.exists():
            cut = st.radio("Thử áp thêm điều kiện từ chối sau khi dự đoán", [0.50, 0.85], horizontal=True, format_func=lambda v: f"{v:.2f}".replace(".",","))
            st.dataframe(simulate(raw, pd.read_csv(test_file), cut), hide_index=True, width="stretch")
            st.caption("Đối chứng trên tập Test, giữ nguyên xác suất HGB. Điểm phạt giả định một FP bằng năm FN. Mô phỏng chỉ dùng để học tập.")
        else:
            st.warning("Chạy audit.py để tạo bảng dự đoán Test.")

    with tab_demo:
        preset_name = st.selectbox("Chọn nhanh hồ sơ mẫu để trình diễn:", list(PRESETS.keys()))
        p = PRESETS[preset_name]

        col_l, col_r = st.columns([1.05, 1.35], gap="large")
        with col_l:
            st.subheader("Thông tin hồ sơ khách hàng")
            c1, c2 = st.columns(2)
            age = c1.slider("Độ tuổi (age)", 18, 70, int(p["age"]))
            occupation_status = c2.selectbox(
                "Nghề nghiệp", ["Employed", "Self-Employed", "Student"],
                index=["Employed", "Self-Employed", "Student"].index(p["occupation_status"]),
            )
            years_employed = c1.number_input("Thâm niên làm việc (năm)", 0.0, 40.0, float(p["years_employed"]), step=0.5)
            annual_income = c2.number_input("Thu nhập năm (USD)", 15000, 250000, int(p["annual_income"]), step=1000)

            credit_score = c1.slider("Điểm tín dụng", 348, 850, int(p["credit_score"]))
            credit_history_years = c2.number_input("Lịch sử tín dụng (năm)", 0.0, 30.0, float(p["credit_history_years"]), step=0.5)
            savings_assets = c1.number_input("Tài sản tiết kiệm (USD)", 0, 300000, int(p["savings_assets"]), step=500)
            current_debt = c2.number_input("Dư nợ hiện tại (USD)", 0, 200000, int(p["current_debt"]), step=500)

            defaults_on_file = c1.selectbox("Tiền sử nợ xấu (defaults)", [0, 1], index=int(p["defaults_on_file"]))
            delinquencies_last_2yrs = c2.slider("Số lần trễ hạn 2 năm qua", 0, 9, int(p["delinquencies_last_2yrs"]))
            derogatory_marks = c1.slider("Ghi chú bất lợi tín dụng", 0, 4, int(p["derogatory_marks"]))
            product_type = c2.selectbox(
                "Sản phẩm vay", ["Personal Loan", "Credit Card", "Line of Credit"],
                index=["Personal Loan", "Credit Card", "Line of Credit"].index(p["product_type"]),
            )
            loan_intent = c1.selectbox(
                "Mục đích vay",
                ["Business", "Debt Consolidation", "Education", "Home Improvement", "Medical", "Personal"],
                index=["Business", "Debt Consolidation", "Education", "Home Improvement", "Medical", "Personal"].index(p["loan_intent"]),
            )
            loan_amount = c2.number_input("Số tiền vay (USD)", 500, 100000, int(p["loan_amount"]), step=500)
            interest_rate = c1.slider("Lãi suất danh nghĩa (%)", 6.0, 23.0, float(p["interest_rate"]), step=0.1)
            dti = c2.slider("Tỷ lệ nợ/thu nhập (DTI)", 0.002, 0.80, float(p["debt_to_income_ratio"]), step=0.001, format="%.3f")

            threshold_mode = st.radio(
                "Ngưỡng phê duyệt τ:",
                [f"Mặc định (τ = 0,50)", f"Kịch bản phạt 5:1 (τ* = {opt_tau:.2f})"],
                horizontal=True,
            )
            tau = 0.50 if "0,50" in threshold_mode else opt_tau

        lti = round(loan_amount / max(annual_income, 1), 3)
        pti = round(lti / 3.0, 3)

        col_l.caption("Trong ví dụ nhập tay, LTI được tính từ khoản vay và thu nhập, PTI xấp xỉ bằng một phần ba LTI. DTI nhập riêng. Ngưỡng 0,85 chọn cho HGB, áp dụng cho Logistic chỉ để so sánh.")
        row_df = pd.DataFrame([{
            "age": age,
            "occupation_status": occupation_status,
            "years_employed": years_employed,
            "annual_income": annual_income,
            "credit_score": credit_score,
            "credit_history_years": credit_history_years,
            "savings_assets": savings_assets,
            "current_debt": current_debt,
            "defaults_on_file": defaults_on_file,
            "delinquencies_last_2yrs": delinquencies_last_2yrs,
            "derogatory_marks": derogatory_marks,
            "product_type": product_type,
            "loan_intent": loan_intent,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "debt_to_income_ratio": dti,
            "loan_to_income_ratio": lti,
            "payment_to_income_ratio": pti,
        }])

        prob_hgb = float(hgb_pipe.predict_proba(row_df)[0, 1])
        prob_lr = float(lr_pipe.predict_proba(row_df)[0, 1])
        dec_hgb = "PHÊ DUYỆT" if prob_hgb >= tau else "TỪ CHỐI"
        dec_lr = "PHÊ DUYỆT" if prob_lr >= tau else "TỪ CHỐI"

        with col_r:
            st.subheader("Kết quả thẩm định & Giải trình SHAP cục bộ")
            m1, m2, m3 = st.columns(3)
            m1.metric("HGB tối ưu — P(Duyệt)", f"{prob_hgb:.2%}", dec_hgb)
            m2.metric("Logistic gốc — P(Duyệt)", f"{prob_lr:.2%}", dec_lr)
            m3.metric("Ngưỡng áp dụng τ", f"{tau:.2f}", "Chặt" if tau > 0.50 else "Chuẩn")

            row_fe = engineer_features(row_df)
            features_23 = list(row_fe.columns)
            prep = hgb_pipe.named_steps["prep"]
            X_enc = prep.transform(row_fe)
            sv_raw = explainer.shap_values(X_enc)
            if isinstance(sv_raw, list):
                sv_raw = sv_raw[1]
            elif sv_raw.ndim == 3:
                sv_raw = sv_raw[:, :, 1]
            sv_23 = aggregate_shap_row(sv_raw[0], list(prep.get_feature_names_out()), features_23)
            base_val = float(np.atleast_1d(explainer.expected_value)[-1])

            order = np.argsort(np.abs(sv_23))[::-1][:10][::-1]
            labels = []
            vals = []
            for idx in order:
                fn = features_23[idx]
                rv = row_fe[fn].iloc[0]
                vtxt = f"{rv:.3f}" if isinstance(rv, (float, np.floating)) else str(rv)
                labels.append(f"{fn} = {vtxt}")
                vals.append(sv_23[idx])

            fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
            colors = [GREEN if v >= 0 else RED for v in vals]
            bars = ax.barh(labels, vals, color=colors, height=0.62)
            ax.axvline(0.0, color=GRAY, linewidth=1.0)
            for bar, v in zip(bars, vals):
                ax.text(
                    v + (0.04 if v >= 0 else -0.04),
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:+.2f}",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=9,
                    fontweight="bold",
                )
            lim = max(abs(min(vals)), abs(max(vals)), 0.5) * 1.28
            ax.set_xlim(-lim, lim)
            ax.set(
                title=f"Top-10 đặc trưng quyết định hồ sơ (giá trị cơ sở E[f] = {base_val:+.2f})",
                xlabel="Đóng góp SHAP vào log-odds (Xanh: ủng hộ Duyệt | Đỏ: đẩy về Từ chối)",
            )
            st.pyplot(fig)
            plt.close(fig)

            # Tóm tắt nguyên nhân bằng tiếng Việt
            pos_top = sorted(zip(features_23, sv_23), key=lambda kv: kv[1], reverse=True)[:3]
            neg_top = sorted(zip(features_23, sv_23), key=lambda kv: kv[1])[:3]
            c_pos, c_neg = st.columns(2)
            with c_pos:
                st.success("**Yếu tố ủng hộ phê duyệt mạnh nhất:**\n" + "\n".join(
                    f"- `{k}` ({v:+.3f} log-odds)" for k, v in pos_top if v > 0
                ))
            with c_neg:
                st.error("**Yếu tố kéo giảm khả năng duyệt mạnh nhất:**\n" + "\n".join(
                    f"- `{k}` ({v:+.3f} log-odds)" for k, v in neg_top if v < 0
                ))

    with tab_global:
        st.subheader("Bảng đối chiếu 15 mô hình trên kiểm định chéo 5-fold (Train, N = 35.000)")
        cv_df = pd.DataFrame(summary["cv_results"])[
            ["Mô hình", "Train AUC", "CV ROC-AUC", "CV ROC-AUC std", "CV Accuracy", "CV F1-Macro", "CV Time (s)"]
        ]
        st.dataframe(cv_df.style.format({
            "Train AUC": "{:.5f}",
            "CV ROC-AUC": "{:.5f}",
            "CV ROC-AUC std": "{:.5f}",
            "CV Accuracy": "{:.2%}",
            "CV F1-Macro": "{:.4f}",
            "CV Time (s)": "{:.2f}",
        }), width="stretch")

        img_pairs = [
            ("fig04_cv_15_models.png", "fig07_test_roc_pr_cm.png"),
            ("fig10_pdp_ice_comparison.png", "fig11_shap_global_hgb.png"),
            ("fig13_xai_consistency.png", "fig08_calibration_and_cost.png"),
        ]
        for left_img, right_img in img_pairs:
            c1, c2 = st.columns(2)
            if (IMAGES_DIR / left_img).exists():
                c1.image(str(IMAGES_DIR / left_img), width="stretch")
            if (IMAGES_DIR / right_img).exists():
                c2.image(str(IMAGES_DIR / right_img), width="stretch")

    with tab_cases:
        st.subheader("Giải thích 7.500 hồ sơ Test")
        path = MODELS_DIR / "shap_test.csv"
        if path.exists():
            data = pd.read_csv(path).set_index("customer_id")
            ids = list(data.index)
            cid = st.selectbox("Mã hồ sơ",ids,index=ids.index("CUST126834") if "CUST126834" in ids else 0)
            case = data.loc[cid]
            cols = st.columns(4)
            cols[0].metric("Nhãn trong CSV", "Duyệt" if case.loan_status else "Từ chối")
            cols[1].metric("Xác suất HGB", f"{case.p_hgb:.2%}")
            for box,threshold,decision in zip(cols[2:],["0,50","0,85"],[case.pred_050,case.pred_085]):
                box.metric("Ngưỡng "+threshold, "Duyệt" if decision else "Từ chối")
            impacts=case.filter(regex="^shap_").astype(float)
            impacts.index=impacts.index.str[5:]
            impacts=impacts.sort_values(key=abs,ascending=False)
            st.caption(f"Điểm nền {case.base_log_odds:+.4f} log-odds. Thay ngưỡng không làm đổi xác suất hay giá trị SHAP.")
            st.dataframe(impacts.rename("SHAP (log-odds)").to_frame(),width="stretch")
        else:
            st.warning("Chạy python BaiThiKetThuc/code/audit.py để xuất dữ liệu SHAP.")
    with tab_fair:
        audit_path = MODELS_DIR/"audit.json"
        if audit_path.exists():
            rates=json.loads(audit_path.read_text(encoding="utf8"))["by_threshold"]
            st.subheader("Chênh lệch giữa các nhóm theo ngưỡng HGB")
            st.dataframe(pd.DataFrame([{"Ngưỡng":t,"DIR tuổi":m["age"]["dir"],"EOD tuổi":m["age"]["eod"],
                                       "DIR nghề":m["job"]["dir"],"EOD nghề":m["job"]["eod"]} for t,m in rates.items()]),width="stretch")
            st.caption("Bảng và hình chi tiết dưới đây dùng ngưỡng 0,50. Chênh lệch giữa các nhóm không xác lập nguyên nhân.")

        st.subheader("Kiểm toán công bằng theo độ tuổi (age) và nghề nghiệp (occupation_status)")
        if (IMAGES_DIR / "fig14_fairness_audit.png").exists():
            st.image(str(IMAGES_DIR / "fig14_fairness_audit.png"), width="stretch")
        if xai is not None:
            fa = xai["fairness"]["age"]
            c1, c2, c3 = st.columns(3)
            c1.metric("DIR theo tuổi — Logistic gốc", f"{fa['logistic_baseline']['disparate_impact']:.3f}")
            c2.metric("DIR theo tuổi — HGB đủ biến", f"{fa['hgb_full']['disparate_impact']:.3f}")
            c3.metric("DIR theo tuổi — HGB bỏ biến age", f"{fa['hgb_no_age']['disparate_impact']:.3f}")
            st.dataframe(pd.DataFrame(fa["hgb_full"]["groups"]), width="stretch")


if __name__ == "__main__":
    main()
