"""Đối chiếu mô tả Kaggle với CSV và mô phỏng điều kiện từ chối theo DTI."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from workflow_final import DATA_PATH, MODELS_DIR

SOURCE = "https://www.kaggle.com/datasets/parthpatel2130/realistic-loan-approval-dataset-us-and-canada"
REFERENCE = "1a71788f41d4b36a85a9b3f1f7f861971f5b30317ff4a22c2d99d34edf6e13d9"

def describe_source(df):
    def counts(frame):
        return [int(len(frame)), int(frame.loan_status.sum())]
    return {
        "source": SOURCE,
        "matches": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == REFERENCE,
        "total": counts(df),
        "dti": counts(df[df.debt_to_income_ratio > .50]),
        "default": counts(df[df.defaults_on_file > 0]),
        "products": {k: counts(v) for k, v in df.groupby("product_type")},
        "intents": {k: counts(v) for k, v in df.groupby("loan_intent")},
    }

def simulate(df, test, threshold):
    merged = test[["customer_id", "loan_status", "p_hgb"]].merge(
        df[["customer_id", "debt_to_income_ratio", "loan_status"]],
        on=["customer_id", "loan_status"], validate="one_to_one")
    if len(merged) != len(test):
        raise ValueError("Mã hoặc nhãn Test không khớp CSV")
    high = merged.debt_to_income_ratio.gt(.50)
    actual = merged.loan_status.eq(1)
    model = merged.p_hgb.ge(threshold)
    rows = []
    for name, y in (("HGB", model), ("HGB + từ chối nếu DTI > 50%", model & ~high)):
        fp = int((y & ~actual).sum())
        fn = int((~y & actual).sum())
        rows.append({"Phương án": name, "FP": fp, "FN": fn, "Tổng lỗi": fp+fn, "Điểm phạt 5:1": 5*fp+fn})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    print(json.dumps(describe_source(df), ensure_ascii=False, indent=2))
    test = pd.read_csv(MODELS_DIR / "shap_test.csv")
    for threshold in [.50, .85]:
        print("Ngưỡng",threshold)
        print(simulate(df,test,threshold).to_string(index=False))
