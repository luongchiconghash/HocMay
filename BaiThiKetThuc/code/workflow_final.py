"""Dữ liệu, phép toán ma trận theo giáo trình, và pipeline dùng chung cho Bài thi kết thúc (Tuần 9)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Loan_approval_data_2025.csv"
MODELS_DIR = ROOT / "models"
IMAGES_DIR = ROOT / "images"
SUMMARY_PATH = MODELS_DIR / "final_experiment_summary.json"
XAI_SUMMARY_PATH = MODELS_DIR / "xai_fairness_summary.json"

SEED = 42
CAT_COLUMNS = ("occupation_status", "product_type", "loan_intent")
NEW_COLUMNS = (
    "debt_service_ratio",
    "savings_to_loan_ratio",
    "credit_risk_score",
    "dti_interest_burden",
    "employment_stability",
)
NEW_COLUMNS_NO_AGE = (
    "debt_service_ratio",
    "savings_to_loan_ratio",
    "credit_risk_score",
    "dti_interest_burden",
)

MODEL_NAMES = {
    "dummy": "DummyClassifier (Baseline đa số)",
    "pla": "Perceptron (PLA)",
    "sgd_log": "SGDClassifier (Log-loss + GD)",
    "baseline": "Logistic Regression (KT2, gốc)",
    "logistic_fe": "Logistic Regression + FE",
    "cart": "Decision Tree (CART)",
    "svm": "SVM tuyến tính (Hinge loss)",
    "mlp": "Mạng nơ-ron MLP (ANN)",
    "rf": "Random Forest (Bagging)",
    "adaboost": "AdaBoost (Boosting)",
    "gbdt": "GradientBoosting chuẩn",
    "hgb_raw": "HistGradientBoosting (gốc)",
    "hgb_fe": "HistGradientBoosting + FE",
    "hgb_tuned": "HistGradientBoosting + FE, tối ưu",
    "stacking": "Stacking (RF + HGB + MLP + Logistic)",
}

MODEL_SHORT_NAMES = {
    "dummy": "Dummy (Baseline)",
    "pla": "Perceptron (PLA)",
    "sgd_log": "SGD (Log-loss)",
    "baseline": "Logistic KT2",
    "logistic_fe": "Logistic + FE",
    "cart": "CART",
    "svm": "SVM tuyến tính",
    "mlp": "MLP (ANN)",
    "rf": "Random Forest",
    "adaboost": "AdaBoost",
    "gbdt": "GradientBoosting",
    "hgb_raw": "HGB (gốc)",
    "hgb_fe": "HGB + FE",
    "hgb_tuned": "HGB tối ưu",
    "stacking": "Stacking",
}

HGB_GRID = {
    "clf__learning_rate": [0.05, 0.08, 0.12],
    "clf__max_depth": [6, 8],
    "clf__max_iter": [150, 200],
    "clf__l2_regularization": [0.0, 0.5],
}

SCORING = {
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
}


@dataclass(frozen=True)
class DataSplit:
    """Đóng gói ma trận đặc trưng X và vector nhãn y của một phân hoạch."""

    X: pd.DataFrame
    y: pd.Series


def load_raw_data():
    """Đọc dữ liệu gốc Loan_approval_data_2025.csv và tách (X, y)."""
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=["customer_id", "loan_status"])
    y = data["loan_status"]
    return data, X, y


def load_splits():
    """Chia phân tầng 70% Train / 15% Validation / 15% Test giống hệt KT2 và KT3."""
    _, X, y = load_raw_data()
    X_train, X_other, y_train, y_other = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_other, y_other, test_size=0.50, random_state=SEED, stratify=y_other
    )
    return DataSplit(X_train, y_train), DataSplit(X_val, y_val), DataSplit(X_test, y_test)


def stratified_cv(n_splits=5):
    """Tạo bộ chia kiểm định chéo phân tầng cố định hạt giống ngẫu nhiên."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def engineer_features(X):
    """Tạo 5 đặc trưng tài chính mới theo từng hồ sơ độc lập (không rò rỉ dữ liệu)."""
    features = X.copy()
    features["debt_service_ratio"] = (
        (X["current_debt"] + X["loan_amount"]) / (X["annual_income"] + 1.0)
    )
    features["savings_to_loan_ratio"] = X["savings_assets"] / (X["loan_amount"] + 1.0)
    features["credit_risk_score"] = (
        3.0 * X["defaults_on_file"]
        + 1.5 * X["delinquencies_last_2yrs"]
        + X["derogatory_marks"]
    )
    features["dti_interest_burden"] = X["debt_to_income_ratio"] * X["interest_rate"]
    features["employment_stability"] = (
        X["years_employed"] / (X["age"] - 18.0).clip(lower=1.0)
    )
    return features


def engineer_features_no_age(X):
    """Tạo 4 đặc trưng mới không sử dụng thuộc tính nhạy cảm age (cho thí nghiệm công bằng)."""
    features = X.drop(columns=["age"], errors="ignore").copy()
    features["debt_service_ratio"] = (
        (X["current_debt"] + X["loan_amount"]) / (X["annual_income"] + 1.0)
    )
    features["savings_to_loan_ratio"] = X["savings_assets"] / (X["loan_amount"] + 1.0)
    features["credit_risk_score"] = (
        3.0 * X["defaults_on_file"]
        + 1.5 * X["delinquencies_last_2yrs"]
        + X["derogatory_marks"]
    )
    features["dti_interest_burden"] = X["debt_to_income_ratio"] * X["interest_rate"]
    return features


def make_pipeline(classifier, columns, *, add_features=True, drop_age=False):
    """Đóng gói thiết kế đặc trưng + ColumnTransformer (fit trong từng fold) + bộ phân loại."""
    base_cols = [c for c in columns if not (drop_age and c == "age")]
    numeric = [column for column in base_cols if column not in CAT_COLUMNS]
    steps = []
    if add_features:
        if drop_age:
            numeric.extend(NEW_COLUMNS_NO_AGE)
            steps.append(("features", FunctionTransformer(engineer_features_no_age)))
        else:
            numeric.extend(NEW_COLUMNS)
            steps.append(("features", FunctionTransformer(engineer_features)))
    elif drop_age:
        steps.append(("drop_age", FunctionTransformer(_drop_age_col)))

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        (
            "cat",
            OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
            list(CAT_COLUMNS),
        ),
    ])
    steps.extend([("prep", preprocessor), ("clf", classifier)])
    return Pipeline(steps)


def _drop_age_col(X):
    """Loại bỏ cột age dùng cho FunctionTransformer có thể tuần tự hóa bằng joblib."""
    return X.drop(columns=["age"], errors="ignore")


def make_hgb(columns, *, add_features=True, drop_age=False, **overrides):
    """Khởi tạo pipeline HistGradientBoosting với cấu hình chuẩn và seed cố định."""
    params = {
        "max_depth": 6,
        "max_iter": 150,
        "learning_rate": 0.08,
        "random_state": SEED,
    }
    params.update(overrides)
    return make_pipeline(
        HistGradientBoostingClassifier(**params),
        columns,
        add_features=add_features,
        drop_age=drop_age,
    )


def make_candidates(columns):
    """Danh mục đầy đủ các thuật toán từ Bài 4 đến Bài 9 trên cùng giao thức."""
    return {
        "dummy": make_pipeline(
            DummyClassifier(strategy="most_frequent"),
            columns,
            add_features=False,
        ),
        "pla": make_pipeline(
            Perceptron(max_iter=1000, tol=1e-3, random_state=SEED),
            columns,
            add_features=False,
        ),
        "sgd_log": make_pipeline(
            SGDClassifier(
                loss="log_loss", penalty="l2", alpha=1e-4, max_iter=1000,
                tol=1e-4, random_state=SEED,
            ),
            columns,
            add_features=False,
        ),
        "baseline": make_pipeline(
            LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
            columns,
            add_features=False,
        ),
        "logistic_fe": make_pipeline(
            LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
            columns,
            add_features=True,
        ),
        "cart": make_pipeline(
            DecisionTreeClassifier(
                max_depth=8, min_samples_split=20, min_samples_leaf=10, random_state=SEED
            ),
            columns,
            add_features=True,
        ),
        "svm": make_pipeline(
            SGDClassifier(
                loss="hinge", alpha=1e-4, max_iter=1000, random_state=SEED
            ),
            columns,
            add_features=True,
        ),
        "mlp": make_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=8,
                random_state=SEED,
            ),
            columns,
            add_features=True,
        ),
        "rf": make_pipeline(
            RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_split=10,
                random_state=SEED, n_jobs=1,
            ),
            columns,
            add_features=True,
        ),
        "adaboost": make_pipeline(
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, random_state=SEED),
                n_estimators=120,
                learning_rate=0.5,
                random_state=SEED,
            ),
            columns,
            add_features=True,
        ),
        "gbdt": make_pipeline(
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=4,
                subsample=0.8,
                random_state=SEED,
            ),
            columns,
            add_features=True,
        ),
        "hgb_raw": make_hgb(columns, add_features=False),
        "hgb_fe": make_hgb(columns, add_features=True),
    }


def make_stacking(candidates):
    """Tổ hợp Stacking 4 họ khác loại: Random Forest + HGB tối ưu + MLP + Logistic."""
    return StackingClassifier(
        estimators=[
            ("rf", candidates["rf"]),
            ("hgb", candidates["hgb_tuned"]),
            ("mlp", candidates["mlp"]),
            ("lr", candidates["logistic_fe"]),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
        cv=stratified_cv(3),
        n_jobs=1,
    )


def get_model_score(estimator, X):
    """Trả về xác suất lớp 1 (predict_proba) hoặc điểm quyết định tuyến tính (decision_function)."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


def evaluate(y, prediction, score, *, is_proba=True):
    """Tính trọn bộ chỉ số đánh giá phân loại (Bài 4) cùng Brier Score và Log-loss."""
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    result = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy": float(accuracy_score(y, prediction)),
        "Precision": float(precision_score(y, prediction, zero_division=0)),
        "Recall": float(recall_score(y, prediction, zero_division=0)),
        "Specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "F1-Macro": float(f1_score(y, prediction, average="macro")),
        "ROC-AUC": float(roc_auc_score(y, score)),
        "PR-AUC": float(average_precision_score(y, score)),
    }
    if is_proba:
        clipped = np.clip(score, 1e-15, 1.0 - 1e-15)
        result["Brier"] = float(brier_score_loss(y, clipped))
        result["LogLoss"] = float(log_loss(y, clipped))
    else:
        result["Brier"] = None
        result["LogLoss"] = None
    return result


def cost_threshold_analysis(
    y, probabilities, *, fp_cost=5.0, fn_cost=1.0,
    thresholds=(0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
):
    """Đánh giá chi phí tín dụng bất đối xứng C(tau) = c_FP * FP + c_FN * FN theo ngưỡng cắt tau."""
    rows = []
    n_samples = len(y)
    for threshold in thresholds:
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        total_cost = fp_cost * fp + fn_cost * fn
        rows.append({
            "Ngưỡng": float(threshold),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Accuracy": float((tp + tn) / n_samples),
            "Precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "Recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "Specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "F1-Macro": float(f1_score(y, predicted, average="macro")),
            "Tổng chi phí": float(total_cost),
            "Chi phí TB/hồ sơ": float(total_cost / n_samples),
        })
    return pd.DataFrame(rows)


# =====================================================================
#  CÀI ĐẶT BẰNG PHÉP TOÁN MA TRẬN NUMPY THEO CÔNG THỨC BÀI 4, 5, 9
# =====================================================================
def sigmoid(s):
    """Hàm sigmoid σ(s) = 1 / (1 + exp(-s)) có chặn giá trị tránh tràn số."""
    s_safe = np.clip(s, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-s_safe))


class LogisticRegressionMatrixGD:
    """Hồi quy Logistic tự cài đặt bằng phép toán ma trận NumPy (Bài 4 & Bài 5).

    Tối ưu hàm mất mát cross-entropy có điều chuẩn L2:
        L(w) = -(1/N) * sum[y_i ln(a_i) + (1 - y_i) ln(1 - a_i)] + (lambda / (2N)) * ||w_{1:}||_2^2
    Gradient dạng ma trận:
        grad L(w) = (1/N) * X_bar^T (sigma(X_bar w) - y) + (lambda / N) * w_reg
    """

    def __init__(self, eta=0.5, reg_lambda=1.0, n_iters=600):
        self.eta = eta                  # tốc độ học η
        self.reg_lambda = reg_lambda    # hệ số điều chuẩn λ (= 1/C)
        self.n_iters = n_iters          # số vòng lặp Gradient Descent
        self.w = None                   # vector trọng số mở rộng [w_0, w_1, ..., w_d]^T
        self.loss_history = []          # lịch sử giá trị hàm mất mát L(w)

    @staticmethod
    def _augment(X):
        """Thêm cột 1 vào đầu ma trận X để tạo ma trận mở rộng X_bar kích thước N x (d+1)."""
        return np.column_stack([np.ones(X.shape[0]), X])

    def compute_loss(self, w, X_bar, y):
        """Tính hàm mất mát cross-entropy có điều chuẩn L2 (Bài 4)."""
        a = np.clip(sigmoid(X_bar @ w), 1e-15, 1.0 - 1e-15)
        ce = -np.mean(y * np.log(a) + (1.0 - y) * np.log(1.0 - a))
        reg = (self.reg_lambda / (2.0 * len(y))) * np.sum(w[1:] ** 2)
        return float(ce + reg)

    def compute_gradient(self, w, X_bar, y):
        """Tính vector gradient ∇L(w) bằng phép nhân ma trận X_bar^T (a - y) / N."""
        a = sigmoid(X_bar @ w)
        grad = (X_bar.T @ (a - y)) / len(y)
        reg_grad = np.zeros_like(w)
        reg_grad[1:] = (self.reg_lambda / len(y)) * w[1:]
        return grad + reg_grad

    def fit(self, X, y):
        """Huấn luyện trọng số w bằng Batch Gradient Descent."""
        X_bar = self._augment(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float)
        self.w = np.zeros(X_bar.shape[1], dtype=float)
        self.loss_history = [self.compute_loss(self.w, X_bar, y_arr)]
        for _ in range(self.n_iters):
            grad = self.compute_gradient(self.w, X_bar, y_arr)
            self.w = self.w - self.eta * grad
            self.loss_history.append(self.compute_loss(self.w, X_bar, y_arr))
        return self

    def predict_proba(self, X):
        """Dự đoán xác suất P(y=1 | x) = σ(x_bar^T w)."""
        X_bar = self._augment(np.asarray(X, dtype=float))
        p1 = sigmoid(X_bar @ self.w)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        """Dự đoán nhãn nhị phân theo ngưỡng cắt τ."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def check_gradient(self, X, y, eps=1e-6):
        """Kiểm tra gradient giải tích so với xấp xỉ sai phân trung tâm (Bài 5, mục 5.1.2 d)."""
        X_bar = self._augment(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float)
        rng = np.random.default_rng(SEED)
        w_probe = rng.normal(0.0, 0.1, size=X_bar.shape[1])
        analytic = self.compute_gradient(w_probe, X_bar, y_arr)
        numeric = np.zeros_like(w_probe)
        for j in range(len(w_probe)):
            step = np.zeros_like(w_probe)
            step[j] = eps
            numeric[j] = (
                self.compute_loss(w_probe + step, X_bar, y_arr)
                - self.compute_loss(w_probe - step, X_bar, y_arr)
            ) / (2.0 * eps)
        return float(np.max(np.abs(analytic - numeric)))


def verify_mlp_matrix_backprop(X_batch, y_batch, hidden=16, eta=0.1, seed=SEED):
    """Kiểm chứng một bước lan truyền xuôi/ngược bằng phép toán ma trận NumPy (Bài 9.1.3)."""
    X_arr = np.asarray(X_batch, dtype=float)
    Y_arr = np.asarray(y_batch, dtype=float).reshape(-1, 1)
    n_samples, n_features = X_arr.shape
    rng = np.random.default_rng(seed)

    # Khởi tạo He cho lớp ẩn ReLU và Xavier cho lớp ra Sigmoid
    W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(hidden, n_features))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(1, hidden))
    b2 = np.zeros(1)

    def forward_loss(w1, bb1, w2, bb2):
        z1 = X_arr @ w1.T + bb1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ w2.T + bb2
        a2 = np.clip(sigmoid(z2), 1e-15, 1.0 - 1e-15)
        loss_val = -np.mean(Y_arr * np.log(a2) + (1.0 - Y_arr) * np.log(1.0 - a2))
        return float(loss_val), z1, a1, a2

    loss_before, Z1, A1, A2 = forward_loss(W1, b1, W2, b2)

    # Lan truyền ngược bằng nhân ma trận (Bài 9.1.3 c & e)
    delta2 = (A2 - Y_arr) / n_samples
    dW2 = delta2.T @ A1
    db2 = delta2.sum(axis=0)
    delta1 = (delta2 @ W2) * (Z1 > 0)
    dW1 = delta1.T @ X_arr
    db1 = delta1.sum(axis=0)

    # Kiểm tra gradient số theo một vài phần tử của W2 và W1
    eps = 1e-6
    diffs = []
    for j in range(min(5, hidden)):
        W2_plus, W2_minus = W2.copy(), W2.copy()
        W2_plus[0, j] += eps
        W2_minus[0, j] -= eps
        num_g = (forward_loss(W1, b1, W2_plus, b2)[0] - forward_loss(W1, b1, W2_minus, b2)[0]) / (2 * eps)
        diffs.append(abs(dW2[0, j] - num_g))

    # Cập nhật trọng số 1 bước Gradient Descent
    W1_new, b1_new = W1 - eta * dW1, b1 - eta * db1
    W2_new, b2_new = W2 - eta * dW2, b2 - eta * db2
    loss_after, _, _, _ = forward_loss(W1_new, b1_new, W2_new, b2_new)

    return {
        "batch_shape": [int(n_samples), int(n_features)],
        "hidden_units": int(hidden),
        "n_params": int(W1.size + b1.size + W2.size + b2.size),
        "loss_before": float(loss_before),
        "loss_after": float(loss_after),
        "max_grad_diff_W2": float(max(diffs)),
    }
