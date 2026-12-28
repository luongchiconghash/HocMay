import numpy as np
SEED=42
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

    # Kiểm tra gradient số theo một vài phần tử của W2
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

