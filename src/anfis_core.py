import copy
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class Gaussian:
    """Função de pertinência gaussiana usada na fuzzificação."""

    def generate(self, number_variables, universe_range):
        gaussians = []
        for n_mf, universe in zip(number_variables, universe_range):
            span = universe[1] - universe[0]
            half_step = span / (2 * n_mf)
            center = universe[0] + half_step
            mfs = []
            for _ in range(n_mf):
                mfs.append([center, half_step])
                center += 2 * half_step
            gaussians.append(mfs)
        return gaussians

    def eval(self, params, x):
        a, b = params[0], params[1]
        return np.exp(-((x - a) / (b + 1e-10)) ** 2)


class Fuzzification:
    """Camada 1 — Fuzzificação."""

    def __init__(self, number_variables, universe_range):
        self.gaussian = Gaussian()
        self.max_grad = 5.0
        self.variables = self.gaussian.generate(number_variables, universe_range)

    def forward(self, X, inputs):
        result = [
            [self.gaussian.eval(mf, x) for mf in mfs]
            for x, mfs in zip(X, self.variables)
        ]
        self._cache_output = result
        self._cache_input = X
        return result, inputs

    def backward(self, grad, lr):
        for i, (mfs, grads_i, x) in enumerate(zip(self.variables, grad, self._cache_input)):
            for j, (params, g_ij) in enumerate(zip(mfs, grads_i)):
                a, b = params[0], params[1]
                mu = self._cache_output[i][j]
                da = g_ij * mu * (2 * (x - a) / (b ** 2 + 1e-10))
                db = g_ij * mu * (2 * (x - a) ** 2 / (b ** 3 + 1e-10))

                da = float(np.clip(da, -self.max_grad, self.max_grad))
                db = float(np.clip(db, -self.max_grad, self.max_grad))

                self.variables[i][j][0] -= lr * da
                self.variables[i][j][1] -= lr * db
                self.variables[i][j][1] = max(self.variables[i][j][1], 1e-4)
        return self.variables, lr

    def get_gaussians(self):
        return self.variables


class Weight:
    """Camada 2 — Produto das funções de pertinência."""

    def __init__(self, number_variables):
        self.number_variables = number_variables
        self.number_weights = int(np.prod(number_variables))

    def forward(self, X, inputs):
        result = self._combine(self.number_variables, self.number_weights, X)
        self._cache_output = np.array(result).reshape(self.number_variables, order="F")
        self._cache_input = X
        return self._cache_output, inputs

    def backward(self, grad, lr):
        result = []
        for i, mfs_i in enumerate(self._cache_input):
            row = []
            for j in range(len(mfs_i)):
                slc = self._create_slice(self.number_variables, i, j)
                dE = grad[slc].reshape(1, -1)
                other_vars = self.number_variables[:i] + self.number_variables[i + 1 :]
                other_mfs = self._cache_input[:i] + self._cache_input[i + 1 :]
                dx = self._combine(
                    other_vars,
                    int(np.prod(other_vars)) if other_vars else 1,
                    other_mfs,
                )
                dx = np.array(dx).reshape(-1, 1)
                row.append(np.dot(dE, dx).item())
            result.append(row)
        return result, lr

    def _combine(self, number_variables, number_weights, X):
        result = np.ones(int(number_weights))
        repeat = 1
        for idx, x in enumerate(X):
            n = len(x)
            t = r = 0
            for k in range(len(result)):
                result[k] *= x[r % n]
                t += 1
                if t == repeat:
                    t, r = 0, r + 1
            repeat = int(np.prod(number_variables[: idx + 1]))
        return result

    def _create_slice(self, number_variables, var_idx, mf_idx):
        return tuple(
            slice(mf_idx, mf_idx + 1) if i == var_idx else slice(0, number_variables[i])
            for i in range(len(number_variables))
        )


class Normalization:
    """Camada 3 — Normalização dos pesos das regras."""

    def __init__(self, number_variables):
        self.number_variables = number_variables

    def forward(self, X, inputs):
        self._cache_w = np.array(X, dtype=float)
        self._cache_sum = self._cache_w.sum() + 1e-12
        normalized = self._cache_w / self._cache_sum
        return normalized, inputs

    def backward(self, grad, lr):
        g = np.array(grad, dtype=float)
        S = self._cache_sum
        dot_gw = np.sum(g * self._cache_w)
        grad_w = (g * S - dot_gw) / (S ** 2)
        return grad_w, lr


class Rule:
    """Camada 4 — Consequentes lineares (Takagi-Sugeno)."""

    def __init__(self, number_variables, rng=None):
        self.number_variables = number_variables
        self.rng = np.random.default_rng() if rng is None else rng
        n_rules = int(np.prod(number_variables))
        n_inputs = len(number_variables)
        self.rules = [self.rng.uniform(-0.1, 0.1, size=n_inputs + 1) for _ in range(n_rules)]

    def forward(self, X, inputs):
        inp = np.array(inputs).reshape(1, -1)
        f = np.array(
            [np.dot(inp, r[:-1].reshape(-1, 1)).item() + r[-1] for r in self.rules]
        ).reshape(self.number_variables, order="F")

        result = np.multiply(X, f)
        self._cache_f = f
        self._cache_w = X
        self._cache_inputs = inputs
        return result, inputs

    def backward(self, grad, lr, update_params=True):
        grad_flat = grad.reshape(-1, order="F")
        w_flat = self._cache_w.reshape(-1, order="F")
        inp = np.array(self._cache_inputs)

        if update_params:
            for k, (g_k, w_k) in enumerate(zip(grad_flat, w_flat)):
                dp = g_k * w_k * np.append(inp, 1.0)
                self.rules[k] -= lr * dp

        return np.multiply(grad, self._cache_f), lr

    def lstsq_update(self, W_batch, inputs_batch, Y_batch, ridge=1e-6):
        n_samples, n_rules = W_batch.shape
        n_inputs = inputs_batch.shape[1]
        n_params = n_rules * (n_inputs + 1)

        Z = np.zeros((n_samples, n_params))
        for s in range(n_samples):
            xi = np.append(inputs_batch[s], 1.0)
            for k in range(n_rules):
                Z[s, k * (n_inputs + 1) : (k + 1) * (n_inputs + 1)] = W_batch[s, k] * xi

        A = Z.T @ Z + ridge * np.eye(n_params)
        b = Z.T @ Y_batch
        try:
            theta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

        for k in range(n_rules):
            self.rules[k] = theta[k * (n_inputs + 1) : (k + 1) * (n_inputs + 1)]

    def get_rules(self):
        return self.rules


class Defuzzification:
    """Camada 5 — Soma ponderada (defuzzificação)."""

    def __init__(self, number_variables):
        self.number_variables = number_variables

    def forward(self, X, inputs):
        return X.sum(), inputs

    def backward(self, grad, lr):
        return grad * np.ones(self.number_variables), lr


class ANFIS:
    """Adaptive Neuro-Fuzzy Inference System."""

    def __init__(self, number_variables, universe_range, random_state=None, eps=1e-12):
        self.number_variables = list(number_variables)
        self.universe_range = [list(r) for r in universe_range]
        self.random_state = random_state
        self.eps = eps
        self._validate_init()
        self._build()

    def _validate_init(self):
        if len(self.number_variables) == 0:
            raise ValueError("number_variables nao pode ser vazio.")
        if len(self.number_variables) != len(self.universe_range):
            raise ValueError("number_variables e universe_range devem ter o mesmo tamanho.")
        if any(int(n) <= 0 for n in self.number_variables):
            raise ValueError("Cada numero de MFs deve ser > 0.")
        for r in self.universe_range:
            if len(r) != 2 or r[1] <= r[0]:
                raise ValueError("Cada intervalo em universe_range deve ser [min, max] com max > min.")

    def _build(self):
        nv = self.number_variables
        self.rng = np.random.default_rng(self.random_state)
        self.network = [
            Fuzzification(nv, self.universe_range),
            Weight(nv),
            Normalization(nv),
            Rule(nv, rng=self.rng),
            Defuzzification(nv),
        ]

    def _forward_one(self, x):
        out, inp = x, x
        for layer in self.network:
            out, inp = layer.forward(out, inp)
        return out

    def train(
        self,
        X,
        Y,
        epochs=100,
        lr=0.1,
        decay=1.0,
        use_lstsq=True,
        verbose=True,
        val_data=None,
        early_stopping=False,
        patience=20,
        min_delta=1e-5,
        ridge=1e-6,
        train_antecedents=True,
    ):
        X = np.array(X, dtype=float)
        Y = np.array(Y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X deve ter shape (n_samples, n_inputs).")
        if Y.ndim != 1 or len(Y) != len(X):
            raise ValueError("Y deve ser vetor 1D com mesmo n_samples de X.")

        n_samples = len(X)
        n_rules = int(np.prod(self.number_variables))
        n_inputs = X.shape[1]

        best_network = copy.deepcopy(self.network)
        best_metric = float("inf")
        wait = 0

        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "lr": [],
        }
        current_lr = lr

        for epoch in range(epochs):
            W_batch = np.zeros((n_samples, n_rules))
            inputs_batch = np.zeros((n_samples, n_inputs))

            for s, x in enumerate(X):
                out, inp = x, x
                for i, layer in enumerate(self.network):
                    out, inp = layer.forward(out, inp)
                    if i == 2:
                        W_batch[s] = out.reshape(-1, order="F")
                        inputs_batch[s] = inp

            if use_lstsq:
                self.network[3].lstsq_update(W_batch, inputs_batch, Y, ridge=ridge)

            train_loss = 0.0
            for x, y in zip(X, Y):
                y_pred = self._forward_one(x)
                err = y - y_pred
                train_loss += err ** 2
                dE = -2.0 * err

                if train_antecedents:
                    if use_lstsq:
                        dE, _ = self.network[4].backward(dE, current_lr)
                        dE, _ = self.network[3].backward(dE, current_lr, update_params=False)
                        dE, _ = self.network[2].backward(dE, current_lr)
                        dE, _ = self.network[1].backward(dE, current_lr)
                        self.network[0].backward(dE, current_lr)
                    else:
                        for layer in reversed(self.network):
                            dE, current_lr = layer.backward(dE, current_lr)

            train_loss = float(train_loss / max(n_samples, 1))
            if not np.isfinite(train_loss):
                self.network = copy.deepcopy(best_network)
                current_lr *= 0.5
                continue

            if val_data is not None:
                X_val, Y_val = val_data
                val_loss = self.compare(X_val, Y_val)
                metric = val_loss
            else:
                val_loss = np.nan
                metric = train_loss

            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(float(val_loss) if not np.isnan(val_loss) else np.nan)
            history["lr"].append(float(current_lr))

            if metric + min_delta < best_metric:
                best_metric = metric
                best_network = copy.deepcopy(self.network)
                wait = 0
            else:
                wait += 1

            if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1):
                if val_data is not None:
                    print(
                        f"[{epoch+1:4d}/{epochs}] train={train_loss:.6f} | val={val_loss:.6f} | lr={current_lr:.6f}"
                    )
                else:
                    print(f"[{epoch+1:4d}/{epochs}] train={train_loss:.6f} | lr={current_lr:.6f}")

            if early_stopping and wait >= patience:
                if verbose:
                    print(f"Early stopping na epoca {epoch+1}.")
                break

            current_lr *= decay

        self.network = best_network
        if verbose:
            print(f"\nMelhor metrica: {best_metric:.6f}")
        return history

    def fit(self, X, Y, **kwargs):
        return self.train(X, Y, **kwargs)

    def predict(self, X):
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.array([self._forward_one(x) for x in X])

    def compare(self, X, Y):
        X, Y = np.array(X, dtype=float), np.array(Y, dtype=float)
        preds = self.predict(X)
        return float(((Y - preds) ** 2).mean())

    def evaluate(self, X, Y):
        Y = np.array(Y, dtype=float)
        pred = self.predict(X)
        mse = float(np.mean((Y - pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(Y - pred)))
        return {"mse": mse, "rmse": rmse, "mae": mae}

    def get_state(self):
        return {
            "number_variables": list(self.number_variables),
            "universe_range": [list(r) for r in self.universe_range],
            "random_state": self.random_state,
            "eps": self.eps,
            "gaussians": copy.deepcopy(self.network[0].get_gaussians()),
            "rules": [r.tolist() if hasattr(r, "tolist") else list(r) for r in self.network[3].get_rules()],
        }

    def set_state(self, state):
        self.number_variables = list(state["number_variables"])
        self.universe_range = [list(r) for r in state["universe_range"]]
        self.random_state = state.get("random_state")
        self.eps = float(state.get("eps", 1e-12))
        self._validate_init()
        self._build()

        gaussians = copy.deepcopy(state["gaussians"])
        rules = [np.array(r, dtype=float) for r in state["rules"]]

        self.network[0].variables = gaussians
        self.network[3].rules = rules

    def export_model(self, file_path):
        file_path = Path(file_path)
        state = self.get_state()

        if file_path.suffix.lower() in {".json"}:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
        else:
            with open(file_path, "wb") as f:
                pickle.dump(state, f)

    @classmethod
    def import_model(cls, file_path):
        file_path = Path(file_path)
        if file_path.suffix.lower() in {".json"}:
            with open(file_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        else:
            with open(file_path, "rb") as f:
                state = pickle.load(f)

        model = cls(
            number_variables=state["number_variables"],
            universe_range=state["universe_range"],
            random_state=state.get("random_state"),
            eps=state.get("eps", 1e-12),
        )
        model.set_state(state)
        return model

    def save(self, file_path):
        self.export_model(file_path)

    @staticmethod
    def load(file_path):
        return ANFIS.import_model(file_path)

    def plot_history(self, history):
        plt.figure(figsize=(8, 4))
        plt.plot(history["epoch"], history["train_loss"], label="Train")
        if len(history.get("val_loss", [])) > 0 and not np.isnan(history["val_loss"]).all():
            plt.plot(history["epoch"], history["val_loss"], label="Val")
            plt.legend()
        plt.xlabel("Epoca")
        plt.ylabel("Loss (MSE)")
        plt.title("Curva de Treinamento")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_variables(self):
        G = Gaussian()
        variables = self.network[0].get_gaussians()
        n = len(variables)
        fig, axes = plt.subplots(n, 1, figsize=(8, 2.5 * n))
        if n == 1:
            axes = [axes]
        for var_mfs, ax, universe in zip(variables, axes, self.universe_range):
            x_range = np.linspace(universe[0], universe[1], 400)
            for mf in var_mfs:
                ax.plot(x_range, [G.eval(mf, xi) for xi in x_range])
            ax.set_xlim(universe)
            ax.set_ylim(0, 1)
            ax.grid(True)
        fig.tight_layout()
        plt.show()

    def show_rules(self):
        print("Parametros consequentes (p1, p2, ..., pn, bias):")
        for k, r in enumerate(self.network[3].get_rules()):
            print(f"  Regra {k+1}: {np.round(r, 4)}")
