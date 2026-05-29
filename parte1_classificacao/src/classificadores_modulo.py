"""
Módulo auxiliar: 6 classificadores (MQO + 5 gaussianos bayesianos).

Existe porque arquivos Python não podem ser importados quando começam com dígito.
Todos os classificadores estão definidos aqui; 03_classificadores.py importa daqui.
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as nla
import scipy.linalg as la

EPSILON = 1e-6


class ClassificadorMQO:
    """
    MQO (Mínimos Quadrados Ordinários) para classificação.

    Treino: W = pinv(X) @ Y_onehot  →  W ∈ R^(p × C)
    Predição: argmax(X @ W) ao longo das colunas (classes).
    """

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        C = len(self.classes_)
        N = len(y)
        Y = np.zeros((N, C))
        for i, k in enumerate(self.classes_):
            Y[y == k, i] = 1.0
        self.W_ = nla.pinv(X) @ Y  # (p, C)
        return self

    def predict(self, X):
        idx = np.argmax(X @ self.W_, axis=1)
        return self.classes_[idx]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


class ClassificadorGaussianoBase:
    def _calcular_log_posterior(self, x, mu, sigma, log_prior):
        diff = x - mu
        sign, logdet = nla.slogdet(sigma)
        if sign <= 0:
            return -np.inf
        sol = la.solve(sigma, diff, assume_a='pos')
        return log_prior - 0.5 * logdet - 0.5 * (diff @ sol)

    def _adicionar_epsilon(self, sigma):
        return sigma + EPSILON * np.eye(sigma.shape[0])

    def predict(self, X):
        return np.array([self._classificar_uma(x) for x in X])

    def _classificar_uma(self, x):
        raise NotImplementedError

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


class ClassificadorGaussianoTradicional(ClassificadorGaussianoBase):
    """QDA: Σ_k individual por classe."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N = len(y)
        self.mu_, self.sigma_, self.log_prior_ = {}, {}, {}
        for k in self.classes_:
            Xk = X[y == k]
            Nk = len(Xk)
            self.mu_[k] = Xk.mean(0)
            diff = Xk - self.mu_[k]
            sk = (diff.T @ diff) / max(Nk - 1, 1)
            self.sigma_[k] = self._adicionar_epsilon(sk)
            self.log_prior_[k] = np.log(Nk / N)
        return self

    def _classificar_uma(self, x):
        s = {k: self._calcular_log_posterior(x, self.mu_[k], self.sigma_[k],
                                              self.log_prior_[k])
             for k in self.classes_}
        return max(s, key=s.get)


class ClassificadorGaussianoCovIguais(ClassificadorGaussianoBase):
    """LDA: Σ_pool compartilhado."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N, p = X.shape
        self.mu_, self.log_prior_ = {}, {}
        sigma_pool = np.zeros((p, p))
        for k in self.classes_:
            Xk = X[y == k]
            Nk = len(Xk)
            self.mu_[k] = Xk.mean(0)
            self.log_prior_[k] = np.log(Nk / N)
            diff = Xk - self.mu_[k]
            sigma_pool += diff.T @ diff
        sigma_pool /= (N - len(self.classes_))
        self.sigma_pool_ = self._adicionar_epsilon(sigma_pool)
        return self

    def _classificar_uma(self, x):
        s = {k: self._calcular_log_posterior(x, self.mu_[k], self.sigma_pool_,
                                              self.log_prior_[k])
             for k in self.classes_}
        return max(s, key=s.get)


class ClassificadorGaussianoMatrizAgregada(ClassificadorGaussianoBase):
    """Σ_agr = (1/N) Σ_i (xi − μ_{yi})(xi − μ_{yi})ᵀ  (divide por N, não N−C)."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N, p = X.shape
        self.mu_, self.log_prior_ = {}, {}
        for k in self.classes_:
            Xk = X[y == k]
            self.mu_[k] = Xk.mean(0)
            self.log_prior_[k] = np.log(len(Xk) / N)
        sigma_agr = np.zeros((p, p))
        for xi, yi in zip(X, y):
            d = xi - self.mu_[yi]
            sigma_agr += np.outer(d, d)
        sigma_agr /= N
        self.sigma_agregada_ = self._adicionar_epsilon(sigma_agr)
        return self

    def _classificar_uma(self, x):
        s = {k: self._calcular_log_posterior(x, self.mu_[k], self.sigma_agregada_,
                                              self.log_prior_[k])
             for k in self.classes_}
        return max(s, key=s.get)


class ClassificadorGaussianoFriedman(ClassificadorGaussianoBase):
    """Σ_k(λ) = (1−λ)·Σ_k + λ·Σ_pool."""

    def __init__(self, lam: float = 0.5):
        self.lam = lam

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N, p = X.shape
        self.mu_, self.log_prior_ = {}, {}
        sk_dict = {}
        sigma_pool = np.zeros((p, p))
        for k in self.classes_:
            Xk = X[y == k]
            Nk = len(Xk)
            self.mu_[k] = Xk.mean(0)
            self.log_prior_[k] = np.log(Nk / N)
            diff = Xk - self.mu_[k]
            sk = (diff.T @ diff) / max(Nk - 1, 1)
            sk_dict[k] = sk
            sigma_pool += diff.T @ diff
        sigma_pool /= (N - len(self.classes_))
        self.sigma_reg_ = {}
        for k in self.classes_:
            sr = (1 - self.lam) * sk_dict[k] + self.lam * sigma_pool
            self.sigma_reg_[k] = self._adicionar_epsilon(sr)
        return self

    def _classificar_uma(self, x):
        s = {k: self._calcular_log_posterior(x, self.mu_[k], self.sigma_reg_[k],
                                              self.log_prior_[k])
             for k in self.classes_}
        return max(s, key=s.get)


class ClassificadorBayesIngenuo(ClassificadorGaussianoBase):
    """Naive Bayes: Σ_k = diag(variâncias por feature por classe)."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N = len(y)
        self.mu_, self.sigma_, self.log_prior_ = {}, {}, {}
        for k in self.classes_:
            Xk = X[y == k]
            Nk = len(Xk)
            self.mu_[k] = Xk.mean(0)
            self.log_prior_[k] = np.log(Nk / N)
            self.sigma_[k] = self._adicionar_epsilon(np.diag(Xk.var(0) + EPSILON))
        return self

    def _classificar_uma(self, x):
        s = {k: self._calcular_log_posterior(x, self.mu_[k], self.sigma_[k],
                                              self.log_prior_[k])
             for k in self.classes_}
        return max(s, key=s.get)
