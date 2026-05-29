"""
Parte 1 — Classificação: 5 Classificadores Gaussianos (sanity check in-sample).

Os classificadores estão definidos em classificadores_modulo.py (arquivo importável).
Este script executa um sanity check com acurácia in-sample em todo o dataset.

Classes implementadas do zero (sem sklearn para os modelos):
  1. ClassificadorGaussianoTradicional  (QDA)
  2. ClassificadorGaussianoCovIguais   (LDA)
  3. ClassificadorGaussianoMatrizAgregada
  4. ClassificadorGaussianoFriedman    (λ=0.5 padrão)
  5. ClassificadorBayesIngenuo         (Naive Bayes Gaussiano)

Execução: python src/03_classificadores.py
"""

import os
import sys
import numpy as np
import subprocess

sys.path.insert(0, os.path.dirname(__file__))

from classificadores_modulo import (
    ClassificadorGaussianoTradicional,
    ClassificadorGaussianoCovIguais,
    ClassificadorGaussianoMatrizAgregada,
    ClassificadorGaussianoFriedman,
    ClassificadorBayesIngenuo,
)

DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')


def carregar_dados():
    caminho_npz = os.path.join(DIR_RESULTADOS, 'dados_brutos.npz')
    if not os.path.exists(caminho_npz):
        subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__), '01_exploracao.py')],
                       check=True)
    data = np.load(caminho_npz, allow_pickle=True)
    return data['X'].T, data['y_int']  # (N, p), (N,)


if __name__ == "__main__":
    print("=" * 60)
    print("PARTE 1 — SANITY CHECK: CLASSIFICADORES IN-SAMPLE")
    print("=" * 60)
    print("\nTodos os classificadores implementados do zero com log-verossimilhança.")
    print("(sem sklearn.naive_bayes, sklearn.discriminant_analysis, sklearn.mixture)\n")

    X, y = carregar_dados()
    N, p = X.shape
    print(f"Dataset: {N} amostras, {p} features, {len(np.unique(y))} classes\n")

    classificadores = [
        ('Gaussiano Tradicional (QDA)', ClassificadorGaussianoTradicional()),
        ('Gaussiano Cov. Iguais (LDA)', ClassificadorGaussianoCovIguais()),
        ('Gaussiano Matriz Agregada',   ClassificadorGaussianoMatrizAgregada()),
        ('Gaussiano Friedman (λ=0.5)',  ClassificadorGaussianoFriedman(lam=0.5)),
        ('Bayes Ingênuo',               ClassificadorBayesIngenuo()),
    ]

    print(f"{'Modelo':<35} {'Acurácia In-Sample':>20}")
    print("-" * 56)
    for nome, clf in classificadores:
        clf.fit(X, y)
        acc = clf.score(X, y)
        print(f"{nome:<35} {acc:>20.4f}")

    print("\n(Acurácia in-sample é um sanity check — valores altos são esperados.)")
    print("Use 05_montecarlo.py para avaliação out-of-sample robusta.")
