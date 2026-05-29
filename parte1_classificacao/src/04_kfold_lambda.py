"""
Parte 1 — Classificação: Busca do λ Ideal para o Classificador de Friedman.

K-fold (K=10) com shuffle=True, random_state=42.
Lista de lambdas testados: [0, 0.001, 0.01, 0.1, ..., 1.0].
Salva gráfico e resultado em resultados/lambda_ideal.txt.

Execução: python src/04_kfold_lambda.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from classificadores_modulo import ClassificadorGaussianoFriedman

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

LAMBDAS = [0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
K = 10


def carregar_dados():
    caminho_npz = os.path.join(DIR_RESULTADOS, 'dados_brutos.npz')
    if not os.path.exists(caminho_npz):
        import subprocess
        subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__), '01_exploracao.py')],
                       check=True)
    data = np.load(caminho_npz, allow_pickle=True)
    return data['X'].T, data['y_int']  # (N, p), (N,)


if __name__ == "__main__":
    print("=" * 55)
    print("PARTE 1 — K-FOLD: BUSCA DO λ IDEAL (FRIEDMAN)")
    print("=" * 55)

    X, y = carregar_dados()
    kf = KFold(n_splits=K, shuffle=True, random_state=42)

    medias = []
    desvios = []

    print(f"\n{'λ':>8} {'Média Acurácia':>15} {'Std':>10}")
    print("-" * 36)

    for lam in LAMBDAS:
        accs = []
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            clf = ClassificadorGaussianoFriedman(lam=lam)
            clf.fit(X_train, y_train)
            acc = clf.score(X_test, y_test)
            accs.append(acc)

        media = np.mean(accs)
        std = np.std(accs)
        medias.append(media)
        desvios.append(std)
        print(f"{lam:>8.3f} {media:>15.4f} {std:>10.4f}")

    # λ ideal
    idx_best = np.argmax(medias)
    lambda_ideal = LAMBDAS[idx_best]
    acc_ideal = medias[idx_best]

    print(f"\n>>> λ ideal = {lambda_ideal} (acurácia média = {acc_ideal:.4f})")

    # Salvar
    caminho_txt = os.path.join(DIR_RESULTADOS, 'lambda_ideal.txt')
    with open(caminho_txt, 'w') as f:
        f.write(f"{lambda_ideal}\n")
    print(f"λ ideal salvo em: {caminho_txt}")

    # Gráfico
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(LAMBDAS, medias, yerr=desvios, fmt='o-', color='blue',
                capsize=5, label='Média ± Desvio Padrão')
    ax.axvline(lambda_ideal, color='red', linestyle='--', alpha=0.7,
               label=f'λ ideal = {lambda_ideal}')
    ax.scatter([lambda_ideal], [acc_ideal], color='red', s=100, zorder=5)
    ax.set_xlabel('λ (parâmetro de regularização de Friedman)')
    ax.set_ylabel('Acurácia Média (10-fold CV)')
    ax.set_title('Seleção do λ Ideal — Classificador de Friedman')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'kfold_lambda.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("kfold_lambda.png salvo")

    # Copiar figuras para relatório
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    shutil.copy2(os.path.join(DIR_FIGURAS, 'kfold_lambda.png'),
                 os.path.join(dir_rel, 'kfold_lambda.png'))
