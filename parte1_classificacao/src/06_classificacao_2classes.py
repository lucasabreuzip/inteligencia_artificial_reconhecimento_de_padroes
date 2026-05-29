"""
Parte 1 — Classificação Binária: Normal vs Anormal (DH + SL).

Segunda tarefa do PDF: DH (60) e SL (150) agrupados como "Anormal" (210),
versus Normal (100). Total = 310.

Aplica o mesmo pipeline: K-fold λ ideal + Monte Carlo R=500.
Gera tabela em resultados/tabela_montecarlo_2classes.csv.

Execução: python src/06_classificacao_2classes.py
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from classificadores_modulo import (
    ClassificadorMQO,
    ClassificadorGaussianoTradicional,
    ClassificadorGaussianoCovIguais,
    ClassificadorGaussianoMatrizAgregada,
    ClassificadorGaussianoFriedman,
    ClassificadorBayesIngenuo,
)

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

LAMBDAS = [0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
K_FOLD = 10
R = 500


def carregar_dados():
    """Carrega dados binários (Normal=0, Anormal=1)."""
    caminho_npz = os.path.join(DIR_RESULTADOS, 'dados_brutos.npz')
    if not os.path.exists(caminho_npz):
        subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__), '01_exploracao.py')],
                       check=True)
    data = np.load(caminho_npz, allow_pickle=True)
    X = data['X'].T  # (N, p)
    y = data['y_bin']
    print(f"Classes: Normal={int((y==0).sum())}, Anormal={int((y==1).sum())}")
    return X, y


def buscar_lambda_ideal(X, y):
    """K-fold para λ ideal no problema binário."""
    kf = KFold(n_splits=K_FOLD, shuffle=True, random_state=42)
    medias, desvios = [], []

    print(f"\n[K-fold {K_FOLD} — tarefa 2 classes]")
    print(f"{'lambda':>8} {'Média':>10} {'Std':>8}")
    print("-" * 30)

    for lam in LAMBDAS:
        accs = []
        for train_idx, test_idx in kf.split(X):
            clf = ClassificadorGaussianoFriedman(lam=lam)
            clf.fit(X[train_idx], y[train_idx])
            accs.append(clf.score(X[test_idx], y[test_idx]))
        media = np.mean(accs)
        std = np.std(accs)
        medias.append(media)
        desvios.append(std)
        print(f"{lam:>8.3f} {media:>10.4f} {std:>8.4f}")

    idx_best = np.argmax(medias)
    lam_ideal = LAMBDAS[idx_best]
    print(f"\n  >>> lambda ideal (2 classes) = {lam_ideal}  "
          f"(acc={medias[idx_best]:.4f})")

    # Gráfico
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(LAMBDAS, medias, yerr=desvios, fmt='o-', color='darkorange',
                capsize=5, label='Média ± Desvio Padrão')
    ax.axvline(lam_ideal, color='red', linestyle='--', alpha=0.7,
               label=f'lambda ideal = {lam_ideal}')
    ax.scatter([lam_ideal], [medias[idx_best]], color='red', s=100, zorder=5)
    ax.set_xlabel('lambda')
    ax.set_ylabel('Acurácia Média (10-fold)')
    ax.set_title('Seleção do lambda — Friedman (2 classes: Normal vs Anormal)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'kfold_lambda_2classes.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  kfold_lambda_2classes.png salvo")

    return lam_ideal


def monte_carlo(X, y, lam_ideal):
    """Monte Carlo R=500 rodadas para tarefa 2 classes."""
    nomes = [
        'MQO Tradicional',
        'Gaussiano Tradicional',
        'Gaussiano Cov. Iguais',
        'Gaussiano Mat. Agregada',
        f'Friedman (lam={lam_ideal})',
        'Bayes Ingenuo',
    ]

    def criar(lam):
        return [
            ClassificadorMQO(),
            ClassificadorGaussianoTradicional(),
            ClassificadorGaussianoCovIguais(),
            ClassificadorGaussianoMatrizAgregada(),
            ClassificadorGaussianoFriedman(lam=lam),
            ClassificadorBayesIngenuo(),
        ]

    accs_dict = {n: [] for n in nomes}

    print(f"\n[Monte Carlo R={R} — 2 classes]")
    for r in range(R):
        if (r + 1) % 100 == 0:
            print(f"  Rodada {r+1}/{R}...")
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=r, stratify=y)
        for nome, clf in zip(nomes, criar(lam_ideal)):
            clf.fit(X_tr, y_tr)
            accs_dict[nome].append(clf.score(X_te, y_te))

    # Tabela
    linhas = []
    for nome in nomes:
        arr = np.array(accs_dict[nome])
        linhas.append({'Modelo': nome,
                       'Media': round(arr.mean(), 4),
                       'DesvioPadrao': round(arr.std(), 4),
                       'MaiorValor': round(arr.max(), 4),
                       'MenorValor': round(arr.min(), 4)})
    df = pd.DataFrame(linhas)

    # Boxplot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot([accs_dict[n] for n in nomes],
               labels=[n.replace(' ', '\n') for n in nomes],
               patch_artist=True,
               medianprops=dict(color='red', linewidth=2))
    ax.set_ylabel('Acurácia')
    ax.set_title(f'Monte Carlo {R} rodadas — 2 Classes (Normal vs Anormal)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'boxplot_modelos_2classes.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  boxplot_modelos_2classes.png salvo")

    return df


if __name__ == "__main__":
    print("=" * 60)
    print("PARTE 1 — TAREFA 2: CLASSIFICACAO BINARIA (Normal vs Anormal)")
    print("=" * 60)
    print("DH (60) + SL (150) = Anormal (210) | Normal = NO (100)")

    X, y = carregar_dados()

    # Sanity check in-sample
    print("\n[Sanity check in-sample]")
    for nome, clf in [
        ('MQO Tradicional',       ClassificadorMQO()),
        ('Gaussiano Tradicional', ClassificadorGaussianoTradicional()),
        ('Gaussiano Cov. Iguais', ClassificadorGaussianoCovIguais()),
        ('Bayes Ingenuo',         ClassificadorBayesIngenuo()),
    ]:
        clf.fit(X, y)
        print(f"  {nome}: {clf.score(X, y):.4f}")

    lam_ideal = buscar_lambda_ideal(X, y)

    df_resultado = monte_carlo(X, y, lam_ideal)

    # Salvar CSV
    caminho_csv = os.path.join(DIR_RESULTADOS, 'tabela_montecarlo_2classes.csv')
    df_resultado.to_csv(caminho_csv, index=False, encoding='utf-8-sig')

    print("\n=== TABELA — 2 CLASSES ===\n")
    try:
        print(df_resultado.to_markdown(index=False))
    except Exception:
        print(df_resultado.to_string(index=False))

    print(f"\nTabela salva em: {caminho_csv}")

    # Copiar figuras para relatorio
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    for arq in ['kfold_lambda_2classes.png', 'boxplot_modelos_2classes.png']:
        src = os.path.join(DIR_FIGURAS, arq)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dir_rel, arq))

    melhor = df_resultado.loc[df_resultado['Media'].idxmax()]
    print(f"\n=== RESUMO — TAREFA 2 CLASSES ===")
    print(f"  Melhor: {melhor['Modelo']} — {melhor['Media']:.4f} +/- {melhor['DesvioPadrao']:.4f}")
    print(f"  lambda ideal: {lam_ideal}")
