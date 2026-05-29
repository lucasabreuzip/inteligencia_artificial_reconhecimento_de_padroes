"""
Parte 1 — Classificação: Redução de Dimensionalidade (PCA, ICA, Isomap, LLE).

Aplica 4 métodos reduzindo para 2D e salva scatters em figuras/.
Salva projeções em resultados/projecoes_2D.npz.

Execução: python src/02_reducao_dim.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import Isomap, LocallyLinearEmbedding
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

CLASSES = ['DH', 'SL', 'NO']
CORES = {'DH': '#e74c3c', 'SL': '#3498db', 'NO': '#2ecc71'}


def carregar_dados():
    """Carrega dados da etapa anterior ou roda 01_exploracao."""
    caminho_npz = os.path.join(DIR_RESULTADOS, 'dados_brutos.npz')
    if not os.path.exists(caminho_npz):
        print("Arquivo dados_brutos.npz não encontrado. Rodando 01_exploracao.py...")
        import subprocess, sys
        subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__), '01_exploracao.py')],
                       check=True)
    data = np.load(caminho_npz, allow_pickle=True)
    X = data['X']   # (6, N)
    y_int = data['y_int']
    return X.T, y_int  # retorna (N, 6) para sklearn


def plotar_scatter_2d(Z: np.ndarray, y_int: np.ndarray, titulo: str,
                      nome_arquivo: str) -> None:
    """Scatter 2D colorido por classe."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(CLASSES):
        mask = y_int == i
        ax.scatter(Z[mask, 0], Z[mask, 1], c=CORES[cls], label=cls,
                   alpha=0.7, s=30, edgecolors='none')
    ax.set_xlabel('Componente 1')
    ax.set_ylabel('Componente 2')
    ax.set_title(titulo)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, nome_arquivo), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  {nome_arquivo} salvo")


if __name__ == "__main__":
    print("=" * 55)
    print("PARTE 1 — REDUÇÃO DE DIMENSIONALIDADE")
    print("=" * 55)

    X, y_int = carregar_dados()
    print(f"Dados carregados: X={X.shape}, classes={np.unique(y_int)}")

    projecoes = {}

    # ---- PCA ----
    print("\n[PCA]")
    pca = PCA(n_components=2, random_state=42)
    Z_pca = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_
    var_acum = np.cumsum(var_exp)
    print(f"  Variância explicada: {var_exp[0]:.3f}, {var_exp[1]:.3f}")
    print(f"  Variância acumulada (2 comp.): {var_acum[-1]:.3f}")

    # Variância explicada completa
    pca_full = PCA(random_state=42)
    pca_full.fit(X)
    print("  Variância explicada por componente (todas):")
    for i, v in enumerate(np.cumsum(pca_full.explained_variance_ratio_)):
        print(f"    PC{i+1}: {v:.4f} acumulado")

    plotar_scatter_2d(Z_pca, y_int,
                      f'PCA — 2D (var. explic. acum. = {var_acum[-1]:.2%})',
                      'reducao_pca.png')
    projecoes['pca'] = Z_pca

    # ---- ICA ----
    print("\n[ICA]")
    ica = FastICA(n_components=2, random_state=42, max_iter=1000)
    Z_ica = ica.fit_transform(X)
    plotar_scatter_2d(Z_ica, y_int, 'ICA — 2D (Componentes Independentes)',
                      'reducao_ica.png')
    projecoes['ica'] = Z_ica

    # ---- Isomap ----
    print("\n[Isomap]")
    isomap = Isomap(n_components=2, n_neighbors=10)
    Z_isomap = isomap.fit_transform(X)
    plotar_scatter_2d(Z_isomap, y_int, 'Isomap — 2D (Manifold Geodésico)',
                      'reducao_isomap.png')
    projecoes['isomap'] = Z_isomap

    # ---- LLE ----
    print("\n[LLE]")
    lle = LocallyLinearEmbedding(n_components=2, n_neighbors=10, random_state=42)
    Z_lle = lle.fit_transform(X)
    plotar_scatter_2d(Z_lle, y_int, 'LLE — 2D (Locally Linear Embedding)',
                      'reducao_lle.png')
    projecoes['lle'] = Z_lle

    # Salvar projeções
    np.savez(os.path.join(DIR_RESULTADOS, 'projecoes_2D.npz'),
             **projecoes, y_int=y_int)
    print("\nProjeções salvas em resultados/projecoes_2D.npz")

    # Copiar figuras para relatório
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    for arq in os.listdir(DIR_FIGURAS):
        if arq.endswith('.png'):
            shutil.copy2(os.path.join(DIR_FIGURAS, arq),
                         os.path.join(dir_rel, arq))

    print("\n=== RESUMO ===")
    print(f"  PCA: variância explicada 2D = {var_acum[-1]:.2%}")
    print("  ICA, Isomap, LLE: projeções não-lineares salvas.")
    print("  Figuras em figuras/reducao_*.png")
