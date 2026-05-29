"""
Parte 1 — Classificação: Análise Exploratória do Dataset Coluna Vertebral.

Carrega column_3C.dat (ou gera placeholder), organiza X e Y (one-hot),
gera correlação, boxplots e pairplot, imprime resumo estatístico e hipóteses.

Execução: python src/01_exploracao.py
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_DATA, exist_ok=True)

NOMES_FEATURES = [
    'incidencia_pelvica',
    'tilt_pelvico',
    'lordose_lombar',
    'inclinacao_sacral',
    'raio_pelvico',
    'grau_espondilolistese',
]
CLASSES = ['DH', 'SL', 'NO']  # Hérnia de Disco, Espondilolistese, Normal


def gerar_placeholder() -> pd.DataFrame:
    """
    Gera dataset sintético com as mesmas proporções do original:
    DH=60, SL=150, NO=100 (total=310).
    Médias e desvios aproximados do dataset real UCI.
    """
    print("AVISO: Dataset placeholder -- substituir pelo column_3C.dat real antes da entrega")
    np.random.seed(42)

    # Parâmetros aproximados de cada classe (baseados em literatura)
    params = {
        'DH': {
            'n': 60,
            'means': [53.4, 18.5, 37.2, 34.9, 120.1, 11.4],
            'stds':  [10.3,  7.1, 10.5,  8.4,  13.2, 10.5],
        },
        'SL': {
            'n': 150,
            'means': [72.7, 16.1, 62.9, 56.6, 116.8, 53.6],
            'stds':  [12.1,  9.1, 17.0, 10.5,  12.9, 28.5],
        },
        'NO': {
            'n': 100,
            'means': [43.8,  9.7, 38.2, 34.1, 120.5,  1.8],
            'stds':  [ 8.4,  6.4,  8.7,  7.4,   9.5,  3.1],
        },
    }

    linhas = []
    for classe, p in params.items():
        dados = np.random.randn(p['n'], 6) * p['stds'] + p['means']
        df_c = pd.DataFrame(dados, columns=NOMES_FEATURES)
        df_c['classe'] = classe
        linhas.append(df_c)

    return pd.concat(linhas, ignore_index=True).sample(frac=1, random_state=42)


def carregar_dataset(caminho: str) -> pd.DataFrame:
    """Carrega column_3C.dat ou gera placeholder."""
    if os.path.exists(caminho):
        df = pd.read_csv(caminho, sep=r'\s+', header=None,
                         names=NOMES_FEATURES + ['classe'])
        print(f"Dataset carregado: {caminho} ({len(df)} amostras)")
    else:
        df = gerar_placeholder()
        # Salvar placeholder
        df.to_csv(caminho, sep=' ', index=False, header=False)
    return df


def organizar_matrizes(df: pd.DataFrame):
    """
    Retorna X ∈ R^(p×N) e Y ∈ R^(C×N) (one-hot, colunas = amostras).
    Também retorna y_labels (vetor de strings de classe) e y_int (inteiros).
    """
    mapa_classe = {'DH': 0, 'SL': 1, 'NO': 2}
    y_labels = df['classe'].values
    y_int = np.array([mapa_classe[c] for c in y_labels])

    X = df[NOMES_FEATURES].values.T  # shape (6, N)
    N = X.shape[1]
    C = len(CLASSES)
    Y = np.zeros((C, N))
    for i, c in enumerate(y_int):
        Y[c, i] = 1.0

    return X, Y, y_labels, y_int


def plotar_correlacao(df: pd.DataFrame) -> None:
    """Matriz de correlação entre as 6 features."""
    fig, ax = plt.subplots(figsize=(8, 7))
    corr = df[NOMES_FEATURES].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title('Matriz de Correlação — Coluna Vertebral')
    # Rótulos em português
    labels = ['Inc. Pélvica', 'Tilt Pélvico', 'Lordose Lombar',
              'Inc. Sacral', 'Raio Pélvico', 'Grau Espondilo.']
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels, rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'correlacao.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  correlacao.png salvo")


def plotar_boxplots(df: pd.DataFrame) -> None:
    """Boxplot de cada atributo separado por classe (subplots 2×3)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    labels = ['Inc. Pélvica', 'Tilt Pélvico', 'Lordose Lombar',
              'Inc. Sacral', 'Raio Pélvico', 'Grau Espondilo.']
    cores = {'DH': '#e74c3c', 'SL': '#3498db', 'NO': '#2ecc71'}

    for idx, (feat, label) in enumerate(zip(NOMES_FEATURES, labels)):
        ax = axes[idx]
        dados_por_classe = [df[df['classe'] == cls][feat].values for cls in CLASSES]
        bp = ax.boxplot(dados_por_classe, patch_artist=True, labels=CLASSES)
        for patch, cls in zip(bp['boxes'], CLASSES):
            patch.set_facecolor(cores[cls])
        ax.set_title(label)
        ax.set_xlabel('Classe')
        ax.set_ylabel('Valor')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Boxplots por Atributo e Classe — Coluna Vertebral', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'boxplots.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  boxplots.png salvo")


def plotar_pairplot(df: pd.DataFrame) -> None:
    """Pairplot das features colorido por classe."""
    labels = ['Inc.\nPélvica', 'Tilt\nPélvico', 'Lordose\nLombar',
              'Inc.\nSacral', 'Raio\nPélvico', 'Grau\nEspondilo.']
    palette = {'DH': '#e74c3c', 'SL': '#3498db', 'NO': '#2ecc71'}

    df_plot = df.copy()
    df_plot.columns = labels + ['Classe']

    g = sns.pairplot(df_plot, hue='Classe', palette=palette,
                     plot_kws={'alpha': 0.5, 's': 15},
                     diag_kind='kde')
    g.fig.suptitle('Pairplot — Coluna Vertebral', y=1.02, fontsize=13)
    plt.savefig(os.path.join(DIR_FIGURAS, 'pairplot.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  pairplot.png salvo")


def imprimir_resumo(df: pd.DataFrame) -> None:
    """Resumo estatístico por feature."""
    print("\n=== RESUMO ESTATÍSTICO ===")
    print(f"{'Feature':<22} {'Média':>8} {'Desvio':>8} {'Mín':>8} {'Máx':>8}")
    print("-" * 58)
    for feat in NOMES_FEATURES:
        vals = df[feat]
        print(f"{feat:<22} {vals.mean():>8.2f} {vals.std():>8.2f} "
              f"{vals.min():>8.2f} {vals.max():>8.2f}")

    print(f"\nDistribuição de classes:")
    for cls in CLASSES:
        n = (df['classe'] == cls).sum()
        print(f"  {cls}: {n} amostras ({100*n/len(df):.1f}%)")


if __name__ == "__main__":
    print("=" * 55)
    print("PARTE 1 — ANÁLISE EXPLORATÓRIA: COLUNA VERTEBRAL")
    print("=" * 55)

    caminho_dat = os.path.join(DIR_DATA, 'column_3C.dat')
    df = carregar_dataset(caminho_dat)

    X, Y, y_labels, y_int = organizar_matrizes(df)
    print(f"\nMatriz X: shape {X.shape} (p×N)")
    print(f"Matriz Y: shape {Y.shape} (C×N)")

    imprimir_resumo(df)

    print("\nGerando figuras...")
    plotar_correlacao(df)
    plotar_boxplots(df)
    plotar_pairplot(df)

    # Tarefa 2 — 2 classes: Normal (NO) vs Anormal (DH + SL)
    # Conforme PDF: DH e SL agrupadas em "Anormal" (210 amostras), NO = Normal (100)
    mapa_2classes = {'NO': 0, 'DH': 1, 'SL': 1}  # 0=Normal, 1=Anormal
    y_bin = np.array([mapa_2classes[c] for c in y_labels])
    N2 = X.shape[1]
    Y_bin = np.zeros((2, N2))
    for i, c in enumerate(y_bin):
        Y_bin[c, i] = 1.0

    print(f"\n--- Tarefa 2 (binária): Normal={int((y_bin==0).sum())}, "
          f"Anormal={int((y_bin==1).sum())} ---")

    # Salvar ambas versões para uso posterior
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'resultados'), exist_ok=True)
    np.savez(os.path.join(os.path.dirname(__file__), '..', 'resultados', 'dados_brutos.npz'),
             X=X, Y=Y, y_int=y_int, Y_bin=Y_bin, y_bin=y_bin, allow_pickle=True)
    
    print("Análise exploratória concluída. Figuras em figuras/")
