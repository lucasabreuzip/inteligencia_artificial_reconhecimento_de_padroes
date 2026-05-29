"""
Parte 2 — Otimização Contínua: Definição das 6 funções objetivo.

Cada função retorna (callable_f, bounds, tipo, nome) onde:
  - callable_f: função f(x) com x = [x1, x2]
  - bounds: [(min1, max1), (min2, max2)]
  - tipo: "min" ou "max"
  - nome: nome legível da função

Execução: python src/funcoes_objetivo.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Callable, List, Tuple


def funcao_1() -> Tuple[Callable, List[Tuple], str, str]:
    """f = x1^2 + x2^2 — Esfera, minimização."""
    def f(x: np.ndarray) -> float:
        return x[0]**2 + x[1]**2
    bounds = [(-100.0, 100.0), (-100.0, 100.0)]
    return f, bounds, "min", "f1: Esfera (x₁²+x₂²)"


def funcao_2() -> Tuple[Callable, List[Tuple], str, str]:
    """
    f = exp(-(x1^2+x2^2)) + 2*exp(-((x1-1.7)^2+(x2-1.7)^2)) — maximização.

    Decisão de projeto: interpretação do enunciado com pico em ~(1.7, 1.7),
    conforme o gráfico do PDF que mostra dois picos, o maior em (1.7, 1.7).
    """
    def f(x: np.ndarray) -> float:
        return (np.exp(-(x[0]**2 + x[1]**2)) +
                2.0 * np.exp(-((x[0] - 1.7)**2 + (x[1] - 1.7)**2)))
    bounds = [(-2.0, 4.0), (-2.0, 5.0)]
    return f, bounds, "max", "f2: Dois Picos Gaussianos"


def funcao_3() -> Tuple[Callable, List[Tuple], str, str]:
    """f = Ackley — minimização, mínimo global em (0,0)."""
    def f(x: np.ndarray) -> float:
        soma_sq = 0.5 * (x[0]**2 + x[1]**2)
        soma_cos = 0.5 * (np.cos(2 * np.pi * x[0]) + np.cos(2 * np.pi * x[1]))
        return -20.0 * np.exp(-0.2 * np.sqrt(soma_sq)) - np.exp(soma_cos) + 20.0 + np.e
    bounds = [(-8.0, 8.0), (-8.0, 8.0)]
    return f, bounds, "min", "f3: Ackley"


def funcao_4() -> Tuple[Callable, List[Tuple], str, str]:
    """f = Rastrigin — minimização, altamente multimodal, mínimo global em (0,0)."""
    def f(x: np.ndarray) -> float:
        return ((x[0]**2 - 10.0 * np.cos(2 * np.pi * x[0]) + 10.0) +
                (x[1]**2 - 10.0 * np.cos(2 * np.pi * x[1]) + 10.0))
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    return f, bounds, "min", "f4: Rastrigin"


def funcao_5() -> Tuple[Callable, List[Tuple], str, str]:
    """f = x1*cos(x1)/20 + 2*exp(-x1^2-(x2-1)^2) + 0.01*x1*x2 — maximização."""
    def f(x: np.ndarray) -> float:
        return (x[0] * np.cos(x[0]) / 20.0 +
                2.0 * np.exp(-x[0]**2 - (x[1] - 1.0)**2) +
                0.01 * x[0] * x[1])
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]
    return f, bounds, "max", "f5: Coseno+Gaussiana"


def funcao_6() -> Tuple[Callable, List[Tuple], str, str]:
    """f = x1*sin(4*pi*x1) - x2*sin(4*pi*x2+pi) + 1 — maximização."""
    def f(x: np.ndarray) -> float:
        return (x[0] * np.sin(4 * np.pi * x[0]) -
                x[1] * np.sin(4 * np.pi * x[1] + np.pi) + 1.0)
    bounds = [(-1.0, 3.0), (-1.0, 3.0)]
    return f, bounds, "max", "f6: Senoidal Multimodal"


def get_todas_funcoes() -> List[Tuple]:
    """Retorna lista com as 6 funções objetivo."""
    return [funcao_1(), funcao_2(), funcao_3(), funcao_4(), funcao_5(), funcao_6()]


def plotar_superficie(f_info: Tuple, ax=None, n_pts: int = 100) -> None:
    """Gera surface plot 3D de uma função."""
    f, bounds, tipo, nome = f_info
    x1 = np.linspace(bounds[0][0], bounds[0][1], n_pts)
    x2 = np.linspace(bounds[1][0], bounds[1][1], n_pts)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.array([[f(np.array([x1v, x2v])) for x1v in x1] for x2v in x2])

    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X1, X2, Z, cmap=cm.viridis, alpha=0.8)
    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_zlabel('f(x)')
    ax.set_title(f'{nome} ({tipo}imização)')
    return ax


if __name__ == "__main__":
    import os
    os.makedirs("../figuras", exist_ok=True)

    funcoes = get_todas_funcoes()
    print("=== Funções Objetivo — Parte 2 ===\n")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12),
                              subplot_kw={'projection': '3d'})
    axes = axes.flatten()

    for i, (f_info, ax) in enumerate(zip(funcoes, axes)):
        f, bounds, tipo, nome = f_info
        print(f"Função {i+1}: {nome}")
        print(f"  Domínio: x1 ∈ {bounds[0]}, x2 ∈ {bounds[1]}")
        print(f"  Tipo: {tipo}imização\n")
        plotar_superficie(f_info, ax=ax)

    plt.tight_layout()
    plt.savefig("../figuras/todas_funcoes.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Superfícies salvas em figuras/todas_funcoes.png")
