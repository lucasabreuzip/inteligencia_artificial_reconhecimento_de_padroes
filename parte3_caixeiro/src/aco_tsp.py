"""
Parte 3 — Caixeiro-Viajante 3D: Ant Colony Optimization (ACO) para TSP.

Implementação do ACO padrão com:
  - Inicialização de feromônio via heurística do vizinho mais próximo
  - Regra de probabilidade com α (feromônio) e β (heurística)
  - Evaporação e reforço de feromônio
  - Parada antecipada por estagnação

Execução: python src/aco_tsp.py
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

sys.path.insert(0, os.path.dirname(__file__))
from ag_tsp import carregar_pontos, calcular_matriz_distancias, calcular_custo


def heuristica_vizinho_mais_proximo(dist: np.ndarray, inicio: int = 0) -> Tuple[np.ndarray, float]:
    """Constrói rota gulosa pelo vizinho mais próximo."""
    n = dist.shape[0]
    visitados = np.zeros(n, dtype=bool)
    visitados[inicio] = True
    rota = [inicio]
    atual = inicio
    custo = 0.0

    for _ in range(n - 1):
        proximos = np.where(~visitados)[0]
        idx = proximos[np.argmin(dist[atual, proximos])]
        custo += dist[atual, idx]
        rota.append(idx)
        visitados[idx] = True
        atual = idx

    custo += dist[atual, inicio]
    rota_sem_origem = np.array(rota[1:])
    return rota_sem_origem, custo


class ACOTSP:
    """Ant Colony Optimization para o Problema do Caixeiro-Viajante 3D."""

    def __init__(
        self,
        n_formigas: int = 30,
        max_iter: int = 200,
        alpha: float = 1.0,
        beta: float = 5.0,
        rho: float = 0.5,
        Q: float = 100.0,
        parada_antecipada: int = 30,
        seed: Optional[int] = None,
    ):
        self.n_formigas = n_formigas
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.parada_antecipada = parada_antecipada
        self.rng = np.random.default_rng(seed)

    def _construir_rota(
        self,
        tau: np.ndarray,
        eta: np.ndarray,
        n: int,
    ) -> np.ndarray:
        """Constrói rota de uma formiga usando probabilidade proporcional."""
        visitados = np.zeros(n, dtype=bool)
        visitados[0] = True
        atual = 0
        rota = [0]

        for _ in range(n - 1):
            nao_visitados = np.where(~visitados)[0]
            # Numerador: tau^alpha * eta^beta
            numeradores = (tau[atual, nao_visitados] ** self.alpha *
                           eta[atual, nao_visitados] ** self.beta)
            soma = numeradores.sum()

            if soma == 0:
                # Fallback: escolher aleatoriamente
                idx = self.rng.integers(0, len(nao_visitados))
            else:
                probs = numeradores / soma
                idx = self.rng.choice(len(nao_visitados), p=probs)

            proximo = nao_visitados[idx]
            visitados[proximo] = True
            rota.append(proximo)
            atual = proximo

        return np.array(rota[1:])  # sem a origem

    def otimizar(
        self, dist: np.ndarray
    ) -> Tuple[np.ndarray, float, List[float], int]:
        """
        Executa o ACO-TSP.

        Parâmetros
        ----------
        dist : ndarray shape (N, N) — matriz de distâncias

        Retorna
        -------
        rota_best : ndarray — melhor permutação de [1..N-1]
        custo_best : float
        historico : list[float] — melhor custo por iteração
        iteracao_convergencia : int
        """
        n = dist.shape[0]

        # Heurística η_ij = 1/d_ij (evitar divisão por zero na diagonal)
        with np.errstate(divide='ignore', invalid='ignore'):
            eta = np.where(dist > 0, 1.0 / dist, 0.0)

        # Inicialização do feromônio usando custo da heurística NN
        _, l_nn = heuristica_vizinho_mais_proximo(dist)
        tau_0 = 1.0 / (n * max(l_nn, 1e-10))
        tau = np.full((n, n), tau_0)
        np.fill_diagonal(tau, 0.0)

        # Melhor solução global
        rota_nn, custo_nn = heuristica_vizinho_mais_proximo(dist)
        rota_best = rota_nn.copy()
        custo_best = custo_nn

        historico = [custo_best]
        sem_melhora = 0
        iteracao_convergencia = 0

        for it in range(self.max_iter):
            rotas = []
            custos_iter = []

            for _ in range(self.n_formigas):
                rota = self._construir_rota(tau, eta, n)
                custo = calcular_custo(rota, dist)
                rotas.append(rota)
                custos_iter.append(custo)

            # Evaporação
            tau *= (1.0 - self.rho)

            # Reforço: todas as formigas depositam feromônio
            for rota, custo in zip(rotas, custos_iter):
                delta = self.Q / custo
                rota_completa = np.concatenate([[0], rota, [0]])
                for k in range(len(rota_completa) - 1):
                    i, j = rota_completa[k], rota_completa[k + 1]
                    tau[i, j] += delta
                    tau[j, i] += delta  # TSP simétrico

            # Atualizar melhor global
            idx_melhor = np.argmin(custos_iter)
            if custos_iter[idx_melhor] < custo_best:
                custo_best = custos_iter[idx_melhor]
                rota_best = rotas[idx_melhor].copy()
                sem_melhora = 0
                iteracao_convergencia = it
            else:
                sem_melhora += 1

            historico.append(custo_best)

            if sem_melhora >= self.parada_antecipada:
                break

        return rota_best, custo_best, historico, iteracao_convergencia


if __name__ == "__main__":
    caminho = os.path.join(os.path.dirname(__file__), '..', 'data',
                           'ProblemaCaixeiroViajante.csv')
    coords, grupos = carregar_pontos(caminho)
    print(f"Pontos carregados: {len(coords)}")

    print("Calculando matriz de distâncias...")
    dist = calcular_matriz_distancias(coords)

    print("Executando ACO-TSP (seed=42)...")
    aco = ACOTSP(n_formigas=30, max_iter=100, seed=42)
    rota, custo, hist, it_conv = aco.otimizar(dist)

    print(f"\nMelhor custo encontrado: {custo:.2f}")
    print(f"Convergiu na iteração: {it_conv}")
    print(f"Total de iterações: {len(hist)}")
    print(f"Primeiros 10 destinos: {rota[:10]}")
