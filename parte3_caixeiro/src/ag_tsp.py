"""
Parte 3 — Caixeiro-Viajante 3D: Algoritmo Genético para TSP.

Cromossomo: permutação dos índices [1..160] (origem 0 fixo no início e fim).
Crossover: Order Crossover (OX).
Mutação: swap de 2 genes, probabilidade 1%.
Seleção: torneio (tamanho 3).
Elitismo: 2 melhores indivíduos passam direto.

Execução: python src/ag_tsp.py
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

# Permitir importações locais
sys.path.insert(0, os.path.dirname(__file__))


def carregar_pontos(caminho_csv: str) -> Tuple[np.ndarray, np.ndarray]:
    """Carrega pontos do CSV e retorna (coords [N×3], grupos [N])."""
    df = pd.read_csv(caminho_csv, header=None, names=['x', 'y', 'z', 'grupo'])
    coords = df[['x', 'y', 'z']].values
    grupos = df['grupo'].values.astype(int)
    return coords, grupos


def calcular_matriz_distancias(coords: np.ndarray) -> np.ndarray:
    """Calcula matriz de distâncias euclidianas 3D (vetorizado)."""
    n = len(coords)
    # Usando broadcasting: diff[i,j] = coords[i] - coords[j]
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return dist


def calcular_custo(rota: np.ndarray, dist: np.ndarray) -> float:
    """Custo total da rota fechada: 0 → π(1) → ... → π(n-1) → 0."""
    rota_completa = np.concatenate([[0], rota, [0]])
    return float(np.sum(dist[rota_completa[:-1], rota_completa[1:]]))


class AGTSP:
    """Algoritmo Genético para o Problema do Caixeiro-Viajante 3D."""

    def __init__(
        self,
        n_pop: int = 100,
        max_geracoes: int = 500,
        taxa_cruzamento: float = 0.85,
        taxa_mutacao: float = 0.01,
        tamanho_torneio: int = 3,
        elitismo: int = 2,
        parada_antecipada: int = 50,
        seed: Optional[int] = None,
    ):
        self.n_pop = n_pop
        self.max_geracoes = max_geracoes
        self.taxa_cruzamento = taxa_cruzamento
        self.taxa_mutacao = taxa_mutacao
        self.tamanho_torneio = tamanho_torneio
        self.elitismo = elitismo
        self.parada_antecipada = parada_antecipada
        self.rng = np.random.default_rng(seed)

    def _inicializar(self, n_cidades: int) -> np.ndarray:
        """População inicial: permutações aleatórias de [1..n_cidades]."""
        indices = np.arange(1, n_cidades)  # cidades sem a origem (0)
        pop = np.array([self.rng.permutation(indices) for _ in range(self.n_pop)])
        return pop

    def _selecionar_torneio(self, custos: np.ndarray) -> int:
        """Seleção por torneio — retorna índice do vencedor."""
        candidatos = self.rng.integers(0, self.n_pop, self.tamanho_torneio)
        return candidatos[np.argmin(custos[candidatos])]

    def _crossover_ox(self, pai1: np.ndarray, pai2: np.ndarray) -> np.ndarray:
        """Order Crossover (OX): preserva ordem relativa do pai2 após segmento do pai1."""
        n = len(pai1)
        c1, c2 = sorted(self.rng.integers(0, n, 2))
        if c1 == c2:
            c2 = min(c2 + 1, n)

        filho = np.full(n, -1, dtype=pai1.dtype)
        filho[c1:c2] = pai1[c1:c2]

        # Preencher restante com a ordem do pai2
        segmento = set(pai1[c1:c2])
        restantes = [g for g in pai2 if g not in segmento]
        idx = 0
        for i in range(n):
            if filho[i] == -1:
                filho[i] = restantes[idx]
                idx += 1
        return filho

    def _mutar_swap(self, individuo: np.ndarray) -> np.ndarray:
        """Mutação por swap de 2 genes aleatórios."""
        mutante = individuo.copy()
        if self.rng.random() < self.taxa_mutacao:
            i, j = self.rng.integers(0, len(mutante), 2)
            mutante[i], mutante[j] = mutante[j], mutante[i]
        return mutante

    def otimizar(
        self, dist: np.ndarray
    ) -> Tuple[np.ndarray, float, List[float], int]:
        """
        Executa o AG-TSP.

        Parâmetros
        ----------
        dist : ndarray shape (N, N) — matriz de distâncias

        Retorna
        -------
        rota_best : ndarray — melhor permutação de [1..N-1]
        custo_best : float — custo da melhor rota
        historico : list[float] — melhor custo por geração
        geracao_convergencia : int
        """
        n_cidades = dist.shape[0]
        pop = self._inicializar(n_cidades)

        custos = np.array([calcular_custo(ind, dist) for ind in pop])
        idx_best = np.argmin(custos)
        rota_best = pop[idx_best].copy()
        custo_best = custos[idx_best]

        historico = [custo_best]
        sem_melhora = 0
        geracao_convergencia = 0

        for geracao in range(self.max_geracoes):
            idx_elite = np.argsort(custos)[: self.elitismo]
            elite = pop[idx_elite].copy()

            nova_pop = list(elite)

            while len(nova_pop) < self.n_pop:
                i1 = self._selecionar_torneio(custos)
                i2 = self._selecionar_torneio(custos)
                pai1, pai2 = pop[i1], pop[i2]

                if self.rng.random() < self.taxa_cruzamento:
                    filho = self._crossover_ox(pai1, pai2)
                else:
                    filho = pai1.copy()

                filho = self._mutar_swap(filho)
                nova_pop.append(filho)

            pop = np.array(nova_pop[: self.n_pop])
            custos = np.array([calcular_custo(ind, dist) for ind in pop])

            idx_g = np.argmin(custos)
            if custos[idx_g] < custo_best:
                custo_best = custos[idx_g]
                rota_best = pop[idx_g].copy()
                sem_melhora = 0
                geracao_convergencia = geracao
            else:
                sem_melhora += 1

            historico.append(custo_best)

            if sem_melhora >= self.parada_antecipada:
                break

        return rota_best, custo_best, historico, geracao_convergencia


if __name__ == "__main__":
    caminho = os.path.join(os.path.dirname(__file__), '..', 'data',
                           'ProblemaCaixeiroViajante.csv')
    coords, grupos = carregar_pontos(caminho)
    print(f"Pontos carregados: {len(coords)} (grupos: {np.unique(grupos)})")

    print("Calculando matriz de distâncias...")
    dist = calcular_matriz_distancias(coords)

    print("Executando AG-TSP (seed=42)...")
    ag = AGTSP(n_pop=100, max_geracoes=200, seed=42)
    rota, custo, hist, gen_conv = ag.otimizar(dist)

    print(f"\nMelhor custo encontrado: {custo:.2f}")
    print(f"Convergiu na geração: {gen_conv}")
    print(f"Total de gerações executadas: {len(hist)}")
    print(f"Primeiros 10 destinos: {rota[:10]}")
