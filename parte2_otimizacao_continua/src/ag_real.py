"""
Parte 2 — Otimização Contínua: Algoritmo Genético com Cromossomos Reais.

Implementação do AG-Real com:
  - Seleção por torneio (tamanho 3)
  - Cruzamento aritmético
  - Mutação gaussiana com clamping
  - Elitismo
  - Parada antecipada

Execução: python src/ag_real.py
"""

import numpy as np
from typing import Callable, List, Tuple, Optional


class AGReal:
    """Algoritmo Genético com cromossomos de valores reais."""

    def __init__(
        self,
        pop_size: int = 50,
        max_geracoes: int = 1000,
        taxa_cruzamento: float = 0.85,
        taxa_mutacao: float = 0.10,
        sigma_mutacao: float = 0.1,
        selecao: str = "torneio",
        tamanho_torneio: int = 3,
        elitismo: int = 2,
        parada_antecipada: int = 50,
        seed: Optional[int] = None,
    ):
        self.pop_size = pop_size
        self.max_geracoes = max_geracoes
        self.taxa_cruzamento = taxa_cruzamento
        self.taxa_mutacao = taxa_mutacao
        self.sigma_mutacao = sigma_mutacao
        self.selecao = selecao
        self.tamanho_torneio = tamanho_torneio
        self.elitismo = elitismo
        self.parada_antecipada = parada_antecipada
        self.rng = np.random.default_rng(seed)

    def _inicializar(self, bounds: List[Tuple[float, float]]) -> np.ndarray:
        """Inicializa população uniformemente nos limites."""
        n_dim = len(bounds)
        pop = np.empty((self.pop_size, n_dim))
        for d, (lb, ub) in enumerate(bounds):
            pop[:, d] = self.rng.uniform(lb, ub, self.pop_size)
        return pop

    def _avaliar(
        self, pop: np.ndarray, f: Callable, minimizar: bool
    ) -> np.ndarray:
        """Avalia fitness de toda a população (sinal invertido se maximizar)."""
        fitness = np.array([f(ind) for ind in pop])
        return fitness if minimizar else -fitness

    def _selecionar_torneio(self, fitness: np.ndarray) -> int:
        """Seleção por torneio — retorna índice do vencedor."""
        candidatos = self.rng.integers(0, self.pop_size, self.tamanho_torneio)
        return candidatos[np.argmin(fitness[candidatos])]

    def _cruzar(
        self, pai1: np.ndarray, pai2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cruzamento aritmético: filho = α·pai1 + (1-α)·pai2."""
        alpha = self.rng.uniform(0, 1)
        filho1 = alpha * pai1 + (1 - alpha) * pai2
        filho2 = (1 - alpha) * pai1 + alpha * pai2
        return filho1, filho2

    def _mutar(
        self, individuo: np.ndarray, bounds: List[Tuple[float, float]]
    ) -> np.ndarray:
        """Mutação gaussiana com clamping nos limites."""
        mutante = individuo.copy()
        for d, (lb, ub) in enumerate(bounds):
            if self.rng.random() < self.taxa_mutacao:
                sigma = self.sigma_mutacao * (ub - lb)
                mutante[d] += self.rng.normal(0, sigma)
                mutante[d] = np.clip(mutante[d], lb, ub)
        return mutante

    def otimizar(
        self,
        f: Callable,
        bounds: List[Tuple[float, float]],
        tipo: str = "min",
    ) -> Tuple[np.ndarray, float, List[float], int]:
        """
        Executa o AG-Real.

        Retorna
        -------
        x_best : ndarray — melhor solução encontrada
        f_best : float — valor da função na melhor solução (sinal original)
        historico : list[float] — melhor fitness por geração (sinal original)
        geracao_convergencia : int — geração onde parou de melhorar
        """
        minimizar = (tipo == "min")
        pop = self._inicializar(bounds)
        fitness = self._avaliar(pop, f, minimizar)

        idx_best = np.argmin(fitness)
        x_best = pop[idx_best].copy()
        f_best_interno = fitness[idx_best]
        historico = []
        sem_melhora = 0
        geracao_convergencia = 0

        for geracao in range(self.max_geracoes):
            # Elitismo: guardar os melhores
            idx_elite = np.argsort(fitness)[: self.elitismo]
            elite = pop[idx_elite].copy()

            nova_pop = list(elite)

            while len(nova_pop) < self.pop_size:
                i1 = self._selecionar_torneio(fitness)
                i2 = self._selecionar_torneio(fitness)
                pai1, pai2 = pop[i1], pop[i2]

                if self.rng.random() < self.taxa_cruzamento:
                    filho1, filho2 = self._cruzar(pai1, pai2)
                else:
                    filho1, filho2 = pai1.copy(), pai2.copy()

                filho1 = self._mutar(filho1, bounds)
                filho2 = self._mutar(filho2, bounds)
                nova_pop.append(filho1)
                if len(nova_pop) < self.pop_size:
                    nova_pop.append(filho2)

            pop = np.array(nova_pop[: self.pop_size])
            fitness = self._avaliar(pop, f, minimizar)

            idx_geracao_best = np.argmin(fitness)
            if fitness[idx_geracao_best] < f_best_interno:
                f_best_interno = fitness[idx_geracao_best]
                x_best = pop[idx_geracao_best].copy()
                sem_melhora = 0
                geracao_convergencia = geracao
            else:
                sem_melhora += 1

            # Registra valor original (não invertido)
            f_atual = f(x_best)
            historico.append(f_atual)

            if sem_melhora >= self.parada_antecipada:
                break

        f_best = f(x_best)
        return x_best, f_best, historico, geracao_convergencia


if __name__ == "__main__":
    from funcoes_objetivo import get_todas_funcoes

    print("=== Teste AG-Real ===\n")
    funcoes = get_todas_funcoes()

    for i, (f, bounds, tipo, nome) in enumerate(funcoes, 1):
        ag = AGReal(pop_size=50, max_geracoes=500, seed=42)
        x_best, f_best, hist, gen_conv = ag.otimizar(f, bounds, tipo)
        print(f"Função {i} ({nome}):")
        print(f"  x* = [{x_best[0]:.4f}, {x_best[1]:.4f}]")
        print(f"  f* = {f_best:.6f}")
        print(f"  Convergiu na geração: {gen_conv}\n")
