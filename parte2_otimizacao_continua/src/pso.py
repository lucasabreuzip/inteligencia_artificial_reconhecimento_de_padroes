"""
Parte 2 — Otimização Contínua: Particle Swarm Optimization (PSO).

Implementação do PSO padrão com:
  - Inércia w, componentes cognitivo c1 e social c2
  - Clamping em posição e velocidade
  - Parada antecipada por estagnação

Equações:
  v_i(t+1) = w·v_i(t) + c1·r1·(pbest_i − x_i(t)) + c2·r2·(gbest − x_i(t))
  x_i(t+1) = x_i(t) + v_i(t+1)

Execução: python src/pso.py
"""

import numpy as np
from typing import Callable, List, Tuple, Optional


class PSO:
    """Particle Swarm Optimization."""

    def __init__(
        self,
        n_particulas: int = 30,
        max_iter: int = 1000,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        fator_vmax: float = 0.2,
        parada_antecipada: int = 50,
        seed: Optional[int] = None,
    ):
        self.n_particulas = n_particulas
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.fator_vmax = fator_vmax
        self.parada_antecipada = parada_antecipada
        self.rng = np.random.default_rng(seed)

    def otimizar(
        self,
        f: Callable,
        bounds: List[Tuple[float, float]],
        tipo: str = "min",
    ) -> Tuple[np.ndarray, float, List[float], int]:
        """
        Executa o PSO.

        Retorna
        -------
        x_best : ndarray — melhor posição global encontrada
        f_best : float — valor da função (sinal original)
        historico : list[float] — melhor gbest por iteração (sinal original)
        iteracao_convergencia : int — iteração onde parou de melhorar
        """
        minimizar = (tipo == "min")
        n_dim = len(bounds)

        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])
        ranges = ub - lb
        v_max = self.fator_vmax * ranges

        # Inicialização
        pos = lb + self.rng.random((self.n_particulas, n_dim)) * ranges
        vel = self.rng.uniform(-v_max, v_max, (self.n_particulas, n_dim))

        def _fitness(x: np.ndarray) -> float:
            v = f(x)
            return v if minimizar else -v

        pbest_pos = pos.copy()
        pbest_fit = np.array([_fitness(p) for p in pbest_pos])

        idx_g = np.argmin(pbest_fit)
        gbest_pos = pbest_pos[idx_g].copy()
        gbest_fit = pbest_fit[idx_g]

        historico = []
        sem_melhora = 0
        iteracao_convergencia = 0

        for it in range(self.max_iter):
            r1 = self.rng.random((self.n_particulas, n_dim))
            r2 = self.rng.random((self.n_particulas, n_dim))

            vel = (self.w * vel
                   + self.c1 * r1 * (pbest_pos - pos)
                   + self.c2 * r2 * (gbest_pos - pos))

            # Clamping velocidade
            vel = np.clip(vel, -v_max, v_max)

            pos = pos + vel

            # Clamping posição
            pos = np.clip(pos, lb, ub)

            # Avaliar e atualizar pbest
            fits = np.array([_fitness(p) for p in pos])
            melhorou = fits < pbest_fit
            pbest_pos[melhorou] = pos[melhorou].copy()
            pbest_fit[melhorou] = fits[melhorou]

            # Atualizar gbest
            idx_g = np.argmin(pbest_fit)
            if pbest_fit[idx_g] < gbest_fit:
                gbest_fit = pbest_fit[idx_g]
                gbest_pos = pbest_pos[idx_g].copy()
                sem_melhora = 0
                iteracao_convergencia = it
            else:
                sem_melhora += 1

            f_atual = f(gbest_pos)
            historico.append(f_atual)

            if sem_melhora >= self.parada_antecipada:
                break

        f_best = f(gbest_pos)
        return gbest_pos, f_best, historico, iteracao_convergencia


if __name__ == "__main__":
    from funcoes_objetivo import get_todas_funcoes

    print("=== Teste PSO ===\n")
    funcoes = get_todas_funcoes()

    for i, (f, bounds, tipo, nome) in enumerate(funcoes, 1):
        pso = PSO(n_particulas=30, max_iter=500, seed=42)
        x_best, f_best, hist, it_conv = pso.otimizar(f, bounds, tipo)
        print(f"Função {i} ({nome}):")
        print(f"  x* = [{x_best[0]:.4f}, {x_best[1]:.4f}]")
        print(f"  f* = {f_best:.6f}")
        print(f"  Convergiu na iteração: {it_conv}\n")
