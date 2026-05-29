<div align="center">

# Inteligência Artificial e Reconhecimento de Padrões

### Classificação bayesiana, otimização metaheurística contínua e combinatória, algoritmos implementados do zero e avaliados de forma reprodutível.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?logo=python&logoColor=white)

</div>

---

Estudo de **reconhecimento de padrões** e **otimização metaheurística** organizado em três
frentes clássicas da área, com todos os algoritmos implementados do zero (sem bibliotecas
de aprendizado de máquina prontas para os classificadores) e avaliados de forma sistemática
e reprodutível.

> 🩺 **Estudo 1: Classificação bayesiana supervisionada:** diagnóstico da coluna vertebral
> a partir de atributos biomecânicos (6 classificadores, 500 rodadas Monte Carlo).
>
> 📈 **Estudo 2: Otimização contínua:** Algoritmo Genético com codificação real (AG-Real)
> vs. *Particle Swarm Optimization* (PSO) em seis funções-objetivo.
>
> 🚁 **Estudo 3: Otimização combinatória:** Problema do Caixeiro-Viajante em 3D (rota de um
> drone com 161 pontos), comparando Algoritmo Genético e *Ant Colony Optimization* (ACO).

---

## Sumário

- [Estrutura do repositório](#estrutura-do-repositório)
- [Pré-requisitos](#pré-requisitos)
- [Estudo 1: Classificação bayesiana](#estudo-1--classificação-bayesiana)
- [Estudo 2: Otimização contínua](#estudo-2--otimização-contínua-ag-real-vs-pso)
- [Estudo 3: Caixeiro-viajante 3D](#estudo-3--caixeiro-viajante-3d-ag-vs-aco)
- [Resultados principais](#resultados-principais)
- [Reprodutibilidade](#reprodutibilidade)

---

## Estrutura do repositório

```
inteligencia_artificial_reconhecimento_de_padroes/
├── parte1_classificacao/          # Estudo 1: Classificação bayesiana
│   ├── data/                      # Dataset Vertebral Column (UCI)
│   ├── src/                       # Scripts numerados (01 a 06) + módulo de classificadores
│   ├── figuras/                   # Gráficos gerados
│   └── resultados/                # Tabelas (CSV) e métricas
├── parte2_otimizacao_continua/    # Estudo 2: AG-Real e PSO
│   ├── src/                       # Funções-objetivo, AG, PSO e experimentos
│   ├── figuras/                   # Superfícies 3D, convergência, heatmaps
│   └── resultados/
├── parte3_caixeiro/               # Estudo 3: TSP 3D
│   ├── data/                      # Coordenadas dos 161 pontos
│   ├── src/                       # AG (Order Crossover) e ACO
│   ├── figuras/                   # Rotas 3D, convergência, boxplots
│   └── resultados/
├── requirements.txt
└── README.md
```

---

## Pré-requisitos

```bash
pip install -r requirements.txt
```

Dependências: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `tabulate`.

---

## Estudo 1: Classificação bayesiana

**Objetivo:** classificar a condição da coluna vertebral a partir de 6 atributos
biomecânicos do dataset *Vertebral Column* (UCI, 310 pacientes), nas tarefas de **3 classes**
(Hérnia de Disco, Espondilolistese, Normal) e **binária** (Normal vs. Anormal).

Seis classificadores implementados do zero: MQO adaptado, Gaussiano Tradicional (QDA),
Gaussiano com Covariâncias Iguais (LDA), Gaussiano com Matriz Agregada, Friedman (com
regularização λ) e Naïve Bayes. A regularização ideal é escolhida por validação cruzada
10-*fold* e a comparação final usa 500 rodadas de Monte Carlo.

```bash
cd parte1_classificacao
python src/01_exploracao.py            # Análise exploratória e hipóteses
python src/02_reducao_dim.py           # Redução de dimensionalidade: PCA, ICA, Isomap, LLE
python src/03_classificadores.py       # Sanity check in-sample
python src/04_kfold_lambda.py          # Busca do λ ideal (Friedman) — 3 classes
python src/05_montecarlo.py            # Monte Carlo, 500 rodadas — 3 classes
python src/06_classificacao_2classes.py  # Tarefa binária: Normal vs. Anormal
```

---

## Estudo 2: Otimização contínua (AG-Real vs. PSO)

**Objetivo:** comparar AG-Real e PSO na otimização de seis funções bidimensionais de
complexidade crescente, do unimodal convexo ao altamente multimodal:

| # | Função | Tipo | Domínio |
|---|--------|------|---------|
| f1 | Esfera (x₁²+x₂²) | minimização | [-100, 100]² |
| f2 | Dois Picos Gaussianos | maximização | x₁∈[-2,4], x₂∈[-2,5] |
| f3 | Ackley | minimização | [-8, 8]² |
| f4 | Rastrigin | minimização | [-5.12, 5.12]² |
| f5 | Coseno + Gaussiana | maximização | [-10, 10]² |
| f6 | Senoidal Multimodal | maximização | [-1, 3]² |

Cada algoritmo é executado em 100 rodadas por função, com estudo de hiperparâmetros.

```bash
cd parte2_otimizacao_continua
python src/funcoes_objetivo.py     # Visualizar as superfícies das 6 funções
python src/ag_real.py              # Testar o AG-Real
python src/pso.py                  # Testar o PSO
python src/experimento.py          # Experimento completo (100 rodadas × 6 funções × 2 algoritmos)
python src/estudo_hiperparams.py   # Estudo de hiperparâmetros (heatmaps)
```

---

## Estudo 3: Caixeiro-viajante 3D (AG vs. ACO)

**Objetivo:** encontrar a rota de custo mínimo para um drone visitar **161 pontos** no
espaço tridimensional. Compara o Algoritmo Genético com *Order Crossover* (OX) e o
*Ant Colony Optimization* (ACO), com análise de convergência e estabilidade em 30 execuções.

```bash
cd parte3_caixeiro
python src/ag_tsp.py       # Testar o AG para TSP
python src/aco_tsp.py      # Testar o ACO para TSP
python src/comparacao.py   # Comparação completa (30 execuções)
```

---

## Resultados principais

### Estudo 1: Classificação bayesiana

**Tarefa de 3 classes** — Monte Carlo, 500 rodadas · λ ideal = **0,001** (validação cruzada 10-*fold*).

| Modelo | Acurácia média | Desvio | Máx. | Mín. |
|--------|:--------------:|:------:|:----:|:----:|
| 🏆 **Gaussiano Tradicional (QDA)** | **0,8397** | 0,0389 | 0,9355 | 0,7097 |
| Friedman (λ=0,001) | 0,8396 | 0,0388 | 0,9355 | 0,7097 |
| Bayes Ingênuo | 0,8264 | 0,0409 | 0,9516 | 0,6935 |
| Gaussiano Mat. Agregada | 0,8091 | 0,0470 | 0,9516 | 0,6613 |
| Gaussiano Cov. Iguais (LDA) | 0,8089 | 0,0470 | 0,9516 | 0,6613 |
| MQO Tradicional | 0,7559 | 0,0413 | 0,8710 | 0,6290 |

**Tarefa binária** — Normal vs. Anormal (Monte Carlo, 500 rodadas).

| Modelo | Acurácia média | Desvio | Máx. | Mín. |
|--------|:--------------:|:------:|:----:|:----:|
| 🏆 **Gaussiano Cov. Iguais (LDA)** | **0,8375** | 0,0419 | 0,9516 | 0,6935 |
| Gaussiano Mat. Agregada | 0,8371 | 0,0419 | 0,9677 | 0,6935 |
| Friedman (λ=0,6) | 0,8331 | 0,0440 | 0,9516 | 0,6774 |
| Gaussiano Tradicional | 0,8245 | 0,0457 | 0,9355 | 0,6774 |
| Bayes Ingênuo | 0,7793 | 0,0462 | 0,9032 | 0,6290 |
| MQO Tradicional | 0,7562 | 0,0500 | 0,8871 | 0,5968 |

### Estudo 2: Otimização contínua (AG-Real vs. PSO, 100 rodadas)

Ambos os algoritmos alcançam o ótimo global nas seis funções; o PSO é mais estável
(desvio nulo) nas unimodais, enquanto o AG converge em menos iterações.

| Função (tipo) | Melhor *f* | AG · média ± desvio | PSO · média ± desvio |
|---------------|:----------:|:-------------------:|:--------------------:|
| f1 — Esfera (min) | 0,0000 | 0,0013 ± 0,0035 | **0,0000 ± 0,0000** |
| f2 — Dois Picos Gaussianos (max) | 2,0031 | 2,0031 ± 0,0000 | 2,0031 ± 0,0000 |
| f3 — Ackley (min) | 0,0000 | 0,0051 ± 0,0094 | **0,0000 ± 0,0000** |
| f4 — Rastrigin (min) | 0,0000 | 0,0016 ± 0,0071 | **0,0000 ± 0,0000** |
| f5 — Coseno + Gaussiana (max) | 2,0004 | **1,8965 ± 0,2488** | 1,8092 ± 0,3155 |
| f6 — Senoidal Multimodal (max) | 6,2524 | 6,1125 ± 0,5093 | **6,1725 ± 0,3580** |

### Estudo 3: Caixeiro-viajante 3D (AG vs. ACO, 30 execuções)

O ACO supera amplamente o AG, com custo muito menor **e** variância mínima — graças à
memória coletiva do feromônio.

| Algoritmo | Melhor custo | Custo médio | Desvio | Moda de gerações |
|-----------|:------------:|:-----------:|:------:|:----------------:|
| 🏆 **ACO** | **1724,16** | 1749,06 | 9,23 | 34 |
| AG (*Order Crossover*) | 4938,55 | 5840,50 | 436,43 | 497 |

---

## Reprodutibilidade

- As **seeds** estão fixadas para reprodutibilidade, exceto nas rodadas de Monte Carlo, onde
  a aleatoriedade é intencional.
- As **figuras** são geradas automaticamente nas subpastas `figuras/` de cada estudo.
- As **tabelas** são salvas em CSV nas subpastas `resultados/` e também impressas no terminal.

---

## Autor

Lucas Roberto de Abreu Rogenski
