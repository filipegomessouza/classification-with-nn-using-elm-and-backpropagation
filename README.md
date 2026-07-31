# Otimização de Redes Neurais Baseadas em ELM via PSO com Restrição de Ortogonalidade

**Aluno:** Filipe Gomes Arante de Souza

Estudo comparativo entre quatro algoritmos de treinamento para redes neurais de uma única camada escondida aplicados a problemas de classificação:

| Algoritmo | Descrição |
|---|---|
| **Backpropagation** | Pesos ajustados iterativamente via gradiente descendente (`MLPClassifier` do scikit-learn) |
| **ELM** | *Extreme Learning Machine*: pesos ocultos aleatórios fixos, com pesos de saída resolvidos analiticamente via pseudo-inversa |
| **ELM + PSO** | ELM cujos pesos ocultos são otimizados por *Particle Swarm Optimization* |
| **ELM + PSO Ortogonal** | ELM + PSO com penalidade de ortogonalidade ($W^TW = I$) na função de fitness do PSO |

Os experimentos são executados nos datasets **Wine** e **Breast Cancer**, disponíveis na biblioteca `scikit-learn`.

Ao final, são discutidas duas questões:
1. O uso do PSO para otimizar os pesos ocultos do ELM superou o Backpropagation em termos de métricas de classificação?
2. Qual foi o impacto da restrição de ortogonalidade $W^TW = I$ na capacidade de generalização da rede e na velocidade de convergência do PSO?

## Estrutura do projeto

```
.
├── notebook.ipynb              # Notebook completo: implementação, execução e discussão dos resultados
├── main.py                     # Script que roda o mesmo experimento fora do notebook
├── requirements.txt            # Dependências do projeto
├── output/                     # Gráficos e imagens gerados pela execução (gitignored)
└── src/
    ├── analysis.py              # Geração de matrizes de confusão, curvas de convergência e tabelas de métricas
    ├── runner.py                 # Executa cada rede neural N vezes e seleciona a melhor solução
    ├── datasets/
    │   └── dataset.py             # Encapsula dados, split treino/teste e normalização
    └── neural_networks/
        ├── neural_network.py                     # Classe abstrata comum a todos os modelos
        ├── backpropagation_neural_network.py      # Implementação via MLPClassifier
        ├── elm_neural_network.py                  # Implementação do ELM
        ├── elm_pso_neural_network.py               # ELM com pesos ocultos otimizados por PSO
        └── orthogonal_elm_pso_neural_network.py    # ELM + PSO com penalidade de ortogonalidade
```

## Metodologia

- Divisão treino/teste: **80% / 20%**, estratificada, com `random_state = 42`.
- Cada algoritmo é executado **30 vezes** (seeds de 42 a 71) para avaliar robustez.
- Os dados são normalizados com `StandardScaler` (fit no treino, aplicado no teste).
- Para as variantes com PSO, o conjunto de treino é subdividido em treino interno (60%) e validação interna (40%), usada para calcular a fitness.

**Hiperparâmetros principais:**

| Parâmetro | Valor |
|---|---|
| Neurônios ocultos | 2 × número de colunas do dataset |
| Taxa de aprendizado (Backpropagation) | 0,01 |
| Máx. iterações (Backpropagation) | `PSO_MAX_ITERATIONS × PSO_POPULATION_SIZE` |
| Inércia `w` (PSO) | 0,729 |
| Coeficiente cognitivo `c1` (PSO) | 2,0 |
| Coeficiente social `c2` (PSO) | 2,0 |
| Bounds (PSO) | [-1, 1] |
| Tamanho da população (PSO) | 50 |
| Iterações (PSO) | 100 |
| Peso da penalidade de ortogonalidade $\lambda$ | $1 / (4 \times \text{n\_features})$ |

## Instalação

Requer Python 3.12+.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Uso

### Via notebook

Abra e execute `notebook.ipynb` (contém a implementação completa, execução dos experimentos e a análise/discussão dos resultados).

### Via script

```bash
python main.py
```

O script roda o mesmo experimento do notebook e salva os gráficos gerados (matrizes de confusão, curvas de convergência de fitness e heatmaps da matriz $W^TW$) no diretório `output/`.

## Principais conclusões

- **Backpropagation vs. PSO:** em média, o Backpropagation superou as variantes baseadas em PSO em ambos os datasets, mas todos os algoritmos empataram na melhor solução do Wine (100% de acurácia) e no Breast Cancer (98,2% entre Backpropagation, ELM+PSO e Orthogonal ELM+PSO). Em contrapartida, o ELM puro é ordens de magnitude mais rápido para treinar que as demais abordagens.
- **Restrição de ortogonalidade:** o impacto nas métricas médias de acurácia foi pequeno e inconsistente entre os datasets. O efeito mais relevante apareceu no perfil de erros do Breast Cancer, onde a ortogonalidade guiou o PSO para soluções com mais falsos negativos.

Detalhes completos da análise estão na seção "Análise e Discussão dos Resultados" do notebook.
