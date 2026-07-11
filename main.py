from typing import List, Dict
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
from src.analysis import Analysis
from src.neural_networks.neural_network import NeuralNetwork
from src.neural_networks.backpropagation_neural_network import BackpropagationNeuralNetwork
from src.neural_networks.elm_neural_network import ElmNeuralNetwork
from src.neural_networks.elm_pso_neural_network import ElmPsoNeuralNetwork
from src.neural_networks.orthogonal_elm_pso_neural_network import OrthogonalElmPsoNeuralNetwork
from src.runner import Runner

RANDOM_STATE = 42
TEST_SIZE = 0.2
RUN_TIMES = 30

BACKPROPAGATION_LEARNING_RATE = 0.01

PSO_POPULATION_SIZE = 50
PSO_MAX_ITERATIONS = 100
PSO_W = 0.729
PSO_C1 = 2.0
PSO_C2 = 2.0
PSO_LOWER_BOUND = -1
PSO_UPPER_BOUND = 1
PSO_TEST_SIZE = 0.4

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine"),
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer"),
]

all_results: Dict[str, Dict[str, List[NeuralNetwork]]] = {}
analysis_list: List[Analysis] = []
best_results: Dict[str, Dict[str, NeuralNetwork]] = {}

for dataset in datasets:
    train_dataset, test_dataset = dataset.split_train_test(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_dataset, test_dataset = Dataset.normalize(train_dataset, test_dataset)
    internal_train_dataset, internal_validation_dataset = train_dataset.split_train_test(test_size=PSO_TEST_SIZE, random_state=RANDOM_STATE)

    HIDDEN_LAYER_SIZE = 2 * train_dataset.n_features
    ORTHOGONALITY_PENALTY_WEIGHT = 1 / (4 * train_dataset.n_features)

    neural_networks: List[NeuralNetwork] = [
        BackpropagationNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            learning_rate=BACKPROPAGATION_LEARNING_RATE,
            max_iterations=PSO_MAX_ITERATIONS * PSO_POPULATION_SIZE,
            random_state=RANDOM_STATE,
        ),
        ElmNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            random_state=RANDOM_STATE,
        ),
        ElmPsoNeuralNetwork(
            train_dataset=train_dataset,
            internal_train_dataset=internal_train_dataset,
            internal_validation_dataset=internal_validation_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            population_size=PSO_POPULATION_SIZE,
            max_iterations=PSO_MAX_ITERATIONS,
            w=PSO_W,
            c1=PSO_C1,
            c2=PSO_C2,
            lower_bound=PSO_LOWER_BOUND,
            upper_bound=PSO_UPPER_BOUND,
            random_state=RANDOM_STATE,
        ),
        OrthogonalElmPsoNeuralNetwork(
            train_dataset=train_dataset,
            internal_train_dataset=internal_train_dataset,
            internal_validation_dataset=internal_validation_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            population_size=PSO_POPULATION_SIZE,
            max_iterations=PSO_MAX_ITERATIONS,
            w=PSO_W,
            c1=PSO_C1,
            c2=PSO_C2,
            lower_bound=PSO_LOWER_BOUND,
            upper_bound=PSO_UPPER_BOUND,
            orthogonality_penalty_weight=ORTHOGONALITY_PENALTY_WEIGHT,
            random_state=RANDOM_STATE,
        ),
    ]

    all_results[dataset.name] = {}
    best_results[dataset.name] = {}
    best_neural_networks: List[NeuralNetwork] = []

    for neural_network in neural_networks:
        runner = Runner(
            neural_network=neural_network,
            test_dataset=test_dataset,
            run_times=RUN_TIMES
        )

        trained_neural_networks, best_neural_network = runner.run()

        all_results[dataset.name][neural_network.name] = trained_neural_networks
        best_results[dataset.name][neural_network.name] = best_neural_network
        best_neural_networks.append(best_neural_network)

    analysis_list.append(Analysis(best_neural_networks, test_dataset, "output"))

for analysis in analysis_list:
    print(f"\n{analysis.dataset.name}")
    print("=" * 59)

    analysis.plot_confusion_matrices()
    analysis.plot_fitness_convergence()

    print(f"Average Metrics ({RUN_TIMES} runs):")
    print(analysis.metrics_table_mean(all_results))

    print(f"\nMetrics of the best solution ({RUN_TIMES} runs):")
    print(analysis.metrics_table())
    print("=" * 59)

for dataset in datasets:
    best_orthogonal_elm_pso_neural_network: OrthogonalElmPsoNeuralNetwork = best_results[dataset.name]["Orthogonal ELM+PSO"]
    best_orthogonal_elm_pso_neural_network.plot_orthogonal_matrix_heatmap(f"output/{dataset.name}_orthogonal_matrix_heatmap.png")
