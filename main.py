import pprint
from typing import List
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
from src.analysis import Analysis
from src.neural_networks.neural_network import NeuralNetwork
from src.neural_networks.backpropagation_neural_network import BackpropagationNeuralNetwork
from src.neural_networks.elm_neural_network import ElmNeuralNetwork
from src.neural_networks.elm_pso_neural_network import ElmPsoNeuralNetwork
from src.neural_networks.orthogonal_elm_pso_neural_network import OrthogonalElmPsoNeuralNetwork

RANDOM_STATE = 42
TEST_SIZE = 0.2
PSO_POPULATION_SIZE = 50
PSO_MAX_ITERATIONS = 100
PSO_W = 0.729
PSO_C1 = 2.0
PSO_C2 = 2.0
PSO_LOWER_BOUND = -1
PSO_UPPER_BOUND = 1
PSO_TEST_SIZE = 0.4

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine").normalize(),
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer").normalize(),
]

analysis_list: List[Analysis] = []

print("-" * 50)

for dataset in datasets:
    train_dataset, test_dataset = dataset.split_train_test(test_size=TEST_SIZE, random_state=RANDOM_STATE)

    HIDDEN_LAYER_SIZE = 2 * train_dataset.n_features
    ORTHOGONALITY_PENALTY_WEIGHT = 1 / (4 * train_dataset.n_features)

    neural_networks: List[NeuralNetwork] = [
        BackpropagationNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            learning_rate=0.01,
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
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            population_size=PSO_POPULATION_SIZE,
            max_iterations=PSO_MAX_ITERATIONS,
            w=PSO_W,
            c1=PSO_C1,
            c2=PSO_C2,
            lower_bound=PSO_LOWER_BOUND,
            upper_bound=PSO_UPPER_BOUND,
            test_size=PSO_TEST_SIZE,
            random_state=RANDOM_STATE,
        ),
        OrthogonalElmPsoNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=HIDDEN_LAYER_SIZE,
            population_size=PSO_POPULATION_SIZE,
            max_iterations=PSO_MAX_ITERATIONS,
            w=PSO_W,
            c1=PSO_C1,
            c2=PSO_C2,
            lower_bound=PSO_LOWER_BOUND,
            upper_bound=PSO_UPPER_BOUND,
            ortogonality_penalty_weight=ORTHOGONALITY_PENALTY_WEIGHT,
            test_size=PSO_TEST_SIZE,
            random_state=RANDOM_STATE,
        ),
    ]

    for neural_network in neural_networks:
        print(f"Training {neural_network.name} on {dataset.name} Dataset...")
        print()

        neural_network.train()

    analysis_list.append(Analysis(neural_networks, test_dataset, "output"))

for analysis in analysis_list:
    analysis.plot_confusion_matrices()
    analysis.plot_fitness_convergence()

    print(f"\n{analysis.dataset.name} - Accuracy\n")
    print(analysis.accuracy_table())
    print()
    print(f"\n{analysis.dataset.name} - Precision, Recall, F1-score")
    print(analysis.metrics_table())
