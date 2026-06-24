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

RANDOM_STATE = None

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine").normalize(),
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer").normalize(),
]

analysis_list: List[Analysis] = []

print("-" * 50)

for dataset in datasets:
    train_dataset, test_dataset = dataset.split_train_test(test_size=0.2, random_state=RANDOM_STATE)

    neural_networks: List[NeuralNetwork] = [
        BackpropagationNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=600,
            learning_rate=0.01,
            max_iterations=600,
            random_state=RANDOM_STATE,
        ),
        # ElmNeuralNetwork(
        #     train_dataset=train_dataset,
        #     hidden_layer_size=200,
        #     random_state=RANDOM_STATE,
        # ),
        # ElmPsoNeuralNetwork(
        #     train_dataset=train_dataset,
        #     test_dataset=test_dataset,
        #     hidden_layer_size=200,
        #     population_size=10,
        #     max_iterations=200,
        #     w=0.729,
        #     c1=2.0,
        #     c2=2.0,
        #     lower_bound=-1,
        #     upper_bound=1,
        #     random_state=RANDOM_STATE,
        # ),
        # OrthogonalElmPsoNeuralNetwork(
        #     train_dataset=train_dataset,
        #     test_dataset=test_dataset,
        #     hidden_layer_size=200,
        #     population_size=10,
        #     max_iterations=200,
        #     w=0.729,
        #     c1=2.0,
        #     c2=2.0,
        #     lower_bound=-1,
        #     upper_bound=1,
        #     ortogonality_penalty_weight=0.05,
        #     random_state=RANDOM_STATE,
        # ),
    ]

    for neural_network in neural_networks:
        print(f'Running {dataset.name} Dataset in {neural_network.name}...')
        print()

        neural_network.train()

    analysis_list.append(Analysis(neural_networks, test_dataset, "output"))

for analysis in analysis_list:
    analysis.plot_confusion_matrices()
    analysis.plot_convergence()

    print(f"\n{analysis.dataset.name} — Accuracy")
    print(analysis.accuracy_table())
    print()
    print(f"\n{analysis.dataset.name} — Precision / Recall / F1-score")
    print(analysis.metrics_table())
