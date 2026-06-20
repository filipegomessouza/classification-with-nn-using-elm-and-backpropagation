from typing import List
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
from src.neural_networks.neural_network import NeuralNetwork
from src.neural_networks.backpropagation_neural_network import BackpropagationNeuralNetwork
from src.neural_networks.elm_neural_network import ElmNeuralNetwork
from src.algorithms.algorithm import Algorithm
from src.algorithms.pso_algorithm import PsoAlgorithm

HIDDEN_LAYER_SIZE = 600
LEARNING_RATE = 0.05
MAX_ITERATIONS_BACKPROPAGATION = 300
TEST_SIZE = 0.2
RANDOM_STATE = None

MAX_ITERATIONS_PSO = 200
W = 0.729
C1 = 2.05
C2 = 2.05

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine"), 
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer"),
]

for dataset in datasets:
    train_dataset, test_dataset = dataset.split_train_test(test_size=TEST_SIZE, random_state=RANDOM_STATE)

    elm_neural_network = ElmNeuralNetwork(train_dataset, HIDDEN_LAYER_SIZE, RANDOM_STATE)

    algorithms: List[Algorithm] = [
        PsoAlgorithm(train_dataset, test_dataset, elm_neural_network, 10, MAX_ITERATIONS_PSO, W, C1, C2)
    ]

    neural_networks: List[NeuralNetwork] = [
        BackpropagationNeuralNetwork(train_dataset, HIDDEN_LAYER_SIZE, LEARNING_RATE, MAX_ITERATIONS_BACKPROPAGATION, RANDOM_STATE),
        elm_neural_network,
    ]   

    for algorithm in algorithms:
        best_neural_network_weights_and_bias, _ = algorithm.run()
        best_neural_network = elm_neural_network.copy()
        best_neural_network.set_input_weights_and_bias(best_neural_network_weights_and_bias)
        neural_networks.append(best_neural_network)

    for neural_network in neural_networks:
        print(f'Running {dataset.name} in {neural_network.name}...')
        print()

        neural_network.train()
        train_accuracy = neural_network.accuracy(train_dataset)
        test_accuracy = neural_network.accuracy(test_dataset)

        print(f"Train accuracy: {train_accuracy:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print("-" * 50)
