from typing import List
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
from src.neural_networks.neural_network import NeuralNetwork
from src.neural_networks.backpropagation_neural_network import BackpropagationNeuralNetwork
from src.neural_networks.elm_neural_network import ElmNeuralNetwork

HIDDEN_LAYER_SIZE = 600
LEARNING_RATE = 0.05
MAX_ITERATIONS = 300
TEST_SIZE = 0.2
RANDOM_STATE = 42

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine"), 
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer"),
]

neural_networks: List[NeuralNetwork] = [
    BackpropagationNeuralNetwork(HIDDEN_LAYER_SIZE, LEARNING_RATE, MAX_ITERATIONS, RANDOM_STATE),
    ElmNeuralNetwork(HIDDEN_LAYER_SIZE, RANDOM_STATE),
]

for i, dataset in enumerate(datasets):
    train_dataset, test_dataset = dataset.split_train_test(test_size=TEST_SIZE, random_state=RANDOM_STATE)

    for neural_network in neural_networks:
        print(f'Running {dataset.name} in {neural_network.name}...')
        print()

        if i > 0:
            neural_network = neural_network.copy()

        neural_network.train(train_dataset)

        train_accuracy = neural_network.accuracy(train_dataset)
        test_accuracy = neural_network.accuracy(test_dataset)

        print(f"Train accuracy: {train_accuracy:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print("-" * 50)
