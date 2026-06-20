from typing import List
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
from src.neural_networks.backpropagation_neural_network import BackpropagationNeuralNetwork

HIDDEN_LAYER_SIZE = 300
LEARNING_RATE = 0.05
MAX_ITERATIONS = 300
TEST_SIZE = 0.2
RANDOM_STATE = 42

datasets: List[Dataset] = [
    Dataset.from_bunch(load_wine(), "Wine"), 
    Dataset.from_bunch(load_breast_cancer(), "Breast Cancer"),
]

for dataset in datasets:
    print(f"Dataset: {dataset}")
    train_dataset, test_dataset = dataset.split_train_test(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"Train dataset: {train_dataset} size: {train_dataset.size()}")
    print(f"Test dataset: {test_dataset} size: {test_dataset.size()}")

    backpropagation_neural_network = BackpropagationNeuralNetwork(HIDDEN_LAYER_SIZE, LEARNING_RATE, MAX_ITERATIONS, RANDOM_STATE)
    backpropagation_neural_network.train(train_dataset)

    train_accuracy = backpropagation_neural_network.accuracy(train_dataset)
    test_accuracy = backpropagation_neural_network.accuracy(test_dataset)

    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("-" * 15)
