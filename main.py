from typing import List
from sklearn.datasets import load_wine, load_breast_cancer
from src.datasets.dataset import Dataset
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
        ElmNeuralNetwork(
            train_dataset=train_dataset,
            hidden_layer_size=200,
            random_state=RANDOM_STATE,
        ),
        ElmPsoNeuralNetwork(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            hidden_layer_size=200,
            population_size=10,
            max_iterations=200,
            w=0.729,
            c1=2.0,
            c2=2.0,
            lower_bound=-1,
            upper_bound=1,
            random_state=RANDOM_STATE,
        ),
        OrthogonalElmPsoNeuralNetwork(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            hidden_layer_size=200,
            population_size=50,
            max_iterations=200,
            w=0.729,
            c1=2.0,
            c2=2.0,
            lower_bound=-1,
            upper_bound=1,
            ortogonality_penalty_weight=0.005,
            random_state=RANDOM_STATE,
        ),
    ]

    for neural_network in neural_networks:
        print(f'Running {dataset.name} Dataset in {neural_network.name}...')
        print()

        neural_network.train()
        train_accuracy = neural_network.accuracy(train_dataset)
        test_accuracy = neural_network.accuracy(test_dataset)

        print("Classification Report (Train):")
        print(neural_network.classification_report(test_dataset))
        print(f"Train accuracy: {train_accuracy:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print("-" * 50)
