from typing import List, Optional, Tuple
from src.neural_networks.neural_network import NeuralNetwork
from src.datasets.dataset import Dataset

class Runner:
    def __init__(self, neural_network: NeuralNetwork, test_dataset: Dataset, run_times: int):
        self._neural_network = neural_network
        self._test_dataset = test_dataset
        self._run_times = run_times

    def run(self) -> Tuple[List[NeuralNetwork], NeuralNetwork]:
        original_random_state = self._neural_network.random_state
        neural_networks: List[NeuralNetwork] = []
        best_neural_network: Optional[NeuralNetwork] = None
        best_accuracy = -1.0

        print(f"Running {self._neural_network.name} on {self._test_dataset.name} ({self._run_times} times)...")

        for i in range(self._run_times):
            print(f"Run {i + 1}/{self._run_times}...")
            new_random_state = original_random_state + i if original_random_state is not None else None

            neural_network = self._neural_network if i == 0 else self._neural_network.copy(new_random_state)
            neural_network.train()
            neural_networks.append(neural_network)

            accuracy = neural_network.accuracy(self._test_dataset)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_neural_network = neural_network

        print()

        return neural_networks, best_neural_network
