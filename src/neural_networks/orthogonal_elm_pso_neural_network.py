from typing import List, Optional
import numpy as np
from src.neural_networks.elm_pso_neural_network import ElmPsoNeuralNetwork
from src.datasets.dataset import Dataset

class OrthogonalElmPsoNeuralNetwork(ElmPsoNeuralNetwork):
    def __init__(self,
        train_dataset: Dataset,
        hidden_layer_size: int,
        population_size: int,
        max_iterations: int,
        w: float,
        c1: float,
        c2: float,
        lower_bound: float,
        upper_bound: float,
        ortogonality_penalty_weight: float,
        test_size: float,
        random_state: Optional[int] = None,
    ) -> None:
        super().__init__(
            train_dataset=train_dataset,
            hidden_layer_size=hidden_layer_size,
            population_size=population_size,
            max_iterations=max_iterations,
            w=w,
            c1=c1,
            c2=c2,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            test_size=test_size,
            random_state=random_state,
        )

        self._ortogonality_penalty_weight = ortogonality_penalty_weight
        self._accuracy_evals: List[float] = []

        if hidden_layer_size <= train_dataset.n_features:
            self._identity_matrix = np.eye(hidden_layer_size)
        else:
            self._identity_matrix = np.eye(train_dataset.n_features)

    def fitness(self, individual: np.ndarray) -> float:
        self._elm_neural_network.set_input_weights_and_bias(individual)
        self._elm_neural_network.train()

        accuracy = self._elm_neural_network.accuracy(self._internal_test_dataset)
        self._accuracy_evals.append(accuracy)

        return -accuracy + self._orthogonality_penalty()

    def _orthogonality_penalty(self) -> float:
        W = self._elm_neural_network.input_weights
        n = self._identity_matrix.shape[0]

        if self._hidden_layer_size <= self._internal_train_dataset.n_features:
            P = W.T @ W
        else:
            P = W @ W.T

        diff = P - self._identity_matrix
        trace = np.trace(P)

        return np.linalg.norm(diff, 'fro') * self._ortogonality_penalty_weight * n / trace

    def accuracy_history(self) -> List[float]:
        if not self._accuracy_evals:
            return []

        n = self._population_size
        best, result = 0.0, []

        for i in range(0, len(self._accuracy_evals), n):
            best = max(best, max(self._accuracy_evals[i:i + n]))
            result.append(best)

        return result

    @property
    def name(self) -> str:
        return "Orthogonal ELM+PSO Neural Network"
