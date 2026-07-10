from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.neural_networks.elm_pso_neural_network import ElmPsoNeuralNetwork
from src.datasets.dataset import Dataset

class OrthogonalElmPsoNeuralNetwork(ElmPsoNeuralNetwork):
    def __init__(self,
        train_dataset: Dataset,
        internal_train_dataset: Dataset,
        internal_validation_dataset: Dataset,
        hidden_layer_size: int,
        population_size: int,
        max_iterations: int,
        w: float,
        c1: float,
        c2: float,
        lower_bound: float,
        upper_bound: float,
        orthogonality_penalty_weight: float,
        random_state: Optional[int] = None,
    ) -> None:
        super().__init__(
            train_dataset=train_dataset,
            internal_train_dataset=internal_train_dataset,
            internal_validation_dataset=internal_validation_dataset,
            hidden_layer_size=hidden_layer_size,
            population_size=population_size,
            max_iterations=max_iterations,
            w=w,
            c1=c1,
            c2=c2,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            random_state=random_state,
        )

        self._orthogonality_penalty_weight = orthogonality_penalty_weight
        self._identity_matrix = np.eye(hidden_layer_size)

    def fitness(self, individual: np.ndarray) -> float:
        self._elm_neural_network.set_input_weights_and_bias(individual)
        self._elm_neural_network.train()

        return -self._elm_neural_network.accuracy(self._internal_validation_dataset) + self._orthogonality_penalty()

    def _orthogonality_penalty(self) -> float:
        P = self._get_orthogonal_matrix()

        return np.linalg.norm(P - self._identity_matrix, 'fro') * self._orthogonality_penalty_weight

    def plot_orthogonal_matrix_heatmap(self, output_file: str) -> None:
        P = self._get_orthogonal_matrix()
        deviation = np.abs(P - self._identity_matrix)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(deviation, cmap="Blues", vmin=0, xticklabels=False, yticklabels=False, ax=ax, cbar_kws={"label": "|WT x W - I|"})
        ax.set_title(f"{self._train_dataset.name} - WT x W Heatmap (lighter = closer to identity)")

        fig.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _get_orthogonal_matrix(self) -> np.ndarray:
        W = self._elm_neural_network.input_weights

        return W.T @ W

    @property
    def name(self) -> str:
        return "Orthogonal ELM+PSO"

    def copy(self, random_state: Optional[int] = None) -> 'OrthogonalElmPsoNeuralNetwork':
        return OrthogonalElmPsoNeuralNetwork(
            train_dataset=self._train_dataset,
            internal_train_dataset=self._internal_train_dataset,
            internal_validation_dataset=self._internal_validation_dataset,
            hidden_layer_size=self._hidden_layer_size,
            population_size=self._population_size,
            max_iterations=self._max_iterations,
            w=self.w,
            c1=self.c1,
            c2=self.c2,
            lower_bound=self._lower_bound,
            upper_bound=self._upper_bound,
            orthogonality_penalty_weight=self._orthogonality_penalty_weight,
            random_state=random_state,
        )
