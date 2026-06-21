from typing import Tuple, Optional
from src.neural_networks.neural_network import NeuralNetwork
from sko.PSO import PSO
import numpy as np
from src.datasets.dataset import Dataset
from src.neural_networks.elm_neural_network import ElmNeuralNetwork

class ElmPsoNeuralNetwork(NeuralNetwork):
    def __init__(self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        hidden_layer_size: int,
        population_size: int,
        max_iterations: int,
        w: float,
        c1: float,
        c2: float,
        upper_bound: float,
        lower_bound: float,
        random_state: Optional[int] = None,
    ) -> None:
        self._train_dataset = train_dataset
        self._test_dataset = test_dataset
        self._hidden_layer_size = hidden_layer_size
        self._n_groups = train_dataset.data.shape[0]
        self._n_features = train_dataset.data.shape[1]
        self._population_size = population_size
        self._max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self._lower_bound = lower_bound
        self._upper_bound = upper_bound
        self._random_state = random_state
        self._elm_neural_network = ElmNeuralNetwork(train_dataset, hidden_layer_size)

    def train(self) -> Tuple[np.ndarray, float]:
        if self._random_state is not None:
            np.random.seed(self._random_state)

        pso = PSO(
            func=self.fitness,
            n_dim=(self._n_features + 1) * self._elm_neural_network.hidden_layer_size, # flattened weights and bias
            pop=self._population_size,
            max_iter=self._max_iterations,
            lb=self._lower_bound,
            ub=self._upper_bound,
            w=self.w,
            c1=self.c1,
            c2=self.c2,
        )

        pso.run()
        self._elm_neural_network.set_input_weights_and_bias(pso.gbest_x)
        self._elm_neural_network.train()

    def predict(self, dataset: Dataset) -> np.ndarray:
        return self._elm_neural_network.predict(dataset)

    def accuracy(self, dataset: Dataset) -> float:
        return self._elm_neural_network.accuracy(dataset)

    def fitness(self, individual: np.ndarray) -> float:
        self._elm_neural_network.set_input_weights_and_bias(individual)
        self._elm_neural_network.train()

        return -self._elm_neural_network.accuracy(self._test_dataset)

    @property
    def name(self) -> str:
        return "ELM+PSO Neural Network"
