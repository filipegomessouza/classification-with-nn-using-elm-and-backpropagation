from typing import Tuple
from src.algorithms.algorithm import Algorithm
from sko.PSO import PSO
import numpy as np
from src.datasets.dataset import Dataset
from src.neural_networks.elm_neural_network import ElmNeuralNetwork

class PsoAlgorithm(Algorithm):
    def __init__(self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        elm_neural_network: ElmNeuralNetwork,
        population_size: int,
        max_iterations: int,
        w: float,
        c1: float,
        c2: float
    ) -> None:
        self._train_dataset = train_dataset
        self._test_dataset = test_dataset
        self._elm_neural_network = elm_neural_network
        self._n_groups = train_dataset.data.shape[0]
        self._n_features = train_dataset.data.shape[1]
        self._population_size = population_size
        self._max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2

    def name(self) -> str:
        return "PSO"

    def run(self) -> Tuple[np.ndarray, float]:
        self._elm_neural_network.set_train_dataset(self._train_dataset)

        pso = PSO(
            func=self.fitness,
            n_dim=(self._n_features + 1) * self._elm_neural_network.hidden_layer_size, # flattened weights and bias
            pop=self._population_size,
            max_iter=self._max_iterations,
            lb=0,
            ub=1,
            w=self.w,
            c1=self.c1,
            c2=self.c2,
        )

        pso.run()

        return pso.gbest_x, pso.gbest_y[0]
    
    def fitness(self, individual: np.ndarray) -> float:
        self._elm_neural_network.set_input_weights_and_bias(individual)
        self._elm_neural_network.train()

        return self._elm_neural_network.accuracy(self._test_dataset)
