from typing import List, Optional
from src.neural_networks.neural_network import NeuralNetwork
from src.datasets.dataset import Dataset
import numpy as np
from scipy.special import expit
import time

class ElmNeuralNetwork(NeuralNetwork):
    def __init__(self, train_dataset: Dataset, hidden_layer_size: int, random_state: Optional[int] = None):
        self._hidden_layer_size = hidden_layer_size
        self._input_weights: Optional[np.ndarray] = None
        self._input_bias: Optional[np.ndarray] = None
        self._output_weights: Optional[np.ndarray] = None
        self._random_state = random_state
        self._train_dataset: Dataset = train_dataset
        self._training_time: Optional[float] = None

    def _activation_function(self, x: np.ndarray) -> np.ndarray:
        return expit(x)

    def train(self) -> None:
        if self._random_state is not None:
            np.random.seed(self._random_state)

        started_at = time.time()

        if self._input_weights is None:
            self._input_weights = np.random.rand(self._train_dataset.n_features, self._hidden_layer_size)

        if self._input_bias is None:
            self._input_bias = np.random.rand(1, self._hidden_layer_size)

        hidden_layer_output = self._hidden_output(self._train_dataset.data)

        one_hot_target = np.eye(self._train_dataset.number_of_groups)[self._train_dataset.target]
        self._output_weights = np.linalg.pinv(hidden_layer_output).dot(one_hot_target)
        self._training_time = time.time() - started_at

    def predict(self, dataset: Dataset) -> np.ndarray:
        hidden_layer_output = self._hidden_output(dataset.data)

        return np.argmax(np.dot(hidden_layer_output, self._output_weights), axis=1)

    def _hidden_output(self, X: np.ndarray) -> np.ndarray:
        return self._activation_function(np.dot(X, self._input_weights) + self._input_bias)

    def accuracy(self, dataset: Dataset) -> float:
        predicted_labels = self.predict(dataset)

        return np.mean(predicted_labels == dataset.target)

    @property
    def name(self) -> str:
        return "ELM"

    def training_history(self) -> List[float]:
        return []

    def copy(self, random_state: Optional[int] = None) -> 'ElmNeuralNetwork':
        return ElmNeuralNetwork(
            train_dataset=self._train_dataset,
            hidden_layer_size=self._hidden_layer_size,
            random_state=random_state,
        )

    @property
    def hidden_layer_size(self) -> int:
        return self._hidden_layer_size

    @property
    def input_weights(self) -> Optional[np.ndarray]:
        return self._input_weights

    def set_input_weights_and_bias(self, _input: Optional[np.ndarray] = None) -> None:
        limit = self._train_dataset.n_features * self._hidden_layer_size
        self._input_weights = _input[:limit].reshape(self._train_dataset.n_features, self._hidden_layer_size)
        self._input_bias = _input[limit:].reshape(1, self._hidden_layer_size)

    def set_train_dataset(self, train_dataset: Dataset) -> None:
        self._train_dataset = train_dataset
