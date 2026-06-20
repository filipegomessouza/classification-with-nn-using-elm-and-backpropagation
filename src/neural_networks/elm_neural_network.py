from typing import Optional
from src.neural_networks.neural_network import NeuralNetwork
from src.datasets.dataset import Dataset
import numpy as np
from sklearn.preprocessing import StandardScaler

class ElmNeuralNetwork(NeuralNetwork):
    def __init__(self, hidden_layer_size: int, random_state: Optional[int] = None):
        self._hidden_layer_size = hidden_layer_size
        self._input_weights: Optional[np.ndarray] = None
        self._input_bias: Optional[np.ndarray] = None
        self._output_weights: Optional[np.ndarray] = None
        self._random_state = random_state
        self._scaler = StandardScaler()

        if random_state is not None:
            np.random.seed(random_state)

    def _activation_function(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def train(self, dataset: Dataset) -> None:
        self._input_weights = np.random.rand(dataset.n_features, self._hidden_layer_size)
        self._input_bias = np.random.rand(1, self._hidden_layer_size)

        scaled_data = self._scaler.fit_transform(dataset.data)
        hidden_layer_output = self._hidden_output(scaled_data)

        one_hot_target = np.eye(dataset.number_of_groups)[dataset.target]
        self._output_weights = np.linalg.pinv(hidden_layer_output).dot(one_hot_target)

    def predict(self, dataset: Dataset) -> np.ndarray:
        scaled_data = self._scaler.transform(dataset.data)
        hidden_layer_output = self._hidden_output(scaled_data)

        return np.argmax(np.dot(hidden_layer_output, self._output_weights), axis=1)

    def _hidden_output(self, X: np.ndarray) -> np.ndarray:
        return self._activation_function(np.dot(X, self._input_weights) + self._input_bias)

    def accuracy(self, dataset: Dataset) -> float:
        predicted_labels = self.predict(dataset)

        return np.mean(predicted_labels == dataset.target)
    
    def copy(self) -> 'ElmNeuralNetwork':
        return ElmNeuralNetwork(
            hidden_layer_size=self._hidden_layer_size,
            random_state=self._random_state
        )

    @property
    def name(self) -> str:
        return "ELM Neural Network"
