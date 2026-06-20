from typing import Optional
import numpy as np
from src.neural_networks.neural_network import NeuralNetwork
from sklearn.neural_network import MLPClassifier
from src.datasets.dataset import Dataset
from sklearn.preprocessing import StandardScaler

class BackpropagationNeuralNetwork(NeuralNetwork):
    def __init__(self, train_dataset: Dataset, hidden_layer_size: int, learning_rate: float, max_iterations: int, random_state: Optional[int] = None):
        self._model: Optional[MLPClassifier] = None
        self._hidden_layer_size = hidden_layer_size
        self._learning_rate = learning_rate
        self._max_iterations = max_iterations
        self._scaler = StandardScaler()
        self._random_state = random_state
        self._train_dataset = train_dataset

    def train(self) -> None:
        self._model = MLPClassifier(
            hidden_layer_sizes=(self._hidden_layer_size,),
            solver='sgd',
            learning_rate_init=self._learning_rate,
            learning_rate='constant',
            max_iter=self._max_iterations,
            activation='logistic',
            batch_size=self._train_dataset.size(),
            random_state=self._random_state
        )

        scaled_data = self._scaler.fit_transform(self._train_dataset.data)
        self._model.fit(scaled_data, self._train_dataset.target)

    def predict(self, dataset: Dataset) -> np.ndarray:
        scaled_data = self._scaler.transform(dataset.data)

        return self._model.predict(scaled_data)

    def accuracy(self, dataset: Dataset) -> float:
        scaled_data = self._scaler.transform(dataset.data)

        return self._model.score(scaled_data, dataset.target)
    
    def copy(self) -> 'BackpropagationNeuralNetwork':
        return BackpropagationNeuralNetwork(
            train_dataset=self._train_dataset,
            hidden_layer_size=self._hidden_layer_size,
            learning_rate=self._learning_rate,
            max_iterations=self._max_iterations,
            random_state=self._random_state
        )

    @property
    def name(self) -> str:
        return "Backpropagation Neural Network"
