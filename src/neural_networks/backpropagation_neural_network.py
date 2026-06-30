from typing import List, Optional
import numpy as np
from src.neural_networks.neural_network import NeuralNetwork
from sklearn.neural_network import MLPClassifier
from src.datasets.dataset import Dataset
import time

class BackpropagationNeuralNetwork(NeuralNetwork):
    def __init__(self, train_dataset: Dataset, hidden_layer_size: int, learning_rate: float, max_iterations: int, random_state: Optional[int] = None):
        self._model: Optional[MLPClassifier] = None
        self._hidden_layer_size = hidden_layer_size
        self._learning_rate = learning_rate
        self._max_iterations = max_iterations
        self._random_state = random_state
        self._train_dataset = train_dataset
        self._training_time: Optional[float] = None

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

        started_at = time.time()
        self._model.fit(self._train_dataset.data, self._train_dataset.target)
        self._training_time = time.time() - started_at

    def predict(self, dataset: Dataset) -> np.ndarray:
        return self._model.predict(dataset.data)

    def accuracy(self, dataset: Dataset) -> float:
        return self._model.score(dataset.data, dataset.target)

    @property
    def name(self) -> str:
        return "Backpropagation"

    def training_history(self) -> List[float]:
        return self._model.loss_curve_ if self._model is not None else []

    def copy(self, random_state: Optional[int] = None) -> 'BackpropagationNeuralNetwork':
        return BackpropagationNeuralNetwork(
            train_dataset=self._train_dataset,
            hidden_layer_size=self._hidden_layer_size,
            learning_rate=self._learning_rate,
            max_iterations=self._max_iterations,
            random_state=random_state,
        )
