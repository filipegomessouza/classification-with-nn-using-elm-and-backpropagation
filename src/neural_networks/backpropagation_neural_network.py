from typing import List, Optional
import numpy as np
from src.neural_networks.neural_network import NeuralNetwork
from sklearn.neural_network import MLPClassifier
from src.datasets.dataset import Dataset

class BackpropagationNeuralNetwork(NeuralNetwork):
    def __init__(self, train_dataset: Dataset, hidden_layer_size: int, learning_rate: float, max_iterations: int, random_state: Optional[int] = None):
        self._model: Optional[MLPClassifier] = None
        self._hidden_layer_size = hidden_layer_size
        self._learning_rate = learning_rate
        self._max_iterations = max_iterations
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

        self._model.fit(self._train_dataset.data, self._train_dataset.target)

    def predict(self, dataset: Dataset) -> np.ndarray:
        return self._model.predict(dataset.data)

    def accuracy(self, dataset: Dataset) -> float:
        return self._model.score(dataset.data, dataset.target)

    @property
    def name(self) -> str:
        return "Backpropagation Neural Network"

    def training_history(self) -> List[float]:
        return self._model.loss_curve_ if self._model is not None else []
