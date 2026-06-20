from abc import abstractmethod, ABC
import numpy as np
from src.datasets.dataset import Dataset

class NeuralNetwork(ABC):
    @abstractmethod
    def train(self, dataset: Dataset) -> None:
        pass

    @abstractmethod
    def predict(self, dataset: Dataset) -> np.ndarray:
        pass

    @abstractmethod
    def accuracy(self, dataset: Dataset) -> float:
        pass

    @abstractmethod
    def copy(self) -> 'NeuralNetwork':
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass
