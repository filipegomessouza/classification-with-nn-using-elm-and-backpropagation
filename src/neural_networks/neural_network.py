from abc import abstractmethod, ABC
from sklearn.metrics import classification_report
import numpy as np
from src.datasets.dataset import Dataset

class NeuralNetwork(ABC):
    @abstractmethod
    def train(self) -> None:
        pass

    @abstractmethod
    def predict(self, dataset: Dataset) -> np.ndarray:
        pass

    @abstractmethod
    def accuracy(self, dataset: Dataset) -> float:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def classification_report(self, dataset: Dataset) -> str:
        y_true = dataset.target
        y_pred = self.predict(dataset)

        return classification_report(y_true, y_pred)
