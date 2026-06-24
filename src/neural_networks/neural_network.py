from typing import List, Dict
from abc import abstractmethod, ABC
from sklearn.metrics import classification_report, confusion_matrix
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

    @abstractmethod
    def training_history(self) -> List[float]:
        pass

    @abstractmethod
    def accuracy_history(self) -> List[float]:
        pass

    def classification_report(self, dataset: Dataset) -> Dict[str, Dict[str, float]|float]:
        y_true = dataset.target
        y_pred = self.predict(dataset)

        results = classification_report(y_true, y_pred, output_dict=True)
        results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

        return results
