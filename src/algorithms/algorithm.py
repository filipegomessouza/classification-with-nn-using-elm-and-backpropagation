from abc import abstractmethod, ABC
from typing import Tuple
import numpy as np

class Algorithm(ABC):
    @abstractmethod
    def run(self) -> Tuple[np.ndarray, float]:
        pass

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def fitness(self, individual: np.ndarray) -> float:
        pass
