from abc import abstractmethod, ABC

class NeuralNetwork(ABC):
    @abstractmethod
    def train(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    @abstractmethod
    def accuracy(self, X, y):
        pass
