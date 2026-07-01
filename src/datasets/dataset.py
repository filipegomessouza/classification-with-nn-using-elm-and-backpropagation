from typing import List, Optional, Tuple
import numpy as np
from sklearn.utils import Bunch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class Dataset:
    def __init__(self, data: np.ndarray, name: str, class_names: List[str], target: np.ndarray):
        self.data = data
        self.name = name
        self.class_names = class_names
        self.target = target
        self.number_of_groups = len(class_names)
        self.n_features: int = data.shape[1]

    @classmethod
    def from_bunch(cls, bunch: Bunch, name: str) -> 'Dataset':
        return cls(bunch.data, name, bunch.target_names, bunch.target)

    def __str__(self):
        return f"Dataset(name={self.name}, number_of_groups={self.number_of_groups})"

    def size(self) -> int:
        return self.data.shape[0]

    @staticmethod
    def normalize(train_dataset: 'Dataset', test_dataset: 'Dataset') -> Tuple['Dataset', 'Dataset']:
        scaler = StandardScaler().fit(train_dataset.data)
        normalized_train_data = scaler.transform(train_dataset.data)
        normalized_test_data = scaler.transform(test_dataset.data)

        normalized_train_dataset = Dataset(normalized_train_data, train_dataset.name, train_dataset.class_names, train_dataset.target)
        normalized_test_dataset = Dataset(normalized_test_data, test_dataset.name, test_dataset.class_names, test_dataset.target)

        return normalized_train_dataset, normalized_test_dataset

    def split_train_test(self, test_size: float, random_state: Optional[int] = None) -> Tuple['Dataset', 'Dataset']:
        X_train, X_test, y_train, y_test = train_test_split(
            self.data,
            self.target,
            test_size=test_size,
            random_state=random_state,
            stratify=self.target,
        )

        train_dataset = Dataset(X_train, self.name, self.class_names, y_train)
        test_dataset = Dataset(X_test, self.name, self.class_names, y_test)

        return train_dataset, test_dataset
