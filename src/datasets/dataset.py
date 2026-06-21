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

    def normalize(self) -> 'Dataset':
        normalized_data = StandardScaler().fit_transform(self.data)

        return Dataset(normalized_data, self.name, self.class_names, self.target)

    def split_train_test(self, test_size: float, random_state: Optional[int] = None) -> Tuple['Dataset', 'Dataset']:
        X_train, X_test, y_train, y_test = train_test_split(
            self.data,
            self.target,
            test_size=test_size,
            random_state=random_state
        )

        train_dataset = Dataset(X_train, f"{self.name}_train", self.class_names, y_train)
        test_dataset = Dataset(X_test, f"{self.name}_test", self.class_names, y_test)

        return train_dataset, test_dataset

    def recommended_population_size(self) -> int:
        return 10 * self.n_features * self.number_of_groups
