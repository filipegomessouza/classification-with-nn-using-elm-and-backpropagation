import os
from typing import List, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets.dataset import Dataset
from src.neural_networks.neural_network import NeuralNetwork


class Analysis:
    def __init__(self, neural_networks: List[NeuralNetwork], dataset: Dataset, output_dir: str):
        self._neural_networks = neural_networks
        self._dataset = dataset
        self._output_dir = output_dir

        self._reports: Dict[str, dict] = {
            neural_network.name:
            neural_network.classification_report(dataset) for neural_network in neural_networks
        }

        os.makedirs(output_dir, exist_ok=True)

    def _save(self, fig: plt.Figure, name: str) -> None:
        path = os.path.join(self._output_dir, f"{self._dataset.name}_{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_confusion_matrices(self) -> None:
        n = len(self._neural_networks)
        class_names = self._dataset.class_names
        cols = min(n, 2)
        rows = n // cols + (1 if n % cols != 0 else 0)
        fig, axes = plt.subplots(rows, cols, figsize=(10, 4 * rows))
        axes = np.array(axes).flatten()

        for ax in axes[n:]:
            ax.axis("off")

        for ax, neural_network in zip(axes, self._neural_networks):
            cm = np.array(self._reports[neural_network.name]["confusion_matrix"])
            im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
            fig.colorbar(im, ax=ax)
            ax.set_title(neural_network.name)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ticks = np.arange(len(class_names))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(class_names, rotation=45, ha="right")
            ax.set_yticklabels(class_names)

            threshold = cm.max() / 2
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > threshold else "black"
                    )

        fig.suptitle(f"{self._dataset.name} - Confusion Matrices")
        plt.tight_layout()
        self._save(fig, "confusion_matrices")

    def metrics_table_mean(self, results: Dict[str, Dict[str, List[NeuralNetwork]]]) -> pd.DataFrame:
        dataset_results = results[self._dataset.name]
        rows = []

        for algorithm_name, neural_networks in dataset_results.items():
            reports = [neural_network.classification_report(self._dataset) for neural_network in neural_networks]

            rows.append({
                "Algorithm": algorithm_name,
                "Accuracy Mean": np.mean([report["accuracy"] for report in reports]),
                "Accuracy Std": np.std([report["accuracy"] for report in reports]),
                "Precision Mean": np.mean([report["macro avg"]["precision"] for report in reports]),
                "Recall Mean": np.mean([report["macro avg"]["recall"] for report in reports]),
                "F1 Score Mean": np.mean([report["macro avg"]["f1-score"] for report in reports]),
                "Training Time Mean (s)": np.mean([neural_network.train_time for neural_network in neural_networks]),
            })

        return pd.DataFrame(rows).set_index("Algorithm")

    def metrics_table(self) -> pd.DataFrame:
        rows = []

        for neural_network in self._neural_networks:
            report = self._reports[neural_network.name]
            macro = report["macro avg"]

            rows.append({
                "Algorithm": neural_network.name,
                "Accuracy": report["accuracy"],
                "Precision": macro["precision"],
                "Recall": macro["recall"],
                "F1 Score": macro["f1-score"],
                "Training Time (s)": neural_network.train_time,
            })

        return pd.DataFrame(rows).set_index("Algorithm")

    def plot_fitness_convergence(self) -> None:
        histories = {
            neural_network.name: neural_network.training_history()
            for neural_network in self._neural_networks
            if neural_network.training_history()
        }

        if not histories:
            return

        fig, ax = plt.subplots(figsize=(8, 5))

        for name, history in histories.items():
            ax.plot(history, label=name)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Fitness")
        ax.set_title(f"{self._dataset.name} — Fitness Convergence")
        ax.legend()
        plt.tight_layout()
        self._save(fig, "fitness_convergence")

    @property
    def dataset(self) -> Dataset:
        return self._dataset
