from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
from aif360.algorithms.preprocessing import Reweighing
from aif360.datasets import StandardDataset
from sklearn.metrics import log_loss

from utils import (
    PRIVILEGED_GROUPS,
    UNPRIVILEGED_GROUPS,
    get_fairness_metrics,
    get_model,
)


class FairClient(fl.client.NumPyClient):
    def __init__(
        self,
        client_id: int,
        local_dataset: StandardDataset,
        global_test_dataset: StandardDataset,
        use_reweighing: bool,
    ):
        self.client_id = client_id
        self.local_dataset = local_dataset
        self.global_test_dataset = global_test_dataset
        self.use_reweighing = use_reweighing

        # ✅ FIX: pass num_features correctly
        num_features = self.local_dataset.features.shape[1]
        print(f"[DEBUG] Client {client_id} initialized with {num_features} features")

        self.model = get_model(num_features)

        # Test data
        self.X_test = self.global_test_dataset.features
        self.y_test = self.global_test_dataset.labels.ravel()

    def get_parameters(self, config: Dict):
        return [self.model.coef_, self.model.intercept_]

    def set_parameters(self, parameters: List[np.ndarray]):
        self.model.coef_ = parameters[0]
        self.model.intercept_ = parameters[1]

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict,
    ) -> Tuple[List[np.ndarray], int, Dict]:

        self.set_parameters(parameters)

        local_train_dataset = self.local_dataset

        if self.use_reweighing:
            rw = Reweighing(
                unprivileged_groups=UNPRIVILEGED_GROUPS,
                privileged_groups=PRIVILEGED_GROUPS,
            )
            local_train_dataset = rw.fit_transform(local_train_dataset)

            X_train = local_train_dataset.features
            y_train = local_train_dataset.labels.ravel()
            sample_weight = local_train_dataset.instance_weights

            self.model.fit(X_train, y_train, sample_weight=sample_weight)

            print(f"Client {self.client_id}: ✅ Trained with Reweighing")

        else:
            X_train = local_train_dataset.features
            y_train = local_train_dataset.labels.ravel()

            self.model.fit(X_train, y_train)

            print(f"Client {self.client_id}: ✅ Trained without mitigation")

        num_examples = len(X_train)

        return self.get_parameters({}), num_examples, {}

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict,
    ):
        self.set_parameters(parameters)

        y_prob = self.model.predict_proba(self.X_test)[:, 1]
        loss = log_loss(self.y_test, y_prob)

        y_pred = self.model.predict(self.X_test)

        accuracy, eod = get_fairness_metrics(
            self.global_test_dataset,
            y_pred,
        )

        num_examples = len(self.X_test)

        return loss, num_examples, {
            "accuracy": float(accuracy),
            "eod": float(eod),
        }


def create_client(
    cid: int,
    local_dataset: StandardDataset,
    global_test_dataset: StandardDataset,
    use_reweighing: bool,
) -> fl.client.Client:

    return FairClient(
        client_id=cid,
        local_dataset=local_dataset,
        global_test_dataset=global_test_dataset,
        use_reweighing=use_reweighing,
    ).to_client()