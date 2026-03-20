import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
from aif360.datasets import StandardDataset
from aif360.metrics import ClassificationMetric
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_NAME = "adult"
SENSITIVE_ATTRIBUTE = "sex"
PRIVILEGED_GROUPS = [{SENSITIVE_ATTRIBUTE: 1}]
UNPRIVILEGED_GROUPS = [{SENSITIVE_ATTRIBUTE: 0}]
FAVORABLE_LABEL = 1.0

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]


def load_and_preprocess_data() -> StandardDataset:
    data = pd.read_csv(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        header=None,
        names=ADULT_COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )
    data = data.dropna().copy()

    data[SENSITIVE_ATTRIBUTE] = data[SENSITIVE_ATTRIBUTE].apply(
        lambda x: 1 if str(x).strip() == "Male" else 0
    )
    data["income"] = data["income"].apply(
        lambda x: 1 if str(x).strip() == ">50K" else 0
    )

    X = data.drop(columns=["income"])
    y = data["income"]

    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    X_processed = preprocessor.fit_transform(X)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    cat_feature_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
        categorical_features
    )
    all_feature_names = numerical_features + list(cat_feature_names)

    X_processed_df = pd.DataFrame(X_processed, columns=all_feature_names)

    final_df = X_processed_df.copy()
    final_df[SENSITIVE_ATTRIBUTE] = data[SENSITIVE_ATTRIBUTE].values
    final_df["income"] = y.values

    return StandardDataset(
        df=final_df,
        label_name="income",
        favorable_classes=[FAVORABLE_LABEL],
        protected_attribute_names=[SENSITIVE_ATTRIBUTE],
        privileged_classes=[[1]],
    )


def partition_data(
    aif_dataset: StandardDataset,
    num_clients: int = 2,
) -> Tuple[List[StandardDataset], StandardDataset]:
    data_df = aif_dataset.convert_to_dataframe()[0]

    train_df, test_df = train_test_split(
        data_df,
        test_size=0.2,
        random_state=42,
        stratify=data_df["income"],
    )

    splits = np.array_split(
        train_df.sample(frac=1, random_state=42),
        num_clients,
    )

    client_datasets = [
        StandardDataset(
            df=df,
            label_name="income",
            favorable_classes=[FAVORABLE_LABEL],
            protected_attribute_names=[SENSITIVE_ATTRIBUTE],
            privileged_classes=[[1]],
        )
        for df in splits
    ]

    aif_test = StandardDataset(
        df=test_df,
        label_name="income",
        favorable_classes=[FAVORABLE_LABEL],
        protected_attribute_names=[SENSITIVE_ATTRIBUTE],
        privileged_classes=[[1]],
    )

    return client_datasets, aif_test


def get_fairness_metrics(
    aif_dataset: StandardDataset,
    y_pred: np.ndarray,
):
    aif_pred = aif_dataset.copy()
    aif_pred.labels = y_pred.reshape(-1, 1)

    accuracy = accuracy_score(aif_dataset.labels.ravel(), y_pred)

    metric = ClassificationMetric(
        aif_dataset,
        aif_pred,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )

    eod = metric.equal_opportunity_difference()
    return accuracy, eod


def get_model(num_features: int) -> LogisticRegression:
    model = LogisticRegression(
        solver="liblinear",
        random_state=42,
    )

    X_dummy = np.random.rand(10, num_features)
    y_dummy = np.random.randint(0, 2, 10)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_dummy, y_dummy)

    return model