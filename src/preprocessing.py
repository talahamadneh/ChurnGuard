from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import NUMERIC, ORDINAL, BINARY


def preprocessing(scale=True, k=None, extra=()):
    """Use explicit columns. Binary categories have one indicator each."""
    numbers = NUMERIC + (["customer_value"] if "customer_value" in extra else [])
    binary = BINARY + (["status"] if "status" in extra else [])
    numeric = Pipeline([
        ("median", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("mode", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", numeric, numbers),
        ("rank", SimpleImputer(strategy="most_frequent", keep_empty_features=True), ORDINAL),
        ("binary", categorical, binary),
    ], verbose_feature_names_out=False)
    selector = SelectKBest(f_classif, k=k) if k is not None else "passthrough"
    return Pipeline([("columns", columns), ("select", selector)])
