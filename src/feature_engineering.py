import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier


def remove_constant_features(X_train, X_test):
    keep = X_train.columns[X_train.nunique(dropna=False) > 1].tolist()
    return X_train[keep].copy(), X_test[keep].copy(), keep


def select_tree_features(X_train, y_train, X_test, max_features=30, random_state=42):
    model = ExtraTreesClassifier(n_estimators=150, random_state=random_state, n_jobs=-1, class_weight="balanced")
    model.fit(X_train, y_train)
    order = np.argsort(model.feature_importances_)[::-1]
    chosen = X_train.columns[order[:min(max_features, X_train.shape[1])]].tolist()
    return X_train[chosen].copy(), X_test[chosen].copy(), chosen, model.feature_importances_
