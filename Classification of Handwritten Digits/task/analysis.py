import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tensorflow import keras
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import Normalizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def fit_predict_eval(model, features_train, features_test, target_train, target_test):
    model.fit(features_train, target_train)
    predictions = model.predict(features_test)
    return accuracy_score(target_test, predictions)


(x_full_train, y_full_train), (_, _) = keras.datasets.mnist.load_data()

x = x_full_train[:6000]
y = y_full_train[:6000]

x = x.reshape(x.shape[0], x.shape[1] * x.shape[2])

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=40
)

normalizer = Normalizer()
x_train_norm = normalizer.fit_transform(x_train)
x_test_norm = normalizer.transform(x_test)

knn_params = {
    "n_neighbors": [3, 4],
    "weights": ["uniform", "distance"],
    "algorithm": ["auto", "brute"]
}

rf_params = {
    "n_estimators": [300, 500],
    "max_features": ["sqrt", "log2"],
    "class_weight": ["balanced", "balanced_subsample"],
    "criterion": ["gini", "entropy"],
    "bootstrap": [True, False]
}

knn_grid = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=knn_params,
    scoring="accuracy",
    n_jobs=-1
)

rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=40),
    param_grid=rf_params,
    scoring="accuracy",
    n_jobs=-1
)

knn_grid.fit(x_train_norm, y_train)
rf_grid.fit(x_train, y_train)

knn_best = knn_grid.best_estimator_
rf_best = rf_grid.best_estimator_

knn_score = fit_predict_eval(
    model=knn_best,
    features_train=x_train_norm,
    features_test=x_test_norm,
    target_train=y_train,
    target_test=y_test
)

rf_score = fit_predict_eval(
    model=rf_best,
    features_train=x_train,
    features_test=x_test,
    target_train=y_train,
    target_test=y_test
)

print("K-nearest neighbours algorithm")
print(f"best estimator: {knn_best}")
print(f"accuracy: {knn_score}\n")

print("Random forest algorithm")
print(f"best estimator: {rf_best}")
print(f"accuracy: {rf_score}")