from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
import joblib
import os

def train_model():
    data = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    mlflow.set_experiment("iris-classification")
    for n in [50, 100, 200]:
        with mlflow.start_run():
            model = RandomForestClassifier(n_estimators=100)
            model.fit(X_train, y_train)

            acc = model.score(X_test, y_test)

            mlflow.log_param("n_estimators", 100)
            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(model, "model")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.joblib")

    print("Model trained. Accuracy:", acc)


if __name__ == "__main__":
    train_model()