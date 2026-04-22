import mlflow

run_id = "7fd0c50304b94341b300f0f01e2220bf"

mlflow.register_model(
    f"runs:/{run_id}/model",
    "iris-model"
)