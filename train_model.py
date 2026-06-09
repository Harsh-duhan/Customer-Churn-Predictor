from churn_model import DATA_PATH, MODEL_PATH, build_model_bundle, save_model_bundle


def main():
    bundle = build_model_bundle(DATA_PATH)
    save_model_bundle(bundle, MODEL_PATH)
    metrics = bundle["metrics"]
    print(f"Model saved to {MODEL_PATH}")
    print(f"Features: {len(bundle['feature_columns'])}")
    print(f"Accuracy: {metrics['accuracy']}")
    print(f"ROC AUC: {metrics['roc_auc']}")


if __name__ == "__main__":
    main()
