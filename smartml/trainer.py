# smartml/trainer.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


class AutoTrainer:
    def __init__(self):
        self.model = None
        self.results = {}

    def fit(self, df, target):
        # Split data
        X = df.drop(columns=[target])
        y = df[target]

        # Encode categorical columns automatically
        X = pd.get_dummies(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        self.results = {
            "train_shape": X_train.shape,
            "test_shape": X_test.shape,
            "accuracy": acc,
        }

        print(f"✅ Training completed — Accuracy: {acc:.2f}")

        self.X_test = X_test
        self.y_test = y_test

    def evaluate(self):
        if not self.model:
            raise ValueError("Model not trained yet.")
        y_pred = self.model.predict(self.X_test)
        return classification_report(self.y_test, y_pred)

    def export_model(self, filename):
        if not self.model:
            raise ValueError("No trained model to export.")
        joblib.dump(self.model, filename)
        print(f"✅ Model exported successfully to {filename}")
