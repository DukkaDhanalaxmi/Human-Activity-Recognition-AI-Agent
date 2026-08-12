from pathlib import Path
import joblib
import pandas as pd


class HumanActivityAgent:

    def __init__(self):

        BASE_DIR = Path(__file__).resolve().parents[1]
        MODEL_DIR = BASE_DIR / "models"

        model_path = MODEL_DIR / "activity_model.pkl"
        encoder_path = MODEL_DIR / "label_encoder.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if not encoder_path.exists():
            raise FileNotFoundError(
                f"Label encoder not found: {encoder_path}"
            )

        self.model = joblib.load(model_path)
        self.encoder = joblib.load(encoder_path)

    def predict_batch(self, data):

        """
        Predict all rows at once.
        This is much faster than predicting row-by-row.
        """

        df = data.copy()

        # Remove target column if uploaded test data contains it
        if "Activity" in df.columns:
            df = df.drop(columns=["Activity"])

        # Use the exact feature order from training
        if hasattr(self.model, "feature_names_in_"):

            expected_columns = list(
                self.model.feature_names_in_
            )

            missing_columns = [
                col for col in expected_columns
                if col not in df.columns
            ]

            if missing_columns:

                raise ValueError(
                    f"Missing {len(missing_columns)} "
                    f"required feature columns."
                )

            df = df[expected_columns]

        # Prediction for ALL rows at once
        predictions = self.model.predict(df)

        # Probability/confidence
        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(df)

            confidence = probabilities.max(axis=1) * 100

        else:

            confidence = [None] * len(predictions)

        # Convert numbers back to activity names
        activities = self.encoder.inverse_transform(
            predictions
        )

        results = pd.DataFrame({

            "Activity": activities,

            "Confidence": confidence

        })

        return results

    def analyze(self, row):

        """
        Keep this method for individual prediction.
        """

        df = pd.DataFrame([row])

        result = self.predict_batch(df)

        return {
            "activity": result.iloc[0]["Activity"],
            "confidence": result.iloc[0]["Confidence"]
        }