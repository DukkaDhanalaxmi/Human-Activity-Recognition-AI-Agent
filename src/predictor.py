import pickle
import pandas as pd


class ActivityPredictor:

    def __init__(self):

        with open("models/activity_model.pkl", "rb") as file:
            self.model = pickle.load(file)

        with open("models/label_encoder.pkl", "rb") as file:
            self.encoder = pickle.load(file)

    def predict(self, data):

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        prediction = self.model.predict(data)[0]

        activity = self.encoder.inverse_transform(
            [prediction]
        )[0]

        probability = self.model.predict_proba(data)[0]

        confidence = max(probability)

        return {
            "activity": activity,
            "confidence": float(confidence)
        }