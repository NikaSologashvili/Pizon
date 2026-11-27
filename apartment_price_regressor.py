"""
Exercise 3: Apartment Price Prediction using RandomForestRegressor.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


class ApartmentPriceRegressor:
    """
    Creates Usable_Area_m2, trains a RandomForestRegressor (25% test split),
    evaluates test score, and predicts price for new apartment data.
    """

    def __init__(self, csv_path: str = "apartment_price.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.feature_cols = []

    def preprocess(self) -> None:
        """Create Usable_Area_m2 by combining Indoor_Area_m2 and Balcony_Area_m2."""
        self.df["Usable_Area_m2"] = (
            self.df["Indoor_Area_m2"] + self.df["Balcony_Area_m2"]
        )

    def train_and_predict(self) -> None:
        """Split data (25% test), train RandomForestRegressor, evaluate, and predict new data."""
        X = self.df.drop(columns=["Price_USD"])
        y = self.df["Price_USD"]
        self.feature_cols = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        self.model.fit(X_train, y_train)

        test_r2 = self.model.score(X_test, y_test)
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)

        print("\n=== Exercise 3: Apartment Price (RandomForestRegressor) ===")
        print(f"Test R^2 Score: {test_r2:.4f}")
        print(f"Test MAE: ${mae:,.2f}")

        new_apartment = pd.DataFrame([{
            "Indoor_Area_m2": 95.0,
            "Balcony_Area_m2": 15.0,
            "Rooms": 3,
            "Floor": 7,
            "Building_Age": 5,
            "Usable_Area_m2": 110.0,
        }])[self.feature_cols]

        predicted_price = self.model.predict(new_apartment)[0]
        print(f"New apartment features:\n{new_apartment.to_string(index=False)}")
        print(f"Predicted Price_USD for new data: ${predicted_price:,.2f}")


if __name__ == "__main__":
    regressor = ApartmentPriceRegressor("../apartment_price.csv")
    regressor.preprocess()
    regressor.train_and_predict()
