"""
Exercise 1: Loan Approval Prediction using Gaussian Naive Bayes.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler


class LoanApprovalClassifier:
    """
    Handles feature engineering, scaling, and GaussianNB classification
    for loan_approval.csv.
    """

    def __init__(self, csv_path: str = "loan_approval.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.scaler = StandardScaler()
        self.model = GaussianNB(priors=[0.3, 0.7])
        self.X_train = self.X_test = self.y_train = self.y_test = None

    def preprocess(self) -> None:
        """Create profit and totaldependent columns, then drop the source columns."""
        self.df["profit"] = (
            self.df["Monthly_Income"]
            - self.df["Monthly_Debt"]
            - self.df["Monthly_Rent"]
        )
        self.df = self.df.drop(columns=["Monthly_Income", "Monthly_Debt"])

        self.df["totaldependent"] = (
            self.df["Children"] + self.df["Other_Dependents"]
        )
        self.df = self.df.drop(columns=["Children", "Other_Dependents"])

    def train_and_evaluate(self) -> None:
        """Split data (30% test), scale features, train GaussianNB, and evaluate."""
        target_col = "Loan_Approved" if "Loan_Approved" in self.df.columns else "Loan Approved"

        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.30, random_state=42
        )

        X_train_scaled = self.scaler.fit_transform(self.X_train)
        X_test_scaled = self.scaler.transform(self.X_test)

        self.model.fit(X_train_scaled, self.y_train)

        y_pred = self.model.predict(X_test_scaled)
        acc = accuracy_score(self.y_test, y_pred)

        print("\n=== Exercise 1: Loan Approval (GaussianNB, priors=[0.3, 0.7]) ===")
        print(f"Remaining columns: {list(self.df.columns)}")
        print(f"Test Accuracy: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred))

        if acc >= 0.80:
            quality = "good"
        elif acc >= 0.65:
            quality = "moderate (acceptable, could be improved)"
        else:
            quality = "poor"
        print(f"Interpretation: The GaussianNB model performance is {quality} (accuracy = {acc:.2%}).")


if __name__ == "__main__":
    classifier = LoanApprovalClassifier("../loan_approval.csv")
    classifier.preprocess()
    classifier.train_and_evaluate()
