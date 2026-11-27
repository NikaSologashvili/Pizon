"""
Exercise 2: Customer Churn Prediction using DecisionTreeClassifier & ROC Curve.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


PLOTS_DIR = Path("../plots")


class CustomerChurnClassifier:
    """
    Combines service issue columns, trains a DecisionTreeClassifier,
    plots the ROC curve, and evaluates churn prediction quality.
    """

    def __init__(self, csv_path: str = "customer_churn.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.model = DecisionTreeClassifier(max_depth=5, random_state=42)
        self.X_train = self.X_test = self.y_train = self.y_test = None

    def preprocess(self) -> None:
        """Combine Returned_Orders, Late_Deliveries, Support_Tickets into Service_Issues."""
        self.df["Service_Issues"] = (
            self.df["Returned_Orders"]
            + self.df["Late_Deliveries"]
            + self.df["Support_Tickets"]
        )
        self.df = self.df.drop(
            columns=["Returned_Orders", "Late_Deliveries", "Support_Tickets"]
        )

    def train_and_evaluate(self) -> None:
        """Split data (20% test), train DecisionTree, plot ROC curve, and print scores."""
        PLOTS_DIR.mkdir(exist_ok=True)

        X = self.df.drop(columns=["Churn"])
        y = self.df["Churn"]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        self.model.fit(self.X_train, self.y_train)

        test_score = self.model.score(self.X_test, self.y_test)
        y_probs = self.model.predict_proba(self.X_test)[:, 1]
        roc_auc = roc_auc_score(self.y_test, y_probs)
        fpr, tpr, _ = roc_curve(self.y_test, y_probs)

        print("\n=== Exercise 2: Customer Churn (DecisionTreeClassifier) ===")
        print(f"Remaining columns: {list(self.df.columns)}")
        print(f"Test Accuracy Score: {test_score:.4f}")
        print(f"ROC AUC Score: {roc_auc:.4f}")

        if roc_auc >= 0.80:
            quality = "well"
        elif roc_auc >= 0.70:
            quality = "moderately well"
        else:
            quality = "poorly"
        print(
            f"Interpretation: The model predicts customer churn {quality} "
            f"(Test Accuracy = {test_score:.2%}, ROC-AUC = {roc_auc:.2f})."
        )

        plt.figure(figsize=(7, 5))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Guess")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Customer Churn - ROC Curve (DecisionTreeClassifier)")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "customer_churn_roc.png", dpi=150)
        plt.show()
        plt.close()


if __name__ == "__main__":
    classifier = CustomerChurnClassifier("../customer_churn.csv")
    classifier.preprocess()
    classifier.train_and_evaluate()
