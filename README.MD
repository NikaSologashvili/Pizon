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


//////////////////////////////////////////////////////////////////////////////////////////////////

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
////////////////////////////////////////////////////////////////////////////////////////////////////////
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
///////////////////////////////////////////////////////////////////////////////////////////////////////////
"""
Exercise 4: Sales Prediction using Correlation Analysis, StandardScaler, PCA(3), and LinearRegression.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PLOTS_DIR = Path("../plots")


class SalesPredictionRegressor:
    """
    Analyzes feature correlations (> 0.7), reduces features to 3 PCA components
    after scaling, and fits a LinearRegression model to predict Revenue_USD.
    """

    def __init__(self, csv_path: str = "Sales_Prediction.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=3)
        self.model = LinearRegression()

    def analyze_correlation(self) -> None:
        """Compute correlation matrix, find pairs > 0.7, and save heatmap."""
        PLOTS_DIR.mkdir(exist_ok=True)
        corr_matrix = self.df.corr(numeric_only=True)

        high_corr_pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    high_corr_pairs.append((cols[i], cols[j], corr_val))

        print("\n=== Exercise 4: Sales Prediction (Correlation + PCA + LinearRegression) ===")
        print(f"Number of column pairs with |correlation| > 0.7: {len(high_corr_pairs)}")
        for col1, col2, val in high_corr_pairs:
            print(f"  - {col1} & {col2}: {val:.4f}")

        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Sales Prediction - Correlation Matrix")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "sales_correlation_matrix.png", dpi=150)
        plt.show()
        plt.close()

    def train_and_evaluate(self) -> None:
        """Scale features, apply PCA(n_components=3), train LinearRegression, and evaluate."""
        X = self.df.drop(columns=["Revenue_USD"])
        y = self.df["Revenue_USD"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_test_pca = self.pca.transform(X_test_scaled)

        self.model.fit(X_train_pca, y_train)
        r2_score = self.model.score(X_test_pca, y_test)
        explained_var = self.pca.explained_variance_ratio_.sum()

        print(f"PCA (3 components) total explained variance: {explained_var:.2%}")
        print(f"LinearRegression Test R^2 Score: {r2_score:.4f}")

        if r2_score >= 0.85:
            quality = "very good"
        elif r2_score >= 0.65:
            quality = "moderate"
        else:
            quality = "weak"
        print(f"Interpretation: The PCA + LinearRegression model is {quality} (R^2 = {r2_score:.4f}).")


if __name__ == "__main__":
    regressor = SalesPredictionRegressor("../Sales_Prediction.csv")
    regressor.analyze_correlation()
    regressor.train_and_evaluate()
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
"""
Exercise 5: Customer Segmentation using Scatter Chart, KMeans Clustering, and Centroids.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans


PLOTS_DIR = Path("../plots")


class CustomerSegmentationKMeans:
    """
    Segments customers by Annual Income and Spending Score using KMeans,
    adds 'cluster' column to original DataFrame, counts cluster sizes,
    and plots clusters with centroids.
    """

    def __init__(self, csv_path: str = "customer_segmentation.csv") -> None:
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.features = self.df[["Annual Income", "Spending Score"]]
        self.kmeans = None

    def plot_initial_scatter(self) -> None:
        """Plot raw scatter chart to visually determine the number of clusters."""
        PLOTS_DIR.mkdir(exist_ok=True)
        plt.figure(figsize=(7, 5))
        plt.scatter(
            self.df["Annual Income"],
            self.df["Spending Score"],
            c="steelblue",
            alpha=0.7,
            edgecolors="k",
        )
        plt.xlabel("Annual Income")
        plt.ylabel("Spending Score")
        plt.title("Customer Distribution (Determine Number of Clusters)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "customer_scatter_initial.png", dpi=150)
        plt.show()
        plt.close()

    def apply_kmeans(self, n_clusters: int = 5) -> None:
        """Fit KMeans, add 'cluster' column, print value_counts(), and plot with centroids."""
        PLOTS_DIR.mkdir(exist_ok=True)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(self.features)

        self.df["cluster"] = clusters
        centroids = self.kmeans.cluster_centers_

        print("\n=== Exercise 5: Customer Segmentation (KMeans) ===")
        print(f"Chosen number of clusters (from scatter chart): {n_clusters}")
        print("Number of customers in each cluster (.value_counts()):")
        print(self.df["cluster"].value_counts().sort_index())

        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            self.df["Annual Income"],
            self.df["Spending Score"],
            c=self.df["cluster"],
            cmap="viridis",
            alpha=0.75,
            edgecolors="k",
            label="Customers",
        )
        plt.scatter(
            centroids[:, 0],
            centroids[:, 1],
            c="red",
            marker="X",
            s=220,
            edgecolors="black",
            label="Centroids",
        )
        plt.xlabel("Annual Income")
        plt.ylabel("Spending Score")
        plt.title(f"Customer Segmentation (KMeans, k={n_clusters}) with Centroids")
        plt.colorbar(scatter, label="Cluster")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "customer_clusters_centroids.png", dpi=150)
        plt.show()
        plt.close()


if __name__ == "__main__":
    segmenter = CustomerSegmentationKMeans("../customer_segmentation.csv")
    segmenter.plot_initial_scatter()
    segmenter.apply_kmeans(n_clusters=5)
