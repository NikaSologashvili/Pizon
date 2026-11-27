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
