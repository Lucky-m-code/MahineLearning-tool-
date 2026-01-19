import argparse
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

FERESULA_KG = 17.0
QUINTAL_KG = 100.0


def _normalize_unit_to_kg(unit: str) -> float:
    if not isinstance(unit, str):
        return np.nan
    u = unit.strip().lower()
    if "feres" in u:   # Feresula
        return FERESULA_KG
    if "quint" in u:   # Quintal
        return QUINTAL_KG
    return np.nan


def prepare_real_ecx_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts either model-ready ECX market observations OR raw extracted trades,
    and returns a model-ready DataFrame with (at minimum):
      Categorical: commodity, grade, region, warehouse, season
      Numeric: month, volume_kg, price_etb_per_kg, price_volatility_4w
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # grade mapping
    if "grade" not in df.columns and "symbol" in df.columns:
        df["grade"] = df["symbol"].astype(str)

    # required categoricals
    for col in ["commodity", "grade", "warehouse"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'. Found: {list(df.columns)}")

    if "region" not in df.columns:
        df["region"] = "Unknown"

    # month
    if "month" not in df.columns:
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["month"] = df["date"].dt.month
        else:
            raise ValueError("Missing 'month' and no 'date' column to derive it.")

    # season
    if "season" not in df.columns:
        def _season_from_month(m):
            try:
                m = int(m)
            except Exception:
                return "Unknown"
            if m in [10, 11, 12, 1]:
                return "Harvest"
            if m in [2, 3, 4, 5]:
                return "Lean"
            return "Transition"
        df["season"] = df["month"].apply(_season_from_month)

    have_model_ready = ("price_etb_per_kg" in df.columns) and ("volume_kg" in df.columns)

    # raw -> model-ready conversion
    if not have_model_ready:
        # find close price column
        price_col = None
        for cand in ["close_price", "close", "Close", "CLOSE"]:
            if cand in df.columns:
                price_col = cand
                break
        if price_col is None:
            raise ValueError("Raw ECX data must include a close price column (e.g., 'close_price').")

        # find volume column
        vol_col = None
        for cand in ["volume", "Volume", "VOL"]:
            if cand in df.columns:
                vol_col = cand
                break
        if vol_col is None:
            raise ValueError("Raw ECX data must include a volume column (e.g., 'volume').")

        if "unit" not in df.columns:
            raise ValueError("Raw ECX data must include 'unit' (Feresula/Quintal) for kg conversion.")

        df["unit_to_kg"] = df["unit"].apply(_normalize_unit_to_kg)

        df["volume_kg"] = pd.to_numeric(df[vol_col], errors="coerce") * df["unit_to_kg"]
        df["price_etb_per_kg"] = pd.to_numeric(df[price_col], errors="coerce") / df["unit_to_kg"]

    # rolling volatility
    if "price_volatility_4w" not in df.columns:
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.sort_values(["commodity", "grade", "warehouse", "date"])
            df["price_volatility_4w"] = (
                df.groupby(["commodity", "grade", "warehouse"])["price_etb_per_kg"]
                  .transform(lambda s: s.rolling(window=10, min_periods=3).std())
            )
        else:
            df["price_volatility_4w"] = np.nan

    df["price_volatility_4w"] = df["price_volatility_4w"].fillna(0.0)

    # numeric coercion + drop incomplete
    df["month"] = pd.to_numeric(df["month"], errors="coerce")
    df["volume_kg"] = pd.to_numeric(df["volume_kg"], errors="coerce")
    df["price_etb_per_kg"] = pd.to_numeric(df["price_etb_per_kg"], errors="coerce")
    df = df.dropna(subset=["month", "volume_kg", "price_etb_per_kg"])

    # string coercion
    for c in ["commodity", "grade", "region", "warehouse", "season"]:
        df[c] = df[c].fillna("Unknown").astype(str)

    return df


class ECXMarketClusteringModel:
    """
    Pure ML clustering model for ECX market segmentation.
    Uses PCA for dimensionality reduction and K-Means for clustering.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.pipeline = None
        self.kmeans = None
        self.X_pca = None
        self.cluster_metrics = {}

        self.CATEGORICAL_COLS = ["commodity", "grade", "region", "warehouse", "season"]
        self.NUMERIC_COLS = ["month", "volume_kg", "price_etb_per_kg", "price_volatility_4w"]

    def load_data(self, data_path: str):
        print(f"📂 Loading data from: {data_path}")
        raw = pd.read_csv(data_path)
        df = prepare_real_ecx_dataframe(raw)

        cat_cols = [c for c in self.CATEGORICAL_COLS if c in df.columns]
        num_cols = [c for c in self.NUMERIC_COLS if c in df.columns]

        if len(cat_cols) < 2:
            raise ValueError(f"Not enough categorical columns found. Found: {cat_cols}")
        if len(num_cols) < 2:
            raise ValueError(f"Not enough numeric columns found. Found: {num_cols}")

        print(f"✅ Prepared {df.shape[0]} records, {df.shape[1]} columns")
        print(f"📊 Categorical: {cat_cols}")
        print(f"📊 Numeric: {num_cols}")
        return df, cat_cols, num_cols

    def build_clustering_pipeline(self, cat_cols, num_cols):
        print("\n🔧 Building preprocessing + PCA pipeline...")
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols),
                ("num", StandardScaler(), num_cols),
            ]
        )
        return Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("pca", PCA(n_components=0.90, random_state=self.random_state)),
        ])

    def optimize_cluster_count(self, X_pca, k_min=2, k_max=10):
        print("\n🎯 Optimizing number of clusters...")
        k_values = list(range(k_min, k_max + 1))
        results = {
            "k_values": k_values,
            "silhouette": [],
            "davies_bouldin": [],
            "calinski_harabasz": [],
            "inertia": [],
        }

        for k in k_values:
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            labels = km.fit_predict(X_pca)

            results["silhouette"].append(silhouette_score(X_pca, labels))
            results["davies_bouldin"].append(davies_bouldin_score(X_pca, labels))
            results["calinski_harabasz"].append(calinski_harabasz_score(X_pca, labels))
            results["inertia"].append(km.inertia_)

        self._plot_cluster_metrics(results)

        optimal_k = k_values[int(np.argmax(results["silhouette"]))]
        print(f"\n📌 Selected K (max silhouette): {optimal_k} (score={max(results['silhouette']):.3f})")
        return optimal_k, results

    def _plot_cluster_metrics(self, results):
        k = results["k_values"]
        fig = plt.figure(figsize=(12, 10))

        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(k, results["silhouette"], marker="o")
        ax1.set_title("Silhouette Score (higher is better)")
        ax1.set_xlabel("K")
        ax1.set_ylabel("Score")
        ax1.grid(True, alpha=0.3)

        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(k, results["davies_bouldin"], marker="o")
        ax2.set_title("Davies–Bouldin (lower is better)")
        ax2.set_xlabel("K")
        ax2.set_ylabel("Index")
        ax2.grid(True, alpha=0.3)

        ax3 = plt.subplot(2, 2, 3)
        ax3.plot(k, results["calinski_harabasz"], marker="o")
        ax3.set_title("Calinski–Harabasz (higher is better)")
        ax3.set_xlabel("K")
        ax3.set_ylabel("Index")
        ax3.grid(True, alpha=0.3)

        ax4 = plt.subplot(2, 2, 4)
        ax4.plot(k, results["inertia"], marker="o")
        ax4.set_title("Inertia / Elbow (lower is better)")
        ax4.set_xlabel("K")
        ax4.set_ylabel("Inertia")
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("cluster_optimization_metrics.png", dpi=150)
        try:
            plt.show()
        except Exception:
            pass
        plt.close(fig)
        print("✅ Saved plot: cluster_optimization_metrics.png")

    def train(self, data_path: str, k_min=2, k_max=10):
        print("=" * 60)
        print("🤖 TRAINING: ECX MARKET SEGMENTATION (REAL DATA)")
        print("=" * 60)

        df, cat_cols, num_cols = self.load_data(data_path)

        self.pipeline = self.build_clustering_pipeline(cat_cols, num_cols)
        self.X_pca = self.pipeline.fit_transform(df)

        n_components = self.pipeline.named_steps["pca"].n_components_
        variance_explained = float(self.pipeline.named_steps["pca"].explained_variance_ratio_.sum())

        print("\n✅ PCA Summary:")
        print(f"   • PCA components kept: {n_components}")
        print(f"   • Total explained variance: {variance_explained:.4f}")

        optimal_k, _ = self.optimize_cluster_count(self.X_pca, k_min=k_min, k_max=k_max)

        print(f"\n🎯 Fitting final KMeans (K={optimal_k})...")
        self.kmeans = KMeans(n_clusters=optimal_k, n_init=15, random_state=self.random_state)
        df["cluster"] = self.kmeans.fit_predict(self.X_pca)

        self.cluster_metrics = {
            "n_clusters": int(optimal_k),
            "silhouette": float(silhouette_score(self.X_pca, df["cluster"])),
            "davies_bouldin": float(davies_bouldin_score(self.X_pca, df["cluster"])),
            "calinski_harabasz": float(calinski_harabasz_score(self.X_pca, df["cluster"])),
            "inertia": float(self.kmeans.inertia_),
            "pca_components": int(n_components),
            "variance_explained": float(variance_explained),
        }

        self._display_training_results(df, num_cols)
        return df

    def _display_training_results(self, df, numeric_cols):
        print("\n" + "=" * 60)
        print("📈 RESULTS")
        print("=" * 60)

        print("\n📊 Internal Validation Metrics:")
        for k, v in self.cluster_metrics.items():
            if isinstance(v, float):
                print(f"   • {k}: {v:.4f}")
            else:
                print(f"   • {k}: {v}")

        print("\n📦 Cluster Counts:")
        counts = df["cluster"].value_counts().sort_index()
        for cid, cnt in counts.items():
            pct = 100.0 * cnt / len(df)
            print(f"   • Cluster {cid}: {cnt} rows ({pct:.1f}%)")

        print("\n🧾 Quick Cluster Characteristics:")
        for cid in sorted(df["cluster"].unique()):
            sub = df[df["cluster"] == cid]
            top_commodity = sub["commodity"].mode().iloc[0]
            top_wh = sub["warehouse"].mode().iloc[0]
            top_season = sub["season"].mode().iloc[0]
            print(f"\n   🔷 Cluster {cid} ({len(sub)} rows)")
            print(f"      Most common commodity: {top_commodity}")
            print(f"      Most common warehouse: {top_wh}")
            print(f"      Most common season: {top_season}")
            for col in numeric_cols:
                print(f"      Avg {col}: {sub[col].mean():.4f}")

    def analyze_cluster_profiles(self, df):
        numeric_cols = [c for c in self.NUMERIC_COLS if c in df.columns]
        cat_cols = [c for c in self.CATEGORICAL_COLS if c in df.columns]

        numeric_summary = (
            df.groupby("cluster")[numeric_cols].mean().round(4)
            if numeric_cols else pd.DataFrame()
        )
        cat_modes = {
            c: df.groupby("cluster")[c].agg(lambda s: s.value_counts().index[0])
            for c in cat_cols
        }

        profile = pd.concat([numeric_summary, pd.DataFrame(cat_modes)], axis=1).reset_index()
        return profile

    def predict_new_observation(self, obs: dict):
        """
        Predict (assign) the cluster for ONE new ECX observation (unseen row).
        Returns: (cluster_id, distances_to_centroids)
        """
        if self.pipeline is None or self.kmeans is None:
            raise ValueError("Model not trained. Train or load the model first.")

        new_df = pd.DataFrame([obs])
        new_df = prepare_real_ecx_dataframe(new_df)

        X_new_pca = self.pipeline.transform(new_df)
        cluster_id = int(self.kmeans.predict(X_new_pca)[0])
        distances = self.kmeans.transform(X_new_pca)[0].tolist()
        return cluster_id, distances

    def save_model(self, filename="ecx_clustering_model.joblib"):
        if self.pipeline is None or self.kmeans is None:
            raise ValueError("Train the model before saving.")

        payload = {
            "pipeline": self.pipeline,
            "kmeans": self.kmeans,
            "cluster_metrics": self.cluster_metrics,
            "categorical_cols": self.CATEGORICAL_COLS,
            "numeric_cols": self.NUMERIC_COLS,
        }
        joblib.dump(payload, filename)
        print(f"✅ Saved model: {filename}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to ECX CSV (model-ready or raw).")
    parser.add_argument("--out", default="ecx_clustered_output.csv", help="Where to save clustered CSV.")
    parser.add_argument("--profile_out", default="ecx_cluster_profiles.csv", help="Where to save profile table CSV.")
    parser.add_argument("--kmin", type=int, default=2)
    parser.add_argument("--kmax", type=int, default=10)
    parser.add_argument("--save_model", default="ecx_clustering_model.joblib")
    parser.add_argument("--demo", action="store_true", help="Run a demo prediction on a sample observation.")
    args = parser.parse_args()

    model = ECXMarketClusteringModel(random_state=42)
    clustered = model.train(args.data, k_min=args.kmin, k_max=args.kmax)

    clustered.to_csv(args.out, index=False)
    print(f"✅ Saved clustered dataset: {args.out}")

    profile = model.analyze_cluster_profiles(clustered)
    profile.to_csv(args.profile_out, index=False)
    print(f"✅ Saved cluster profile table: {args.profile_out}")

    model.save_model(args.save_model)

    with open("cluster_metrics.json", "w") as f:
        json.dump(model.cluster_metrics, f, indent=2)
    print("✅ Saved metrics: cluster_metrics.json")

    if args.demo:
        print("\n" + "-" * 60)
        print("🔮 DEMO: Predict cluster for a new (unseen) ECX observation")
        print("-" * 60)

        coffee_farmer = {
            "commodity": "Coffee",
            "grade": "G2",
            "region": "Oromia",
            "warehouse": "Addis Ababa",
            "season": "Harvest",
            "month": 8,
            "volume_kg": 800,
            "price_etb_per_kg": 95,
            "price_volatility_4w": 2.3
        }

        cluster, distances = model.predict_new_observation(coffee_farmer)
        print("Input:", coffee_farmer)
        print("Predicted cluster:", cluster)
        print("Distances to centroids:", distances)


if __name__ == "__main__":
    main()
