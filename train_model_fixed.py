# train_model_fixed.py
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

class ECXClusteringModel:
    def __init__(self):
        self.pipeline = None
        self.kmeans = None
        self.categorical_cols = None
        self.numeric_cols = None
        self.X_pca = None
        
    def load_and_prepare_data(self, data_path):
        """Load and prepare the data."""
        print(f"📂 Loading data from: {data_path}")
        df = pd.read_csv(data_path)
        
        # Identify column types
        categorical_cols = ['commodity', 'grade', 'warehouse', 'region', 'season']
        numeric_cols = ['month', 'volume_kg', 'price_etb_per_kg', 'price_volatility_4w']
        
        # Keep only columns that exist
        categorical_cols = [col for col in categorical_cols if col in df.columns]
        numeric_cols = [col for col in numeric_cols if col in df.columns]
        
        self.categorical_cols = categorical_cols
        self.numeric_cols = numeric_cols
        
        print(f"✅ Prepared {len(df)} records")
        print(f"📊 Categorical: {categorical_cols}")
        print(f"📊 Numeric: {numeric_cols}")
        
        return df
    
    def build_clustering_pipeline(self, categorical_cols, numeric_cols):
        """Build preprocessing and clustering pipeline."""
        print("\n🔧 Building preprocessing + PCA pipeline...")
        
        # Preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
            ]
        )
        
        # Full pipeline with PCA
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('pca', PCA(n_components=0.9, random_state=42))  # Keep 90% variance
        ])
        
        return pipeline
    
    def find_optimal_clusters(self, X_pca, k_min=2, k_max=10):
        """Find optimal number of clusters using multiple metrics."""
        print(f"\n🎯 Finding optimal clusters (K={k_min} to {k_max})...")
        
        results = {}
        for k in range(k_min, k_max + 1):
            print(f"  Testing K={k}...", end='\r')
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_pca)
            
            # Calculate metrics
            silhouette = silhouette_score(X_pca, labels)
            davies_bouldin = davies_bouldin_score(X_pca, labels)
            calinski_harabasz = calinski_harabasz_score(X_pca, labels)
            inertia = kmeans.inertia_
            
            results[k] = {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski_harabasz': calinski_harabasz,
                'inertia': inertia,
                'kmeans': kmeans,
                'labels': labels
            }
        
        print(f"\n✅ Tested K={k_min} to {k_max}")
        
        # Find best K based on silhouette score
        best_k = max(results.keys(), key=lambda k: results[k]['silhouette'])
        print(f"📊 Best K based on silhouette score: {best_k}")
        
        return best_k, results
    
    def plot_metrics(self, results, save_path='training_metrics.png'):
        """Plot clustering metrics and save to file."""
        try:
            k_values = list(results.keys())
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle('Clustering Metrics', fontsize=14, fontweight='bold')
            
            # Plot metrics
            metrics = [
                ('silhouette', 'Silhouette Score', 'Higher is better', 'blue', axes[0, 0]),
                ('davies_bouldin', 'Davies-Bouldin Index', 'Lower is better', 'red', axes[0, 1]),
                ('calinski_harabasz', 'Calinski-Harabasz Index', 'Higher is better', 'green', axes[1, 0]),
                ('inertia', 'Inertia', 'Lower is better', 'purple', axes[1, 1])
            ]
            
            for metric_name, title, desc, color, ax in metrics:
                scores = [results[k][metric_name] for k in k_values]
                ax.plot(k_values, scores, f'{color}o-', linewidth=2, markersize=6)
                ax.set_xlabel('Number of Clusters (K)')
                ax.set_ylabel(title)
                ax.set_title(f'{title}\n{desc}')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=120, bbox_inches='tight')
            print(f"✅ Saved metrics plot: {save_path}")
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Could not create plot: {e}")
    
    def train(self, data_path, k_min=2, k_max=8):
        """Main training function."""
        # Load data
        df = self.load_and_prepare_data(data_path)
        
        # Build pipeline
        self.pipeline = self.build_clustering_pipeline(self.categorical_cols, self.numeric_cols)
        
        # Transform data
        X_processed = self.pipeline.fit_transform(df)
        print(f"✅ PCA Summary:")
        print(f"   • Components kept: {X_processed.shape[1]}")
        print(f"   • Original features: {self.pipeline.named_steps['preprocessor'].transformers_[0][2] + self.pipeline.named_steps['preprocessor'].transformers_[1][2]}")
        
        self.X_pca = X_processed
        
        # Find optimal clusters
        optimal_k, results = self.find_optimal_clusters(X_processed, k_min, k_max)
        
        # Plot metrics
        self.plot_metrics(results)
        
        # Train final model with optimal K
        print(f"\n🏗️  Training final model with K={optimal_k}...")
        self.kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
        self.kmeans.fit(X_processed)
        
        # Calculate final metrics
        labels = self.kmeans.labels_
        silhouette = silhouette_score(X_processed, labels)
        davies_bouldin = davies_bouldin_score(X_processed, labels)
        calinski_harabasz = calinski_harabasz_score(X_processed, labels)
        
        print(f"\n✅ Model trained successfully!")
        print(f"📊 Final metrics:")
        print(f"   • Silhouette score: {silhouette:.4f}")
        print(f"   • Davies-Bouldin index: {davies_bouldin:.4f}")
        print(f"   • Calinski-Harabasz index: {calinski_harabasz:.0f}")
        
        # Save model
        model_data = {
            'kmeans': self.kmeans,
            'pipeline': self.pipeline,
            'categorical_cols': self.categorical_cols,
            'numeric_cols': self.numeric_cols,
            'cluster_metrics': {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski_harabasz': calinski_harabasz
            },
            'metrics_history': results
        }
        
        joblib.dump(model_data, 'ecx_clustering_model.joblib')
        print(f"💾 Model saved: ecx_clustering_model.joblib")
        
        # Add cluster labels to data and save
        df['cluster'] = labels
        df.to_csv('ecx_data_with_clusters.csv', index=False)
        print(f"💾 Clustered data saved: ecx_data_with_clusters.csv")
        
        return df

def main():
    """Main function."""
    print("="*60)
    print("🤖 TRAINING ECX CLUSTERING MODEL")
    print("="*60)
    
    # Create model and train
    model = ECXClusteringModel()
    clustered_data = model.train('ecx_data_fully_cleaned.csv', k_min=2, k_max=6)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print("\n📁 Output files created:")
    print("   1. ecx_clustering_model.joblib - Trained model")
    print("   2. ecx_data_with_clusters.csv - Data with cluster labels")
    print("   3. training_metrics.png - Cluster metrics plot")
    
    # Show cluster distribution
    if clustered_data is not None:
        print(f"\n📊 Cluster distribution:")
        for cluster_id in sorted(clustered_data['cluster'].unique()):
            count = (clustered_data['cluster'] == cluster_id).sum()
            percentage = (count / len(clustered_data)) * 100
            print(f"   • Cluster {cluster_id}: {count} records ({percentage:.1f}%)")

if __name__ == "__main__":
    main()