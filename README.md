# ECX Market Segmentation System

## 📊 Overview
A machine learning system for segmenting Ethiopian Commodity Exchange (ECX) markets using Principal Component Analysis (PCA) and K-Means clustering. This system identifies distinct market states based on price, volume, seasonality, and commodity characteristics to support data-driven decision-making.

## 🎯 Features
- **Data Preprocessing**: Cleans and normalizes ECX daily trade bulletins
- **PCA Dimensionality Reduction**: Reduces feature space while retaining 90% variance
- **K-Means Clustering**: Identifies 3 distinct market segments
- **Cluster Profiling**: Generates statistical summaries and business insights
- **Real-time Prediction**: Classifies new market observations into segments
- **Interactive Interface**: Command-line prediction system for stakeholders

## 🚀 Quick Start

### 1. Installation
```bash
# Clone repository
git clone 
cd ecx-market-segmentation

# Install dependencies
pip install -r requirements.txt
# Train the clustering model with ECX data
python train_model_fixed.py
# Run interactive prediction system
python predict_interactive.py
# Run  business classifier 
python ecx_business_classifier.py
# Run the cluster using real data
python ecx_market_clustering_real.py --data ecx_data_fully_cleaned.csv
# Run the analyzer
python analyze_clusters.py