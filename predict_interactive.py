# predict_interactive.py
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def load_ecx_model(model_path="ecx_clustering_model.joblib"):
    """Load the ECX clustering model."""
    print(f"🔍 Loading model from: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    try:
        model_data = joblib.load(model_path)
        print("✅ Model loaded successfully!")
        return model_data
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def predict_ecx_cluster(model_data, input_data):
    """
    Predict cluster for ECX data.
    """
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = input_data
    
    pipeline = model_data['pipeline']
    kmeans = model_data['kmeans']
    
    cat_cols = model_data.get('categorical_cols', [])
    num_cols = model_data.get('numeric_cols', [])
    all_cols = cat_cols + num_cols
    
    for col in all_cols:
        if col not in input_df.columns:
            if col in cat_cols:
                input_df[col] = "Unknown"
            else:
                input_df[col] = 0.0
    
    if all_cols:
        input_df = input_df[all_cols]
    
    try:
        X_transformed = pipeline.transform(input_df)
        cluster_pred = kmeans.predict(X_transformed)
        distances = kmeans.transform(X_transformed)
        
        min_distance = distances.min(axis=1)[0]
        confidence = 1.0 / (1.0 + min_distance)
        
        result = {
            'predicted_cluster': int(cluster_pred[0]),
            'confidence': float(confidence),
            'distance_to_center': float(min_distance),
            'all_distances': distances[0].tolist(),
            'timestamp': datetime.now().isoformat(),
            'input_features': {
                'commodity': input_df['commodity'].iloc[0] if 'commodity' in input_df.columns else 'Unknown',
                'price': input_df['price_etb_per_kg'].iloc[0] if 'price_etb_per_kg' in input_df.columns else 0.0,
                'volume': input_df['volume_kg'].iloc[0] if 'volume_kg' in input_df.columns else 0.0
            }
        }
        
        return result
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return None

def interpret_cluster(cluster_id, price, volume):
    """Provide business interpretation based on actual cluster analysis."""
    interpretations = {
        0: {  # From your analysis: 77.2%, avg price 170.9, avg volume 28421
            "name": "PREMIUM/GENERAL MARKET",
            "description": "Largest market segment with higher average prices",
            "price_range": (130, 205),  # From your analysis
            "volume_range": (5000, 128500),
            "characteristics": [
                "• 77.2% of market transactions",
                "• Average price: 170.9 ETB/kg",
                "• Average volume: 28,421 kg",
                "• Top commodity: Coffee (38%)",
                "• Peak month: November/December"
            ],
            "recommendations": [
                "✓ Target premium market buyers",
                "✓ Focus on Coffee trading",
                "✓ Optimize for November-December period"
            ]
        },
        1: {  # From your analysis: 22.3%, avg price 160.6, avg volume 25227
            "name": "DOMESTIC/MID-MARKET",
            "description": "Mid-range market with January-focused trading",
            "price_range": (125, 194),
            "volume_range": (5000, 101600),
            "characteristics": [
                "• 22.3% of market transactions",
                "• Average price: 160.6 ETB/kg",
                "• Average volume: 25,227 kg",
                "• Top commodity: Coffee (36%)",
                "• 100% January transactions"
            ],
            "recommendations": [
                "✓ Target domestic bulk buyers",
                "✓ Focus exclusively on January trading",
                "✓ Competitive pricing strategy"
            ]
        },
        2: {  # From your analysis: 0.5%, avg price 138.8, with volatility
            "name": "SPECIALIZED/VOLATILE MARKET",
            "description": "Small, specialized segment with price volatility",
            "price_range": (138, 140),
            "volume_range": (11000, 25000),
            "characteristics": [
                "• Only 0.5% of market (2 records)",
                "• Average price: 138.8 ETB/kg",
                "• Average volume: 18,000 kg",
                "• 100% Pea Beans commodity",
                "• Higher price volatility"
            ],
            "recommendations": [
                "⚠️ Monitor price volatility closely",
                "⚠️ Specialize in Pea Beans trading",
                "⚠️ Risk management strategies recommended"
            ]
        }
    }
    
    default = {
        "name": f"CLUSTER {cluster_id}",
        "description": "General market characteristics",
        "price_range": (0, 0),
        "volume_range": (0, 0),
        "characteristics": ["General market segment"],
        "recommendations": ["Monitor market trends", "Adjust strategy as needed"]
    }
    
    interpretation = interpretations.get(cluster_id, default)
    
    # Assess price and volume
    price_low, price_high = interpretation['price_range']
    volume_low, volume_high = interpretation['volume_range']
    
    if price_low <= price <= price_high:
        price_assessment = f"✓ Price within typical range ({price_low}-{price_high} ETB/kg)"
    elif price < price_low:
        price_assessment = f"⚠️ Price below typical range (typical: {price_low}-{price_high} ETB/kg)"
    else:
        price_assessment = f"⚠️ Price above typical range (typical: {price_low}-{price_high} ETB/kg)"
    
    if volume_low <= volume <= volume_high:
        volume_assessment = f"✓ Volume within typical range ({volume_low:,}-{volume_high:,} kg)"
    elif volume < volume_low:
        volume_assessment = f"⚠️ Volume below typical range (typical: {volume_low:,}-{volume_high:,} kg)"
    else:
        volume_assessment = f"⚠️ Volume above typical range (typical: {volume_low:,}-{volume_high:,} kg)"
    
    interpretation['price_assessment'] = price_assessment
    interpretation['volume_assessment'] = volume_assessment
    
    return interpretation

def display_prediction_result(prediction):
    """Display prediction results in a nice format."""
    print("\n" + "="*60)
    print("🎯 PREDICTION RESULTS")
    print("="*60)
    
    input_data = prediction['input_features']
    interpretation = interpret_cluster(prediction['predicted_cluster'], 
                                      input_data['price'], 
                                      input_data['volume'])
    
    print(f"\n📊 Your Input:")
    print(f"   • Commodity: {input_data['commodity']}")
    print(f"   • Price: {input_data['price']:.2f} ETB/kg")
    print(f"   • Volume: {input_data['volume']:.0f} kg")
    
    print(f"\n📈 Prediction:")
    print(f"   • Cluster: {prediction['predicted_cluster']} - {interpretation['name']}")
    print(f"   • Confidence: {prediction['confidence']:.3f}")
    print(f"   • Distance to center: {prediction['distance_to_center']:.3f}")
    
    print(f"\n💼 Market Analysis:")
    print(f"   {interpretation['description']}")
    
    print(f"\n📋 Cluster Characteristics:")
    for char in interpretation['characteristics']:
        print(f"   {char}")
    
    print(f"\n🎯 Recommendations:")
    for rec in interpretation['recommendations']:
        print(f"   {rec}")
    
    print(f"\n📊 Assessment:")
    print(f"   • {interpretation['price_assessment']}")
    print(f"   • {interpretation['volume_assessment']}")
    
    print(f"\n📈 Distances to all clusters:")
    for i, dist in enumerate(prediction['all_distances']):
        cluster_name = interpret_cluster(i, 0, 0)['name']
        print(f"   • Cluster {i} ({cluster_name}): {dist:.3f}")

def visualize_prediction(prediction, model_data):
    """Create visualization for the prediction."""
    print("\n" + "="*60)
    print("📊 PREDICTION VISUALIZATION")
    print("="*60)
    
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Distance to clusters (bar chart)
        ax1 = axes[0]
        distances = prediction['all_distances']
        clusters = range(len(distances))
        colors = ['lightcoral', 'lightblue', 'lightgreen'][:len(distances)]
        
        bars = ax1.bar(clusters, distances, color=colors, edgecolor='black', alpha=0.8)
        
        # Highlight predicted cluster
        predicted_idx = prediction['predicted_cluster']
        bars[predicted_idx].set_edgecolor('red')
        bars[predicted_idx].set_linewidth(3)
        
        ax1.set_xlabel('Cluster ID', fontweight='bold')
        ax1.set_ylabel('Distance', fontweight='bold')
        ax1.set_title('Distance to Each Cluster Center', fontweight='bold')
        ax1.set_xticks(clusters)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, dist in zip(bars, distances):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{dist:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Price-Volume position
        ax2 = axes[1]
        
        # Get typical ranges for each cluster
        typical_points = []
        for cluster_id in clusters:
            interp = interpret_cluster(cluster_id, 0, 0)
            price_range = interp['price_range']
            volume_range = interp['volume_range']
            
            if price_range[1] > 0 and volume_range[1] > 0:  # Valid ranges
                typical_points.append({
                    'cluster': cluster_id,
                    'price': (price_range[0] + price_range[1]) / 2,  # Average
                    'volume': (volume_range[0] + volume_range[1]) / 2
                })
        
        if typical_points:
            # Plot typical cluster points
            for point in typical_points:
                ax2.scatter(point['price'], point['volume']/1000, 
                           s=200, alpha=0.5, label=f'Cluster {point["cluster"]} typical',
                           edgecolors='black')
                
                ax2.text(point['price'], point['volume']/1000 + 2,
                        f'C{point["cluster"]}', ha='center', va='bottom',
                        fontweight='bold')
        
        # Plot user's point
        user_price = prediction['input_features']['price']
        user_volume = prediction['input_features']['volume'] / 1000  # Convert to thousands
        
        ax2.scatter(user_price, user_volume, s=300, color='red', 
                   marker='*', label='Your position', edgecolors='black')
        
        ax2.text(user_price, user_volume + 2, 'YOU', ha='center', va='bottom',
                fontweight='bold', color='red')
        
        ax2.set_xlabel('Price (ETB/kg)', fontweight='bold')
        ax2.set_ylabel('Volume (x1000 kg)', fontweight='bold')
        ax2.set_title('Your Position in Price-Volume Space', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"⚠️  Could not create visualization: {e}")

def get_user_input():
    """Get input from the user interactively."""
    print("\n" + "="*60)
    print("📝 ENTER YOUR COMMODITY DATA")
    print("="*60)
    
    # Commodity selection
    print("\nAvailable commodities:")
    print("  1. Coffee")
    print("  2. Sesame")
    print("  3. Green Mung Bean")
    print("  4. Pea Beans")
    print("  5. Other")
    
    commodity_choice = input("\nSelect commodity (1-5): ").strip()
    
    commodities = {
        '1': 'Coffee',
        '2': 'Sesame',
        '3': 'Green Mung Bean',
        '4': 'Pea Beans',
        '5': 'Other'
    }
    
    commodity = commodities.get(commodity_choice, 'Coffee')
    
    if commodity == 'Other':
        commodity = input("Enter commodity name: ").strip()
    
    # Get other inputs
    print("\n" + "-"*40)
    
    grade = input(f"Enter grade for {commodity} (or press Enter for default): ").strip()
    if not grade:
        grade = "Unknown"
    
    warehouse = input("Enter warehouse (or press Enter for default): ").strip()
    if not warehouse:
        warehouse = "Unknown"
    
    region = input("Enter region (or press Enter for default): ").strip()
    if not region:
        region = "Unknown"
    
    print("\nSeasons:")
    print("  1. Harvest")
    print("  2. Lean")
    print("  3. Transition")
    
    season_choice = input("Select season (1-3, default=1): ").strip()
    seasons = {'1': 'Harvest', '2': 'Lean', '3': 'Transition'}
    season = seasons.get(season_choice, 'Harvest')
    
    # Get numeric inputs
    print("\n" + "-"*40)
    
    while True:
        try:
            month = int(input("Enter month (1-12): "))
            if 1 <= month <= 12:
                break
            else:
                print("Please enter a month between 1 and 12")
        except ValueError:
            print("Please enter a valid number")
    
    while True:
        try:
            price = float(input("Enter price (ETB/kg): "))
            if price > 0:
                break
            else:
                print("Price must be positive")
        except ValueError:
            print("Please enter a valid number")
    
    while True:
        try:
            volume = float(input("Enter volume (kg): "))
            if volume > 0:
                break
            else:
                print("Volume must be positive")
        except ValueError:
            print("Please enter a valid number")
    
    volatility = input("Enter price volatility (4-week, default=0): ").strip()
    if not volatility:
        volatility = 0.0
    else:
        try:
            volatility = float(volatility)
        except ValueError:
            volatility = 0.0
    
    # Create data dictionary
    user_data = {
        'commodity': commodity,
        'grade': grade,
        'warehouse': warehouse,
        'region': region,
        'season': season,
        'month': month,
        'volume_kg': volume,
        'price_etb_per_kg': price,
        'price_volatility_4w': volatility
    }
    
    print("\n" + "="*60)
    print("✅ DATA ENTERED SUCCESSFULLY!")
    print("="*60)
    
    return user_data

def show_sample_predictions(model_data):
    """Show predictions for sample data."""
    print("\n" + "="*60)
    print("📋 SAMPLE PREDICTIONS")
    print("="*60)
    
    samples = [
        {
            "name": "Coffee (Typical Premium)",
            "data": {
                'commodity': 'Coffee',
                'grade': 'G i',
                'warehouse': '100',
                'region': 'Unknown',
                'season': 'Harvest',
                'month': 12,
                'volume_kg': 28421.0,
                'price_etb_per_kg': 170.9,
                'price_volatility_4w': 0.0
            }
        },
        {
            "name": "Coffee (January Bulk)",
            "data": {
                'commodity': 'Coffee',
                'grade': 'G ',
                'warehouse': '200',
                'region': 'Unknown',
                'season': 'Harvest',
                'month': 1,
                'volume_kg': 25227.0,
                'price_etb_per_kg': 160.6,
                'price_volatility_4w': 0.0
            }
        },
        {
            "name": "Pea Beans (Specialized)",
            "data": {
                'commodity': 'Pea Beans',
                'grade': 'RWPALG',
                'warehouse': 'Kombolcha',
                'region': 'Unknown',
                'season': 'Harvest',
                'month': 11,
                'volume_kg': 18000.0,
                'price_etb_per_kg': 138.8,
                'price_volatility_4w': 2.5
            }
        }
    ]
    
    for sample in samples:
        print(f"\n🔍 {sample['name']}:")
        prediction = predict_ecx_cluster(model_data, sample['data'])
        if prediction:
            print(f"   → Cluster: {prediction['predicted_cluster']}")
            print(f"   → Confidence: {prediction['confidence']:.3f}")
            print(f"   → Price: {prediction['input_features']['price']:.1f} ETB/kg")
            print(f"   → Volume: {prediction['input_features']['volume']:.0f} kg")

def main():
    """Main interactive function."""
    print("="*70)
    print("🔮 INTERACTIVE ECX MARKET CLUSTER PREDICTOR")
    print("="*70)
    
    # Load model
    model_data = load_ecx_model()
    if model_data is None:
        print("\nPlease train the model first:")
        print("python ecx_market_clustering_real.py --data ecx_data_fully_cleaned.csv")
        return
    
    print(f"\n📊 Model has {model_data['kmeans'].n_clusters} clusters")
    
    while True:
        print("\n" + "="*70)
        print("MAIN MENU")
        print("="*70)
        print("1. 📝 Enter your own commodity data")
        print("2. 📋 View sample predictions")
        print("3. 📊 Show cluster information")
        print("4. 🚪 Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            # Get user input
            user_data = get_user_input()
            
            # Make prediction
            print("\n🤖 Making prediction...")
            prediction = predict_ecx_cluster(model_data, user_data)
            
            if prediction:
                # Display results
                display_prediction_result(prediction)
                
                # Ask for visualization
                viz_choice = input("\nShow visualization? (y/n): ").strip().lower()
                if viz_choice in ['y', 'yes']:
                    visualize_prediction(prediction, model_data)
                
                # Ask to save
                save_choice = input("\nSave this prediction to file? (y/n): ").strip().lower()
                if save_choice in ['y', 'yes']:
                    filename = f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    import json
                    with open(filename, 'w') as f:
                        json.dump(prediction, f, indent=2)
                    print(f"✅ Prediction saved to {filename}")
            
            input("\nPress Enter to continue...")
        
        elif choice == '2':
            show_sample_predictions(model_data)
            input("\nPress Enter to continue...")
        
        elif choice == '3':
            print("\n" + "="*60)
            print("📊 CLUSTER INFORMATION")
            print("="*60)
            
            print("\nBased on your training data analysis:")
            print("\n🔷 CLUSTER 0 - PREMIUM/GENERAL MARKET:")
            print("   • 77.2% of market (311 records)")
            print("   • Avg price: 170.9 ETB/kg")
            print("   • Avg volume: 28,421 kg")
            print("   • Mainly Coffee, Sesame, Green Mung Bean")
            
            print("\n🔷 CLUSTER 1 - DOMESTIC/MID-MARKET:")
            print("   • 22.3% of market (90 records)")
            print("   • Avg price: 160.6 ETB/kg")
            print("   • Avg volume: 25,227 kg")
            print("   • 100% January transactions")
            
            print("\n🔷 CLUSTER 2 - SPECIALIZED/VOLATILE MARKET:")
            print("   • 0.5% of market (2 records)")
            print("   • Avg price: 138.8 ETB/kg")
            print("   • Avg volume: 18,000 kg")
            print("   • 100% Pea Beans with higher volatility")
            
            input("\nPress Enter to continue...")
        
        elif choice == '4':
            print("\n👋 Thank you for using ECX Market Cluster Predictor!")
            break
        
        else:
            print("❌ Invalid choice. Please select 1-4.")

if __name__ == "__main__":
    # Check for required packages
    try:
        import matplotlib
        import seaborn
    except ImportError:
        print("⚠️  Installing required packages...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib", "seaborn"])
        print("✅ Packages installed successfully!")
    
    main()