"""
ECX BUSINESS CLASSIFICATION SYSTEM
Builds on the clustering model to provide actionable business intelligence
for farmers, traders, and exporters.
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import json

print("=" * 80)
print("🏢 ECX BUSINESS CLASSIFICATION SYSTEM")
print("=" * 80)

class ECXBusinessClassifier:
    """
    Provides business intelligence based on ECX market clusters.
    Translates clusters into actionable recommendations for stakeholders.
    """
    
    def __init__(self, model_path="ecx_clustering_model.joblib"):
        """Initialize with a trained clustering model."""
        print(f"\n🔍 Loading clustering model: {model_path}")
        
        if not os.path.exists(model_path):
            print(f"❌ Model not found: {model_path}")
            print("   Please create the model first:")
            print("   python create_model_now.py")
            raise FileNotFoundError(f"Model file {model_path} not found")
        
        # Load model
        self.model_data = joblib.load(model_path)
        self.pipeline = self.model_data['pipeline']
        self.kmeans = self.model_data['kmeans']
        
        print("✅ Model loaded successfully!")
        print(f"   • Number of clusters: {self.kmeans.n_clusters}")
        print(f"   • Model created: {self.model_data.get('model_created', 'Unknown')}")
        
        # Define business profiles for each cluster
        self.cluster_profiles = self._define_cluster_profiles()
        
        # Define stakeholder-specific advice
        self.stakeholder_advice = self._define_stakeholder_advice()
    
    def _define_cluster_profiles(self):
        """Define business characteristics for each cluster."""
        return {
            0: {
                "name": "PREMIUM EXPORT MARKET",
                "characteristics": [
                    "High-quality commodities",
                    "Stable prices",
                    "Export-oriented",
                    "Consistent demand"
                ],
                "typical_commodities": ["Sesame", "Specialty Coffee"],
                "price_range": "Medium to High",
                "volatility": "Low",
                "volume": "Variable"
            },
            1: {
                "name": "DOMESTIC BULK MARKET",
                "characteristics": [
                    "High volume trading",
                    "Competitive prices",
                    "Domestic focus",
                    "Staple commodities"
                ],
                "typical_commodities": ["Coffee", "Grains"],
                "price_range": "Medium",
                "volatility": "Medium",
                "volume": "High"
            },
            2: {
                "name": "VOLATILE/SPECULATIVE MARKET",
                "characteristics": [
                    "Price fluctuations",
                    "Higher risk",
                    "Opportunistic trading",
                    "Variable demand"
                ],
                "typical_commodities": ["All commodities"],
                "price_range": "Wide range",
                "volatility": "High",
                "volume": "Variable"
            }
        }
    
    def _define_stakeholder_advice(self):
        """Define advice for different stakeholders."""
        return {
            "farmer": {
                0: [
                    "🎯 Target export markets",
                    "💰 Command premium prices",
                    "📈 Focus on quality certification",
                    "🌍 Build international connections"
                ],
                1: [
                    "🏪 Sell to domestic buyers",
                    "📦 Optimize for volume",
                    "📊 Monitor local market prices",
                    "🤝 Build relationships with local traders"
                ],
                2: [
                    "⚠️ Monitor price volatility",
                    "📅 Consider staggered selling",
                    "🛡️ Use hedging strategies",
                    "📱 Stay updated with market news"
                ]
            },
            "trader": {
                0: [
                    "🌐 Source for export clients",
                    "⭐ Emphasize quality assurance",
                    "📈 Target premium markets",
                    "🤝 Build export partnerships"
                ],
                1: [
                    "🚚 Optimize logistics for volume",
                    "💰 Competitive pricing strategy",
                    "📊 Monitor inventory levels",
                    "🏪 Strengthen domestic network"
                ],
                2: [
                    "⚡ Quick response to price changes",
                    "📊 Use technical analysis",
                    "🔄 Flexible trading strategy",
                    "📈 Capitalize on arbitrage opportunities"
                ]
            },
            "exporter": {
                0: [
                    "🎯 Source from this cluster",
                    "⭐ Quality consistency is key",
                    "📝 Secure long-term contracts",
                    "🌍 Target premium international markets"
                ],
                1: [
                    "📦 Bulk purchasing opportunities",
                    "💰 Competitive sourcing",
                    "🚚 Efficient logistics planning",
                    "🏭 Build reliable supply chains"
                ],
                2: [
                    "⚠️ Higher risk assessment needed",
                    "📊 Dynamic pricing strategy",
                    "🔄 Flexible sourcing",
                    "📈 Capitalize on price dips"
                ]
            }
        }
    
    def predict_cluster(self, observation_data):
        """
        Predict which cluster an observation belongs to.
        
        Parameters:
        -----------
        observation_data : dict or pd.DataFrame
            ECX market observation
        
        Returns:
        --------
        dict
            Prediction results with business intelligence
        """
        # Convert to DataFrame if dict
        if isinstance(observation_data, dict):
            input_df = pd.DataFrame([observation_data])
        else:
            input_df = observation_data
        
        # Get feature columns from model
        cat_cols = self.model_data['categorical_cols']
        num_cols = self.model_data['numeric_cols']
        all_cols = cat_cols + num_cols
        
        # Add missing columns with defaults
        for col in all_cols:
            if col not in input_df.columns:
                if col in cat_cols:
                    input_df[col] = "Unknown"
                else:
                    input_df[col] = 0.0
        
        # Ensure correct column order
        input_df = input_df[all_cols]
        
        # Transform and predict
        X_transformed = self.pipeline.transform(input_df)
        cluster = self.kmeans.predict(X_transformed)[0]
        distances = self.kmeans.transform(X_transformed)[0]
        
        # Calculate confidence
        min_distance = distances.min()
        confidence = 1.0 / (1.0 + min_distance)
        
        # Get cluster profile
        profile = self.cluster_profiles.get(cluster, {})
        
        # Compile result
        result = {
            "predicted_cluster": int(cluster),
            "cluster_name": profile.get("name", f"Cluster {cluster}"),
            "confidence": float(confidence),
            "distance_to_center": float(min_distance),
            "all_distances": distances.tolist(),
            "profile": profile,
            "timestamp": datetime.now().isoformat(),
            "observation_summary": {
                "commodity": input_df['commodity'].iloc[0] if 'commodity' in input_df.columns else 'Unknown',
                "price_etb_per_kg": input_df['price_etb_per_kg'].iloc[0] if 'price_etb_per_kg' in input_df.columns else 0.0,
                "volume_kg": input_df['volume_kg'].iloc[0] if 'volume_kg' in input_df.columns else 0.0,
                "warehouse": input_df['warehouse'].iloc[0] if 'warehouse' in input_df.columns else 'Unknown',
                "season": input_df['season'].iloc[0] if 'season' in input_df.columns else 'Unknown'
            }
        }
        
        return result
    
    def get_business_recommendations(self, prediction_result, stakeholder="farmer"):
        """
        Get business recommendations for a specific stakeholder.
        
        Parameters:
        -----------
        prediction_result : dict
            Prediction result from predict_cluster()
        stakeholder : str
            One of: "farmer", "trader", "exporter"
        
        Returns:
        --------
        dict
            Business recommendations
        """
        cluster = prediction_result["predicted_cluster"]
        
        if stakeholder not in self.stakeholder_advice:
            stakeholder = "farmer"  # Default
        
        advice_list = self.stakeholder_advice[stakeholder].get(cluster, [
            "Monitor market trends",
            "Adjust strategy as needed",
            "Stay informed about prices"
        ])
        
        # Add risk assessment
        if cluster == 2:  # Volatile cluster
            risk_level = "High"
            risk_advice = "⚠️ Higher risk - consider risk management strategies"
        elif cluster == 0:  # Premium cluster
            risk_level = "Low"
            risk_advice = "✅ Lower risk - stable market conditions"
        else:  # Domestic cluster
            risk_level = "Medium"
            risk_advice = "🔄 Moderate risk - monitor market changes"
        
        recommendations = {
            "stakeholder": stakeholder,
            "cluster": cluster,
            "cluster_name": prediction_result["cluster_name"],
            "risk_assessment": {
                "level": risk_level,
                "advice": risk_advice,
                "confidence": prediction_result["confidence"]
            },
            "action_items": advice_list,
            "market_opportunities": self._get_market_opportunities(cluster, stakeholder),
            "timing_suggestions": self._get_timing_suggestions(cluster, stakeholder)
        }
        
        return recommendations
    
    def _get_market_opportunities(self, cluster, stakeholder):
        """Get market opportunities based on cluster and stakeholder."""
        opportunities = {
            "farmer": {
                0: ["Export markets", "Premium pricing", "Quality certifications"],
                1: ["Local cooperatives", "Volume discounts", "Regular buyers"],
                2: ["Price peaks", "Niche markets", "Special buyers"]
            },
            "trader": {
                0: ["International clients", "Premium products", "Long-term contracts"],
                1: ["Bulk transactions", "Regular supply", "Distribution networks"],
                2: ["Arbitrage", "Quick trades", "Speculative positions"]
            },
            "exporter": {
                0: ["Premium international markets", "Quality assurance", "Brand building"],
                1: ["Bulk exports", "Competitive pricing", "Supply chain efficiency"],
                2: ["Opportunistic exports", "Market timing", "Risk-managed deals"]
            }
        }
        
        return opportunities.get(stakeholder, {}).get(cluster, ["General market opportunities"])
    
    def _get_timing_suggestions(self, cluster, stakeholder):
        """Get timing suggestions for transactions."""
        suggestions = {
            "farmer": {
                0: "Sell during international market hours",
                1: "Sell early in domestic trading sessions",
                2: "Monitor and sell during price spikes"
            },
            "trader": {
                0: "Trade during export market peaks",
                1: "Focus on regular trading hours",
                2: "Be ready for quick, opportunistic trades"
            },
            "exporter": {
                0: "Source during quality verification periods",
                1: "Purchase during high-volume trading",
                2: "Time purchases during price dips"
            }
        }
        
        return suggestions.get(stakeholder, {}).get(cluster, "Monitor market timing")

def create_sample_observations():
    """Create sample ECX observations for demonstration."""
    return [
        {
            "name": "Coffee - Standard Quality",
            "data": {
                'commodity': 'Coffee',
                'grade': 'G i',
                'warehouse': '68',
                'region': 'Unknown',
                'season': 'Harvest',
                'month': 1,
                'volume_kg': 6800.0,
                'price_etb_per_kg': 135.6,
                'price_volatility_4w': 0.0
            }
        },
        {
            "name": "Sesame - Export Quality",
            "data": {
                'commodity': 'Sesame',
                'grade': 'WWSSUG',
                'warehouse': 'WolaytaSodo',
                'region': 'SNNPR',
                'season': 'Harvest',
                'month': 11,
                'volume_kg': 31100.0,
                'price_etb_per_kg': 136.0,
                'price_volatility_4w': 0.0
            }
        },
        {
            "name": "Green Mung Bean - High Price",
            "data": {
                'commodity': 'Green Mung Bean',
                'grade': 'Unknown',
                'warehouse': 'Unknown',
                'region': 'Unknown',
                'season': 'Harvest',
                'month': 12,
                'volume_kg': 15000.0,
                'price_etb_per_kg': 200.0,
                'price_volatility_4w': 5.0
            }
        },
        {
            "name": "New Coffee - Premium",
            "data": {
                'commodity': 'Coffee',
                'grade': 'Specialty Grade',
                'warehouse': 'Addis Ababa',
                'region': 'Oromia',
                'season': 'Harvest',
                'month': 1,
                'volume_kg': 5000.0,
                'price_etb_per_kg': 250.0,
                'price_volatility_4w': 1.5
            }
        }
    ]

def print_prediction_header(prediction):
    """Print prediction header."""
    print(f"\n{'='*80}")
    print(f"🔮 PREDICTION: {prediction['observation_summary']['commodity']}")
    print(f"{'='*80}")
    
    print(f"\n📊 OBSERVATION SUMMARY:")
    print(f"   • Commodity: {prediction['observation_summary']['commodity']}")
    print(f"   • Grade: {prediction.get('observation_summary', {}).get('grade', 'Unknown')}")
    print(f"   • Warehouse: {prediction['observation_summary']['warehouse']}")
    print(f"   • Season: {prediction['observation_summary']['season']}")
    print(f"   • Price: {prediction['observation_summary']['price_etb_per_kg']:.2f} ETB/kg")
    print(f"   • Volume: {prediction['observation_summary']['volume_kg']:.0f} kg")
    
    print(f"\n🎯 CLUSTER PREDICTION:")
    print(f"   • Cluster: {prediction['predicted_cluster']} ({prediction['cluster_name']})")
    print(f"   • Confidence: {prediction['confidence']:.3f}")
    print(f"   • Distance to center: {prediction['distance_to_center']:.3f}")

def print_business_recommendations(recommendations):
    """Print business recommendations."""
    stakeholder = recommendations["stakeholder"].upper()
    
    print(f"\n💼 BUSINESS INTELLIGENCE FOR {stakeholder}S:")
    print(f"   {'-'*50}")
    
    print(f"\n📊 RISK ASSESSMENT:")
    print(f"   • Level: {recommendations['risk_assessment']['level']}")
    print(f"   • Advice: {recommendations['risk_assessment']['advice']}")
    print(f"   • Confidence: {recommendations['risk_assessment']['confidence']:.3f}")
    
    print(f"\n🎯 ACTION ITEMS:")
    for i, item in enumerate(recommendations['action_items'], 1):
        print(f"   {i}. {item}")
    
    print(f"\n💰 MARKET OPPORTUNITIES:")
    for i, opp in enumerate(recommendations['market_opportunities'], 1):
        print(f"   {i}. {opp}")
    
    print(f"\n⏰ TIMING SUGGESTION:")
    print(f"   • {recommendations['timing_suggestions']}")

def save_recommendations_to_file(recommendations, filename="ecx_business_recommendations.json"):
    """Save recommendations to JSON file."""
    with open(filename, 'w') as f:
        json.dump(recommendations, f, indent=2)
    print(f"\n💾 Saved recommendations to: {filename}")

def main():
    """Main demonstration function."""
    print("\n" + "="*80)
    print("🚀 STARTING BUSINESS CLASSIFICATION SYSTEM")
    print("="*80)
    
    try:
        # Initialize classifier
        classifier = ECXBusinessClassifier()
        
        # Create sample observations
        samples = create_sample_observations()
        
        all_recommendations = []
        
        # Process each sample
        for sample in samples:
            print(f"\n\n{'#'*80}")
            print(f"📋 PROCESSING: {sample['name']}")
            print(f"{'#'*80}")
            
            # Predict cluster
            prediction = classifier.predict_cluster(sample['data'])
            print_prediction_header(prediction)
            
            # Get recommendations for all stakeholders
            stakeholders = ["farmer", "trader", "exporter"]
            
            for stakeholder in stakeholders:
                recommendations = classifier.get_business_recommendations(
                    prediction, stakeholder
                )
                print_business_recommendations(recommendations)
                
                # Save for later
                all_recommendations.append({
                    "sample": sample['name'],
                    "stakeholder": stakeholder,
                    "prediction": prediction,
                    "recommendations": recommendations
                })
            
            print(f"\n📊 Distances to all clusters:")
            for i, dist in enumerate(prediction['all_distances']):
                cluster_name = classifier.cluster_profiles.get(i, {}).get('name', f'Cluster {i}')
                print(f"   • {cluster_name}: {dist:.3f}")
        
        # Save all recommendations
        if all_recommendations:
            save_recommendations_to_file(all_recommendations)
            
            # Create summary report
            print(f"\n\n{'='*80}")
            print("📊 BUSINESS CLASSIFICATION SUMMARY")
            print(f"{'='*80}")
            
            clusters_used = set()
            commodities_used = set()
            
            for rec in all_recommendations:
                clusters_used.add(rec['prediction']['predicted_cluster'])
                commodities_used.add(rec['prediction']['observation_summary']['commodity'])
            
            print(f"\n📈 SYSTEM PERFORMANCE:")
            print(f"   • Total predictions: {len(all_recommendations)//3} observations")
            print(f"   • Business recommendations: {len(all_recommendations)}")
            print(f"   • Clusters identified: {sorted(clusters_used)}")
            print(f"   • Commodities analyzed: {sorted(commodities_used)}")
            
            print(f"\n🎯 STAKEHOLDER COVERAGE:")
            print(f"   • Farmers: Price optimization & selling timing")
            print(f"   • Traders: Risk assessment & arbitrage opportunities")
            print(f"   • Exporters: Supply chain & quality sourcing")
        
        print(f"\n\n{'='*80}")
        print("✅ BUSINESS CLASSIFICATION COMPLETE!")
        print(f"{'='*80}")
        
        print(f"\n💡 NEXT STEPS:")
        print(f"   1. Review ecx_business_recommendations.json")
        print(f"   2. Use classifier for your own ECX data")
        print(f"   3. Integrate with ECX trading systems")
        
        print(f"\n📚 EXAMPLE USAGE:")
        print("""
        # In your code:
        from ecx_business_classifier import ECXBusinessClassifier
        
        # Initialize
        classifier = ECXBusinessClassifier()
        
        # Your data
        your_data = {
            'commodity': 'Coffee',
            'grade': 'G i',
            'warehouse': 'Your Warehouse',
            'region': 'Your Region',
            'season': 'Harvest',
            'month': 1,
            'volume_kg': 10000.0,
            'price_etb_per_kg': 150.0,
            'price_volatility_4w': 0.0
        }
        
        # Predict cluster
        prediction = classifier.predict_cluster(your_data)
        print(f"Cluster: {prediction['predicted_cluster']}")
        
        # Get business advice
        farmer_advice = classifier.get_business_recommendations(prediction, 'farmer')
        trader_advice = classifier.get_business_recommendations(prediction, 'trader')
        """)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()