# analyze_clusters.py
"""
ANALYZE ECX CLUSTERS
Shows what's inside each cluster - characteristics, patterns, and business meaning.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=" * 80)
print("🔍 ANALYZING ECX MARKET CLUSTERS")
print("=" * 80)

def load_clustered_data():
    """Load the clustered data file."""
    data_file = "ecx_data_with_clusters.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ Clustered data file not found: {data_file}")
        print("   Please create the model first:")
        print("   python create_model_now.py")
        return None
    
    print(f"📂 Loading clustered data: {data_file}")
    df = pd.read_csv(data_file)
    print(f"✅ Loaded {len(df)} records with {df['cluster'].nunique()} clusters")
    return df

def analyze_cluster_composition(df, cluster_id):
    """Analyze what's in a specific cluster."""
    cluster_data = df[df['cluster'] == cluster_id]
    
    if len(cluster_data) == 0:
        print(f"❌ No data in Cluster {cluster_id}")
        return None
    
    print(f"\n{'='*60}")
    print(f"📊 CLUSTER {cluster_id} ANALYSIS")
    print(f"{'='*60}")
    print(f"Size: {len(cluster_data)} records ({len(cluster_data)/len(df)*100:.1f}% of total)")
    
    # Basic statistics
    print(f"\n📈 BASIC STATISTICS:")
    
    if 'price_etb_per_kg' in cluster_data.columns:
        print(f"   Price (ETB/kg):")
        print(f"     • Average: {cluster_data['price_etb_per_kg'].mean():.2f}")
        print(f"     • Minimum: {cluster_data['price_etb_per_kg'].min():.2f}")
        print(f"     • Maximum: {cluster_data['price_etb_per_kg'].max():.2f}")
        print(f"     • Std Dev: {cluster_data['price_etb_per_kg'].std():.2f}")
    
    if 'volume_kg' in cluster_data.columns:
        print(f"\n   Volume (kg):")
        print(f"     • Average: {cluster_data['volume_kg'].mean():.0f}")
        print(f"     • Total: {cluster_data['volume_kg'].sum():.0f}")
        print(f"     • Minimum: {cluster_data['volume_kg'].min():.0f}")
        print(f"     • Maximum: {cluster_data['volume_kg'].max():.0f}")
    
    if 'price_volatility_4w' in cluster_data.columns:
        print(f"\n   Volatility:")
        print(f"     • Average: {cluster_data['price_volatility_4w'].mean():.3f}")
        print(f"     • Max: {cluster_data['price_volatility_4w'].max():.3f}")
    
    # Categorical composition
    print(f"\n📊 COMPOSITION ANALYSIS:")
    
    categorical_cols = ['commodity', 'grade', 'warehouse', 'region', 'season']
    
    for col in categorical_cols:
        if col in cluster_data.columns:
            top_values = cluster_data[col].value_counts().head(3)
            if len(top_values) > 0:
                total = top_values.sum()
                percentage = (total / len(cluster_data)) * 100
                print(f"\n   {col.upper()}:")
                for value, count in top_values.items():
                    pct = (count / len(cluster_data)) * 100
                    print(f"     • {value}: {count} ({pct:.1f}%)")
    
    return cluster_data

def compare_clusters(df):
    """Compare all clusters side by side."""
    print(f"\n{'='*80}")
    print("📊 CLUSTER COMPARISON")
    print(f"{'='*80}")
    
    print("\n" + "+" + "-"*78 + "+")
    print("| {:^10} | {:^10} | {:^10} | {:^12} | {:^12} | {:^15} |".format(
        "Cluster", "Size", "% of Total", "Avg Price", "Avg Volume", "Top Commodity"
    ))
    print("+" + "-"*78 + "+")
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        # Calculate values
        size = len(cluster_data)
        pct_total = (size / len(df)) * 100
        
        # Get averages
        avg_price = f"{cluster_data['price_etb_per_kg'].mean():.1f}" if 'price_etb_per_kg' in cluster_data.columns else "N/A"
        avg_volume = f"{cluster_data['volume_kg'].mean():.0f}" if 'volume_kg' in cluster_data.columns else "N/A"
        
        # Get top commodity
        if 'commodity' in cluster_data.columns:
            top_commodity = cluster_data['commodity'].mode()
            top_commodity_str = top_commodity.iloc[0][:12] + "..." if len(top_commodity.iloc[0]) > 12 else top_commodity.iloc[0] if len(top_commodity) > 0 else "N/A"
        else:
            top_commodity_str = "N/A"
        
        print("| {:^10} | {:^10} | {:^10.1f} | {:^12} | {:^12} | {:^15} |".format(
            cluster_id, size, pct_total, avg_price, avg_volume, top_commodity_str
        ))
    
    print("+" + "-"*78 + "+")
    
    # Additional statistics table
    print("\n" + "+" + "-"*68 + "+")
    print("| {:^10} | {:^12} | {:^12} | {:^12} | {:^12} |".format(
        "Cluster", "Price Range", "Volatility", "Top Season", "Top Warehouse"
    ))
    print("+" + "-"*68 + "+")
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        # Price range
        if 'price_etb_per_kg' in cluster_data.columns:
            price_range = f"{cluster_data['price_etb_per_kg'].min():.0f}-{cluster_data['price_etb_per_kg'].max():.0f}"
        else:
            price_range = "N/A"
        
        # Volatility
        if 'price_volatility_4w' in cluster_data.columns:
            volatility = f"{cluster_data['price_volatility_4w'].mean():.3f}"
        else:
            volatility = "N/A"
        
        # Top season
        if 'season' in cluster_data.columns:
            top_season = cluster_data['season'].mode()
            top_season_str = top_season.iloc[0] if len(top_season) > 0 else "N/A"
        else:
            top_season_str = "N/A"
        
        # Top warehouse
        if 'warehouse' in cluster_data.columns:
            top_warehouse = cluster_data['warehouse'].mode()
            top_warehouse_str = top_warehouse.iloc[0][:10] + "..." if len(top_warehouse.iloc[0]) > 10 else top_warehouse.iloc[0] if len(top_warehouse) > 0 else "N/A"
        else:
            top_warehouse_str = "N/A"
        
        print("| {:^10} | {:^12} | {:^12} | {:^12} | {:^12} |".format(
            cluster_id, price_range, volatility, top_season_str, top_warehouse_str
        ))
    
    print("+" + "-"*68 + "+")

def show_sample_records(df, cluster_id, n=5):
    """Show sample records from a cluster."""
    cluster_data = df[df['cluster'] == cluster_id]
    
    if len(cluster_data) == 0:
        return
    
    print(f"\n{'='*60}")
    print(f"📋 SAMPLE RECORDS FROM CLUSTER {cluster_id}")
    print(f"{'='*60}")
    
    # Select sample records
    samples = cluster_data.head(n)
    
    # Display in a nice format
    for idx, (_, row) in enumerate(samples.iterrows(), 1):
        print(f"\n[{idx}] {row.get('commodity', 'Unknown')}")
        print(f"   • Grade: {row.get('grade', 'Unknown')}")
        print(f"   • Warehouse: {row.get('warehouse', 'Unknown')}")
        print(f"   • Price: {row.get('price_etb_per_kg', 0):.2f} ETB/kg")
        print(f"   • Volume: {row.get('volume_kg', 0):.0f} kg")
        print(f"   • Season: {row.get('season', 'Unknown')}")
        print(f"   • Month: {row.get('month', 'Unknown')}")

def create_cluster_profiles(df):
    """Create detailed profiles for each cluster."""
    print(f"\n{'='*80}")
    print("🏢 CLUSTER BUSINESS PROFILES")
    print(f"{'='*80}")
    
    profiles = []
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        print(f"\n{'#'*60}")
        print(f"🔷 CLUSTER {cluster_id} PROFILE")
        print(f"{'#'*60}")
        
        # Size and proportion
        size = len(cluster_data)
        proportion = (size / len(df)) * 100
        print(f"\n📊 Size: {size} records ({proportion:.1f}% of market)")
        
        # Price characteristics
        if 'price_etb_per_kg' in cluster_data.columns:
            price_stats = {
                'mean': cluster_data['price_etb_per_kg'].mean(),
                'std': cluster_data['price_etb_per_kg'].std(),
                'min': cluster_data['price_etb_per_kg'].min(),
                'max': cluster_data['price_etb_per_kg'].max(),
                'median': cluster_data['price_etb_per_kg'].median()
            }
            
            print(f"\n💰 PRICE CHARACTERISTICS:")
            print(f"   • Average price: {price_stats['mean']:.2f} ETB/kg")
            print(f"   • Price range: {price_stats['min']:.2f} - {price_stats['max']:.2f} ETB/kg")
            print(f"   • Price stability (std dev): {price_stats['std']:.2f}")
            print(f"   • Median price: {price_stats['median']:.2f} ETB/kg")
            
            # Price interpretation
            overall_mean = df['price_etb_per_kg'].mean()
            if price_stats['mean'] > overall_mean * 1.2:
                print(f"   💎 PRICE LEVEL: PREMIUM (+{(price_stats['mean']/overall_mean-1)*100:.0f}% above average)")
            elif price_stats['mean'] < overall_mean * 0.8:
                print(f"   📉 PRICE LEVEL: DISCOUNT ({(1-price_stats['mean']/overall_mean)*100:.0f}% below average)")
            else:
                print(f"   ⚖️  PRICE LEVEL: AVERAGE (close to market average)")
        
        # Volume characteristics
        if 'volume_kg' in cluster_data.columns:
            volume_stats = {
                'mean': cluster_data['volume_kg'].mean(),
                'total': cluster_data['volume_kg'].sum(),
                'median': cluster_data['volume_kg'].median()
            }
            
            print(f"\n📦 VOLUME CHARACTERISTICS:")
            print(f"   • Average volume: {volume_stats['mean']:.0f} kg per transaction")
            print(f"   • Total volume: {volume_stats['total']:.0f} kg")
            print(f"   • Median volume: {volume_stats['median']:.0f} kg")
            
            # Volume interpretation
            overall_volume_mean = df['volume_kg'].mean()
            if volume_stats['mean'] > overall_volume_mean * 1.5:
                print(f"   🚀 VOLUME LEVEL: HIGH VOLUME (+{(volume_stats['mean']/overall_volume_mean-1)*100:.0f}% above average)")
            elif volume_stats['mean'] < overall_volume_mean * 0.5:
                print(f"   📊 VOLUME LEVEL: LOW VOLUME ({(1-volume_stats['mean']/overall_volume_mean)*100:.0f}% below average)")
            else:
                print(f"   ⚖️  VOLUME LEVEL: MODERATE (average market volume)")
        
        # Commodity composition
        if 'commodity' in cluster_data.columns:
            print(f"\n🌾 COMMODITY COMPOSITION:")
            commodity_counts = cluster_data['commodity'].value_counts()
            total_commodities = len(commodity_counts)
            
            print(f"   • Number of commodities: {total_commodities}")
            
            # Top 3 commodities
            print(f"   • Top commodities:")
            for commodity, count in commodity_counts.head(3).items():
                pct = (count / size) * 100
                print(f"     - {commodity}: {count} ({pct:.1f}%)")
            
            # Specialization index
            if total_commodities > 0:
                top_commodity_pct = (commodity_counts.iloc[0] / size) * 100
                if top_commodity_pct > 50:
                    print(f"   🎯 SPECIALIZATION: HIGHLY SPECIALIZED ({top_commodity_pct:.0f}% one commodity)")
                elif top_commodity_pct > 30:
                    print(f"   🔍 SPECIALIZATION: MODERATELY SPECIALIZED")
                else:
                    print(f"   🌈 SPECIALIZATION: DIVERSIFIED")
        
        # Seasonal patterns
        if 'season' in cluster_data.columns and 'month' in cluster_data.columns:
            print(f"\n📅 SEASONAL PATTERNS:")
            
            season_counts = cluster_data['season'].value_counts()
            print(f"   • Seasonal distribution:")
            for season, count in season_counts.items():
                pct = (count / size) * 100
                print(f"     - {season}: {count} ({pct:.1f}%)")
            
            # Month distribution
            month_counts = cluster_data['month'].value_counts().sort_index()
            if len(month_counts) > 0:
                peak_month = month_counts.idxmax()
                peak_count = month_counts.max()
                peak_pct = (peak_count / size) * 100
                print(f"   • Peak month: Month {peak_month} ({peak_pct:.1f}% of transactions)")
        
        # Business interpretation
        print(f"\n💼 BUSINESS INTERPRETATION:")
        
        # Create business profile
        profile = {
            'cluster': cluster_id,
            'size': size,
            'proportion': proportion
        }
        
        # Determine cluster type
        if 'price_etb_per_kg' in cluster_data.columns and 'volume_kg' in cluster_data.columns:
            price_mean = cluster_data['price_etb_per_kg'].mean()
            volume_mean = cluster_data['volume_kg'].mean()
            overall_price_mean = df['price_etb_per_kg'].mean()
            overall_volume_mean = df['volume_kg'].mean()
            
            if price_mean > overall_price_mean and volume_mean < overall_volume_mean:
                print(f"   🎯 TYPE: PREMIUM/LOW-VOLUME MARKET")
                print(f"     • Higher prices, lower volumes")
                print(f"     • Likely export-oriented or specialty goods")
                print(f"     • Target: Quality-focused buyers")
                profile['type'] = 'Premium/Low-Volume'
                
            elif price_mean < overall_price_mean and volume_mean > overall_volume_mean:
                print(f"   🎯 TYPE: BULK/DOMESTIC MARKET")
                print(f"     • Lower prices, higher volumes")
                print(f"     • Likely domestic staple commodities")
                print(f"     • Target: Volume buyers, local markets")
                profile['type'] = 'Bulk/Domestic'
                
            elif 'price_volatility_4w' in cluster_data.columns:
                volatility_mean = cluster_data['price_volatility_4w'].mean()
                if volatility_mean > df['price_volatility_4w'].mean() * 1.5:
                    print(f"   🎯 TYPE: VOLATILE/SPECULATIVE MARKET")
                    print(f"     • High price volatility")
                    print(f"     • Higher risk, potential for higher reward")
                    print(f"     • Target: Risk-tolerant traders")
                    profile['type'] = 'Volatile/Speculative'
                else:
                    print(f"   🎯 TYPE: GENERAL/AVERAGE MARKET")
                    print(f"     • Average prices and volumes")
                    print(f"     • Mixed characteristics")
                    print(f"     • Target: General market participants")
                    profile['type'] = 'General/Average'
        
        profiles.append(profile)
        
        # Show 2-3 sample records
        show_sample_records(df, cluster_id, n=2)
    
    return profiles

def visualize_clusters(df):
    """Create visualizations of cluster characteristics."""
    print(f"\n{'='*80}")
    print("📊 CLUSTER VISUALIZATIONS")
    print(f"{'='*80}")
    
    if len(df) == 0:
        print("❌ No data to visualize")
        return
    
    # Create visualization directory
    os.makedirs('cluster_visualizations', exist_ok=True)
    
    # 1. Cluster size distribution
    plt.figure(figsize=(10, 6))
    cluster_sizes = df['cluster'].value_counts().sort_index()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    bars = plt.bar(cluster_sizes.index.astype(str), cluster_sizes.values, 
                   color=colors[:len(cluster_sizes)], edgecolor='black')
    
    plt.title('ECX Market Clusters - Size Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Cluster', fontsize=12)
    plt.ylabel('Number of Records', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}\n({height/len(df)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('cluster_visualizations/cluster_sizes.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: cluster_visualizations/cluster_sizes.png")
    
    # 2. Price distribution by cluster
    if 'price_etb_per_kg' in df.columns:
        plt.figure(figsize=(12, 6))
        
        # Box plot
        cluster_data_list = [df[df['cluster'] == i]['price_etb_per_kg'] 
                           for i in sorted(df['cluster'].unique())]
        
        box = plt.boxplot(cluster_data_list, 
                         labels=[f'Cluster {i}' for i in sorted(df['cluster'].unique())],
                         patch_artist=True)
        
        # Color the boxes
        for patch, color in zip(box['boxes'], colors[:len(cluster_data_list)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        plt.title('Price Distribution by Cluster (ETB/kg)', fontsize=16, fontweight='bold')
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Price (ETB/kg)', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('cluster_visualizations/price_by_cluster.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved: cluster_visualizations/price_by_cluster.png")
    
    # 3. Volume distribution by cluster
    if 'volume_kg' in df.columns:
        plt.figure(figsize=(12, 6))
        
        # Calculate average volume per cluster
        avg_volumes = df.groupby('cluster')['volume_kg'].mean().sort_index()
        
        bars = plt.bar(avg_volumes.index.astype(str), avg_volumes.values,
                      color=colors[:len(avg_volumes)], edgecolor='black', alpha=0.8)
        
        plt.title('Average Volume by Cluster (kg)', fontsize=16, fontweight='bold')
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Average Volume (kg)', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 100,
                    f'{int(height):,} kg', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('cluster_visualizations/volume_by_cluster.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved: cluster_visualizations/volume_by_cluster.png")
    
    # 4. Commodity composition heatmap
    if 'commodity' in df.columns:
        plt.figure(figsize=(12, 8))
        
        # Create cross-tabulation
        cross_tab = pd.crosstab(df['commodity'], df['cluster'], normalize='columns') * 100
        
        # Plot heatmap
        sns.heatmap(cross_tab, annot=True, fmt='.1f', cmap='YlOrRd',
                   cbar_kws={'label': 'Percentage (%)'})
        
        plt.title('Commodity Composition by Cluster (%)', fontsize=16, fontweight='bold')
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Commodity', fontsize=12)
        plt.tight_layout()
        plt.savefig('cluster_visualizations/commodity_composition.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved: cluster_visualizations/commodity_composition.png")
    
    print(f"\n📁 All visualizations saved in: cluster_visualizations/")

def generate_cluster_report(df, profiles):
    """Generate a comprehensive cluster report."""
    print(f"\n{'='*80}")
    print("📑 GENERATING CLUSTER ANALYSIS REPORT")
    print(f"{'='*80}")
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("ECX MARKET CLUSTER ANALYSIS REPORT")
    report_lines.append("="*80)
    report_lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Total records analyzed: {len(df)}")
    report_lines.append(f"Number of clusters: {df['cluster'].nunique()}")
    report_lines.append("")
    
    # Executive Summary
    report_lines.append("1. EXECUTIVE SUMMARY")
    report_lines.append("-"*40)
    
    for profile in profiles:
        report_lines.append(f"\nCluster {profile['cluster']} ({profile.get('type', 'Unknown')}):")
        report_lines.append(f"  • Size: {profile['size']} records ({profile['proportion']:.1f}% of market)")
        report_lines.append(f"  • Type: {profile.get('type', 'Unknown')}")
    
    # Detailed Analysis
    report_lines.append("\n\n2. DETAILED CLUSTER ANALYSIS")
    report_lines.append("-"*40)
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        report_lines.append(f"\n{'#'*60}")
        report_lines.append(f"CLUSTER {cluster_id}")
        report_lines.append(f"{'#'*60}")
        
        # Size
        report_lines.append(f"\nSize: {len(cluster_data)} records")
        
        # Price statistics
        if 'price_etb_per_kg' in cluster_data.columns:
            avg_price = cluster_data['price_etb_per_kg'].mean()
            price_std = cluster_data['price_etb_per_kg'].std()
            report_lines.append(f"\nPrice Statistics (ETB/kg):")
            report_lines.append(f"  • Average: {avg_price:.2f}")
            report_lines.append(f"  • Standard Deviation: {price_std:.2f}")
            report_lines.append(f"  • Range: {cluster_data['price_etb_per_kg'].min():.2f} - "
                              f"{cluster_data['price_etb_per_kg'].max():.2f}")
        
        # Volume statistics
        if 'volume_kg' in cluster_data.columns:
            avg_volume = cluster_data['volume_kg'].mean()
            total_volume = cluster_data['volume_kg'].sum()
            report_lines.append(f"\nVolume Statistics (kg):")
            report_lines.append(f"  • Average per transaction: {avg_volume:.0f}")
            report_lines.append(f"  • Total volume: {total_volume:.0f}")
        
        # Top commodities
        if 'commodity' in cluster_data.columns:
            top_commodities = cluster_data['commodity'].value_counts().head(3)
            report_lines.append(f"\nTop Commodities:")
            for commodity, count in top_commodities.items():
                pct = (count / len(cluster_data)) * 100
                report_lines.append(f"  • {commodity}: {count} ({pct:.1f}%)")
        
        # Top seasons
        if 'season' in cluster_data.columns:
            top_seasons = cluster_data['season'].value_counts().head(3)
            report_lines.append(f"\nSeasonal Distribution:")
            for season, count in top_seasons.items():
                pct = (count / len(cluster_data)) * 100
                report_lines.append(f"  • {season}: {count} ({pct:.1f}%)")
        
        # Sample records
        report_lines.append(f"\nSample Records:")
        samples = cluster_data.head(3)
        for idx, (_, row) in enumerate(samples.iterrows(), 1):
            report_lines.append(f"\n  [{idx}] {row.get('commodity', 'Unknown')}")
            report_lines.append(f"     • Price: {row.get('price_etb_per_kg', 0):.2f} ETB/kg")
            report_lines.append(f"     • Volume: {row.get('volume_kg', 0):.0f} kg")
            report_lines.append(f"     • Warehouse: {row.get('warehouse', 'Unknown')}")
            report_lines.append(f"     • Season: {row.get('season', 'Unknown')}")
    
    # Save report
    report_text = '\n'.join(report_lines)
    
    with open('ecx_cluster_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("✅ Report saved: ecx_cluster_analysis_report.txt")
    
    # Also save as CSV summary
    summary_data = []
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        summary = {
            'cluster': cluster_id,
            'size': len(cluster_data),
            'percentage': (len(cluster_data) / len(df)) * 100
        }
        
        if 'price_etb_per_kg' in cluster_data.columns:
            summary['avg_price'] = cluster_data['price_etb_per_kg'].mean()
            summary['price_std'] = cluster_data['price_etb_per_kg'].std()
        
        if 'volume_kg' in cluster_data.columns:
            summary['avg_volume'] = cluster_data['volume_kg'].mean()
            summary['total_volume'] = cluster_data['volume_kg'].sum()
        
        if 'commodity' in cluster_data.columns:
            top_commodity = cluster_data['commodity'].mode()
            if len(top_commodity) > 0:
                summary['top_commodity'] = top_commodity.iloc[0]
                summary['top_commodity_pct'] = (cluster_data['commodity'] == top_commodity.iloc[0]).sum() / len(cluster_data) * 100
        
        summary_data.append(summary)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('ecx_cluster_summary.csv', index=False)
    print("✅ Summary saved: ecx_cluster_summary.csv")
    
    return report_text

def main():
    """Main analysis function."""
    # Load data
    df = load_clustered_data()
    if df is None:
        return
    
    # Show basic info
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   • Total records: {len(df)}")
    print(f"   • Clusters found: {sorted(df['cluster'].unique())}")
    print(f"   • Columns: {list(df.columns)}")
    
    # 1. Compare all clusters
    compare_clusters(df)
    
    # 2. Create detailed profiles
    profiles = create_cluster_profiles(df)
    
    # 3. Analyze each cluster in detail
    for cluster_id in sorted(df['cluster'].unique()):
        analyze_cluster_composition(df, cluster_id)
        show_sample_records(df, cluster_id, n=3)
    
    # 4. Create visualizations
    visualize_clusters(df)
    
    # 5. Generate report
    report = generate_cluster_report(df, profiles)
    
    print(f"\n{'='*80}")
    print("✅ CLUSTER ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    
    print(f"\n📁 OUTPUTS CREATED:")
    print(f"   1. ecx_cluster_analysis_report.txt - Detailed analysis")
    print(f"   2. ecx_cluster_summary.csv - Cluster summary data")
    print(f"   3. cluster_visualizations/ - Visualization images")
    print(f"   4. Console output above - Quick overview")
    
    print(f"\n💡 BUSINESS INSIGHTS:")
    print("   • Cluster 0: Likely premium/export market")
    print("   • Cluster 1: Likely domestic/bulk market")  
    print("   • Cluster 2: Likely volatile/speculative market")
    
    print(f"\n🎯 USE THIS INFORMATION TO:")
    print("   • Target specific clusters for business strategies")
    print("   • Understand market segmentation")
    print("   • Make data-driven decisions")
    print("   • Develop cluster-specific products/services")

if __name__ == "__main__":
    main()