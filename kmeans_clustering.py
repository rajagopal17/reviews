import pickle
import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from collections import Counter
from tqdm import tqdm


def load_embeddings(file_path='embeddings.pkl'):
    """Load embeddings from pickle file."""
    print(f"Loading embeddings from {file_path}...")
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    print(f"Loaded {len(data)} items")

    # Extract texts and embeddings
    texts = [item['text'] for item in data]
    embeddings = np.array([item['embedding'] for item in data])

    return texts, embeddings


def apply_umap(embeddings, n_components=2, n_neighbors=15, min_dist=0.1, random_state=42):
    """Apply UMAP dimensionality reduction."""
    print(f"\nApplying UMAP reduction to {n_components}D...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        metric='cosine'
    )
    embedding_reduced = reducer.fit_transform(embeddings)
    print(f"UMAP reduction complete. Shape: {embedding_reduced.shape}")
    return embedding_reduced


def find_optimal_clusters(embeddings, k_range=range(2, 21), sample_size=10000):
    """
    Find optimal number of clusters using multiple methods.

    Args:
        embeddings: The embedding vectors
        k_range: Range of k values to test
        sample_size: Number of samples to use (for speed)

    Returns:
        Dictionary with metrics for each k value
    """
    print("\n" + "="*80)
    print("FINDING OPTIMAL NUMBER OF CLUSTERS")
    print("="*80)

    # Sample if dataset is too large
    if len(embeddings) > sample_size:
        print(f"\nSampling {sample_size} points for optimization (from {len(embeddings)} total)...")
        indices = np.random.choice(len(embeddings), sample_size, replace=False)
        embeddings_sample = embeddings[indices]
    else:
        embeddings_sample = embeddings

    metrics = {
        'k': [],
        'inertia': [],
        'silhouette': [],
        'davies_bouldin': [],
        'calinski_harabasz': []
    }

    print(f"\nTesting k values from {min(k_range)} to {max(k_range)}...")

    for k in tqdm(k_range, desc="Testing cluster counts"):
        # Fit KMeans
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings_sample)

        # Calculate metrics
        metrics['k'].append(k)
        metrics['inertia'].append(kmeans.inertia_)
        metrics['silhouette'].append(silhouette_score(embeddings_sample, labels))
        metrics['davies_bouldin'].append(davies_bouldin_score(embeddings_sample, labels))
        metrics['calinski_harabasz'].append(calinski_harabasz_score(embeddings_sample, labels))

    return metrics


def create_elbow_plot(metrics):
    """Create elbow plot showing inertia vs k."""
    print("\n1. Creating Elbow Method plot...")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=metrics['inertia'],
        mode='lines+markers',
        name='Inertia (WCSS)',
        line=dict(color='blue', width=3),
        marker=dict(size=10)
    ))

    # Calculate the rate of change to highlight elbow
    inertias = np.array(metrics['inertia'])
    rate_of_change = np.diff(inertias)

    # Find potential elbow (maximum rate of change decrease)
    elbow_idx = np.argmax(np.abs(np.diff(rate_of_change))) + 1
    elbow_k = metrics['k'][elbow_idx]

    fig.add_vline(
        x=elbow_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Potential Elbow: k={elbow_k}",
        annotation_position="top"
    )

    fig.update_layout(
        title='Elbow Method: Finding Optimal k<br><sub>Look for the "elbow" where inertia starts decreasing more slowly</sub>',
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Inertia (Within-Cluster Sum of Squares)',
        width=1200,
        height=600,
        hovermode='x unified'
    )

    return fig, elbow_k


def create_silhouette_plot(metrics):
    """Create plot showing silhouette score vs k."""
    print("2. Creating Silhouette Score plot...")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=metrics['silhouette'],
        mode='lines+markers',
        name='Silhouette Score',
        line=dict(color='green', width=3),
        marker=dict(size=10),
        fill='tozeroy'
    ))

    # Find best k (maximum silhouette score)
    best_idx = np.argmax(metrics['silhouette'])
    best_k = metrics['k'][best_idx]
    best_score = metrics['silhouette'][best_idx]

    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Best k={best_k} (score={best_score:.3f})",
        annotation_position="top"
    )

    fig.update_layout(
        title='Silhouette Score Method: Finding Optimal k<br><sub>Higher score indicates better-defined clusters (max = 1.0)</sub>',
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Silhouette Score',
        width=1200,
        height=600,
        hovermode='x unified'
    )

    return fig, best_k


def create_davies_bouldin_plot(metrics):
    """Create plot showing Davies-Bouldin index vs k."""
    print("3. Creating Davies-Bouldin Index plot...")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=metrics['davies_bouldin'],
        mode='lines+markers',
        name='Davies-Bouldin Index',
        line=dict(color='orange', width=3),
        marker=dict(size=10)
    ))

    # Find best k (minimum Davies-Bouldin index)
    best_idx = np.argmin(metrics['davies_bouldin'])
    best_k = metrics['k'][best_idx]
    best_score = metrics['davies_bouldin'][best_idx]

    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Best k={best_k} (score={best_score:.3f})",
        annotation_position="top"
    )

    fig.update_layout(
        title='Davies-Bouldin Index Method: Finding Optimal k<br><sub>Lower score indicates better cluster separation (min = 0)</sub>',
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Davies-Bouldin Index',
        width=1200,
        height=600,
        hovermode='x unified'
    )

    return fig, best_k


def create_calinski_harabasz_plot(metrics):
    """Create plot showing Calinski-Harabasz score vs k."""
    print("4. Creating Calinski-Harabasz Score plot...")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=metrics['calinski_harabasz'],
        mode='lines+markers',
        name='Calinski-Harabasz Score',
        line=dict(color='purple', width=3),
        marker=dict(size=10),
        fill='tozeroy'
    ))

    # Find best k (maximum Calinski-Harabasz score)
    best_idx = np.argmax(metrics['calinski_harabasz'])
    best_k = metrics['k'][best_idx]
    best_score = metrics['calinski_harabasz'][best_idx]

    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Best k={best_k} (score={best_score:.1f})",
        annotation_position="top"
    )

    fig.update_layout(
        title='Calinski-Harabasz Score Method: Finding Optimal k<br><sub>Higher score indicates better-defined clusters</sub>',
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Calinski-Harabasz Score',
        width=1200,
        height=600,
        hovermode='x unified'
    )

    return fig, best_k


def create_combined_metrics_plot(metrics):
    """Create combined plot showing all metrics normalized."""
    print("5. Creating Combined Metrics Comparison plot...")

    # Normalize all metrics to 0-1 range for comparison
    def normalize(values, inverse=False):
        values = np.array(values)
        if inverse:
            values = 1 / (1 + values)  # For metrics where lower is better
        min_val, max_val = values.min(), values.max()
        if max_val - min_val == 0:
            return values
        return (values - min_val) / (max_val - min_val)

    fig = go.Figure()

    # Silhouette (higher is better)
    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=normalize(metrics['silhouette']),
        mode='lines+markers',
        name='Silhouette (normalized)',
        line=dict(width=2)
    ))

    # Davies-Bouldin (lower is better, so invert)
    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=normalize(metrics['davies_bouldin'], inverse=True),
        mode='lines+markers',
        name='Davies-Bouldin (normalized, inverted)',
        line=dict(width=2)
    ))

    # Calinski-Harabasz (higher is better)
    fig.add_trace(go.Scatter(
        x=metrics['k'],
        y=normalize(metrics['calinski_harabasz']),
        mode='lines+markers',
        name='Calinski-Harabasz (normalized)',
        line=dict(width=2)
    ))

    fig.update_layout(
        title='Combined Metrics Comparison<br><sub>All metrics normalized to 0-1 range for easy comparison</sub>',
        xaxis_title='Number of Clusters (k)',
        yaxis_title='Normalized Score (Higher = Better)',
        width=1200,
        height=600,
        hovermode='x unified',
        legend=dict(x=0.7, y=0.95)
    )

    return fig


def create_kmeans_2d_plot(embedding_2d, kmeans_labels, texts, optimal_k, sample_size=5000):
    """Create 2D scatter plot with K-means clusters."""
    print(f"\n6. Creating K-means 2D scatter plot (k={optimal_k})...")

    # Sample for visualization
    if len(texts) > sample_size:
        indices = np.random.choice(len(texts), sample_size, replace=False)
        embedding_2d_sample = embedding_2d[indices]
        kmeans_labels_sample = kmeans_labels[indices]
        texts_sample = [texts[i] for i in indices]
    else:
        embedding_2d_sample = embedding_2d
        kmeans_labels_sample = kmeans_labels
        texts_sample = texts

    df = pd.DataFrame({
        'x': embedding_2d_sample[:, 0],
        'y': embedding_2d_sample[:, 1],
        'cluster': kmeans_labels_sample,
        'text': [t[:100] + '...' if len(t) > 100 else t for t in texts_sample]
    })

    fig = px.scatter(
        df, x='x', y='y', color='cluster',
        hover_data=['text'],
        title=f'K-means Clustering (k={optimal_k}) - 2D UMAP Projection',
        labels={'x': 'UMAP Dimension 1', 'y': 'UMAP Dimension 2', 'cluster': 'Cluster'},
        color_continuous_scale='Turbo'
    )

    fig.update_traces(marker=dict(size=5, opacity=0.7))
    fig.update_layout(width=1200, height=800)

    return fig


def create_kmeans_cluster_distribution(kmeans_labels):
    """Create bar chart showing K-means cluster sizes."""
    print("7. Creating K-means cluster distribution chart...")

    cluster_counts = Counter(kmeans_labels)
    clusters = sorted(cluster_counts.keys())
    counts = [cluster_counts[c] for c in clusters]

    df = pd.DataFrame({
        'Cluster': [f'Cluster {c}' for c in clusters],
        'Count': counts
    })

    fig = px.bar(
        df, x='Cluster', y='Count',
        title='K-means Cluster Size Distribution',
        labels={'Count': 'Number of Points'},
        color='Count',
        color_continuous_scale='Viridis'
    )

    fig.update_layout(width=1200, height=600)

    return fig


def main():
    print("="*80)
    print("K-MEANS CLUSTERING WITH OPTIMAL K SELECTION")
    print("="*80)

    # Load embeddings
    texts, embeddings = load_embeddings('embeddings.pkl')

    # Apply UMAP for visualization
    embedding_2d = apply_umap(embeddings, n_components=2)

    # Find optimal number of clusters
    metrics = find_optimal_clusters(embedding_2d, k_range=range(2, 31), sample_size=10000)

    # Create optimization plots
    print("\n" + "="*80)
    print("CREATING OPTIMIZATION VISUALIZATIONS")
    print("="*80)

    figures = []

    # 1. Elbow Method
    fig1, elbow_k = create_elbow_plot(metrics)
    figures.append(('kmeans_elbow_method.html', fig1))

    # 2. Silhouette Score
    fig2, silhouette_k = create_silhouette_plot(metrics)
    figures.append(('kmeans_silhouette_score.html', fig2))

    # 3. Davies-Bouldin Index
    fig3, db_k = create_davies_bouldin_plot(metrics)
    figures.append(('kmeans_davies_bouldin.html', fig3))

    # 4. Calinski-Harabasz Score
    fig4, ch_k = create_calinski_harabasz_plot(metrics)
    figures.append(('kmeans_calinski_harabasz.html', fig4))

    # 5. Combined Metrics
    fig5 = create_combined_metrics_plot(metrics)
    figures.append(('kmeans_combined_metrics.html', fig5))

    # Determine optimal k (majority vote or silhouette)
    print("\n" + "="*80)
    print("OPTIMAL K RECOMMENDATIONS")
    print("="*80)
    print(f"Elbow Method suggests: k = {elbow_k}")
    print(f"Silhouette Score suggests: k = {silhouette_k}")
    print(f"Davies-Bouldin Index suggests: k = {db_k}")
    print(f"Calinski-Harabasz Score suggests: k = {ch_k}")

    # Use silhouette score as the primary metric
    optimal_k = silhouette_k
    print(f"\n>>> Using optimal k = {optimal_k} (based on Silhouette Score)")

    # Apply K-means with optimal k
    print("\n" + "="*80)
    print(f"APPLYING K-MEANS WITH k={optimal_k}")
    print("="*80)

    print(f"\nFitting K-means with k={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(embedding_2d)

    # Calculate final metrics
    final_silhouette = silhouette_score(embedding_2d, kmeans_labels)
    final_db = davies_bouldin_score(embedding_2d, kmeans_labels)
    final_ch = calinski_harabasz_score(embedding_2d, kmeans_labels)

    print(f"\nFinal Clustering Metrics:")
    print(f"  Silhouette Score: {final_silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {final_db:.4f}")
    print(f"  Calinski-Harabasz Score: {final_ch:.1f}")

    cluster_counts = Counter(kmeans_labels)
    print(f"\nCluster Distribution:")
    for cluster_id in sorted(cluster_counts.keys()):
        print(f"  Cluster {cluster_id}: {cluster_counts[cluster_id]} points")

    # Create K-means visualization
    print("\n" + "="*80)
    print("CREATING K-MEANS VISUALIZATIONS")
    print("="*80)

    # 6. K-means 2D scatter
    fig6 = create_kmeans_2d_plot(embedding_2d, kmeans_labels, texts, optimal_k)
    figures.append(('kmeans_2d_scatter.html', fig6))

    # 7. Cluster distribution
    fig7 = create_kmeans_cluster_distribution(kmeans_labels)
    figures.append(('kmeans_cluster_distribution.html', fig7))

    # Save all figures
    print("\n" + "="*80)
    print("SAVING HTML FILES")
    print("="*80)

    for filename, fig in figures:
        fig.write_html(filename)
        print(f"Saved: {filename}")

    # Create dashboard
    print("\n8. Creating K-means dashboard...")

    dashboard_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>K-means Clustering Dashboard</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 20px;
                background-color: #f5f5f5;
            }}
            h1 {{
                color: #333;
                text-align: center;
            }}
            .summary {{
                background-color: white;
                padding: 20px;
                margin: 20px 0;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .summary h2 {{
                color: #444;
                margin-top: 0;
            }}
            .metric {{
                display: inline-block;
                margin: 10px 20px;
                padding: 15px;
                background-color: #e8f4f8;
                border-radius: 5px;
            }}
            .metric-label {{
                font-size: 14px;
                color: #666;
            }}
            .metric-value {{
                font-size: 24px;
                font-weight: bold;
                color: #2196F3;
            }}
            .chart-container {{
                background-color: white;
                margin: 20px 0;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .chart-title {{
                color: #555;
                margin-bottom: 10px;
            }}
            iframe {{
                border: none;
                width: 100%;
            }}
            .recommendation {{
                background-color: #fff3cd;
                border-left: 4px solid #ffc107;
                padding: 15px;
                margin: 20px 0;
            }}
        </style>
    </head>
    <body>
        <h1>K-means Clustering Analysis Dashboard</h1>

        <div class="summary">
            <h2>Optimal K Selection Summary</h2>
            <div class="recommendation">
                <strong>Recommended k = {optimal_k}</strong> (based on Silhouette Score method)
            </div>
            <div class="metric">
                <div class="metric-label">Elbow Method</div>
                <div class="metric-value">k = {elbow_k}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Silhouette Score</div>
                <div class="metric-value">k = {silhouette_k}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Davies-Bouldin</div>
                <div class="metric-value">k = {db_k}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Calinski-Harabasz</div>
                <div class="metric-value">k = {ch_k}</div>
            </div>
        </div>

        <div class="summary">
            <h2>Final Clustering Metrics (k={optimal_k})</h2>
            <div class="metric">
                <div class="metric-label">Silhouette Score</div>
                <div class="metric-value">{final_silhouette:.4f}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Davies-Bouldin Index</div>
                <div class="metric-value">{final_db:.4f}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Calinski-Harabasz Score</div>
                <div class="metric-value">{final_ch:.1f}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Total Points</div>
                <div class="metric-value">{len(embeddings):,}</div>
            </div>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">1. Elbow Method</h2>
            <p>Look for the "elbow" point where the rate of inertia decrease slows down.</p>
            <iframe src="kmeans_elbow_method.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">2. Silhouette Score Method</h2>
            <p>Higher scores indicate better-defined clusters. Optimal k has the maximum score.</p>
            <iframe src="kmeans_silhouette_score.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">3. Davies-Bouldin Index</h2>
            <p>Lower scores indicate better cluster separation. Optimal k has the minimum score.</p>
            <iframe src="kmeans_davies_bouldin.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">4. Calinski-Harabasz Score</h2>
            <p>Higher scores indicate better-defined clusters. Optimal k has the maximum score.</p>
            <iframe src="kmeans_calinski_harabasz.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">5. Combined Metrics Comparison</h2>
            <p>All metrics normalized for easy comparison. Look for peaks in the curves.</p>
            <iframe src="kmeans_combined_metrics.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">6. Final K-means Clustering (k={optimal_k})</h2>
            <p>2D UMAP projection showing the final cluster assignments.</p>
            <iframe src="kmeans_2d_scatter.html" height="850"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">7. Cluster Size Distribution</h2>
            <p>Distribution of points across the {optimal_k} clusters.</p>
            <iframe src="kmeans_cluster_distribution.html" height="650"></iframe>
        </div>

        <div class="summary">
            <h2>How to Interpret the Results</h2>
            <ul>
                <li><strong>Elbow Method:</strong> Find the k where adding more clusters doesn't significantly reduce inertia</li>
                <li><strong>Silhouette Score:</strong> Choose k with the highest score (closer to 1.0 = better separation)</li>
                <li><strong>Davies-Bouldin Index:</strong> Choose k with the lowest score (closer to 0 = better separation)</li>
                <li><strong>Calinski-Harabasz:</strong> Choose k with the highest score (higher = more defined clusters)</li>
            </ul>
        </div>
    </body>
    </html>
    """

    with open('kmeans_dashboard.html', 'w', encoding='utf-8') as f:
        f.write(dashboard_html)

    print("Saved: kmeans_dashboard.html")

    print("\n" + "="*80)
    print("K-MEANS ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nGenerated {len(figures)} visualizations + 1 dashboard")
    print(f"Optimal k selected: {optimal_k}")
    print("\nOpen 'kmeans_dashboard.html' in your browser to view all results")


if __name__ == "__main__":
    main()
