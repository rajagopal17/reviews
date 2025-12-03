import pickle
import numpy as np
import umap
import hdbscan
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import silhouette_score
import pandas as pd
from collections import Counter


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


def apply_hdbscan(embeddings, min_cluster_size=50, min_samples=10):
    """Apply HDBSCAN clustering."""
    print(f"\nApplying HDBSCAN clustering...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean'
    )
    cluster_labels = clusterer.fit_predict(embeddings)

    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = list(cluster_labels).count(-1)

    print(f"Clustering complete!")
    print(f"  Number of clusters: {n_clusters}")
    print(f"  Noise points: {n_noise}")
    print(f"  Clustered points: {len(cluster_labels) - n_noise}")

    return cluster_labels, clusterer


def create_2d_scatter_plot(embedding_2d, cluster_labels, texts, sample_size=5000):
    """Create 2D scatter plot with clusters."""
    print("\n1. Creating 2D scatter plot...")

    # Sample data if too large
    if len(texts) > sample_size:
        indices = np.random.choice(len(texts), sample_size, replace=False)
        embedding_2d_sample = embedding_2d[indices]
        cluster_labels_sample = cluster_labels[indices]
        texts_sample = [texts[i] for i in indices]
    else:
        embedding_2d_sample = embedding_2d
        cluster_labels_sample = cluster_labels
        texts_sample = texts

    # Create DataFrame
    df = pd.DataFrame({
        'x': embedding_2d_sample[:, 0],
        'y': embedding_2d_sample[:, 1],
        'cluster': cluster_labels_sample,
        'text': [t[:100] + '...' if len(t) > 100 else t for t in texts_sample]
    })

    fig = px.scatter(
        df, x='x', y='y', color='cluster',
        hover_data=['text'],
        title='2D UMAP Projection with HDBSCAN Clusters',
        labels={'x': 'UMAP Dimension 1', 'y': 'UMAP Dimension 2', 'cluster': 'Cluster'},
        color_continuous_scale='Viridis'
    )

    fig.update_traces(marker=dict(size=5, opacity=0.7))
    fig.update_layout(width=1200, height=800)

    return fig


def create_3d_scatter_plot(embedding_3d, cluster_labels, texts, sample_size=5000):
    """Create 3D scatter plot with clusters."""
    print("2. Creating 3D scatter plot...")

    # Sample data if too large
    if len(texts) > sample_size:
        indices = np.random.choice(len(texts), sample_size, replace=False)
        embedding_3d_sample = embedding_3d[indices]
        cluster_labels_sample = cluster_labels[indices]
        texts_sample = [texts[i] for i in indices]
    else:
        embedding_3d_sample = embedding_3d
        cluster_labels_sample = cluster_labels
        texts_sample = texts

    # Create DataFrame
    df = pd.DataFrame({
        'x': embedding_3d_sample[:, 0],
        'y': embedding_3d_sample[:, 1],
        'z': embedding_3d_sample[:, 2],
        'cluster': cluster_labels_sample,
        'text': [t[:100] + '...' if len(t) > 100 else t for t in texts_sample]
    })

    fig = px.scatter_3d(
        df, x='x', y='y', z='z', color='cluster',
        hover_data=['text'],
        title='3D UMAP Projection with HDBSCAN Clusters',
        labels={'x': 'UMAP Dim 1', 'y': 'UMAP Dim 2', 'z': 'UMAP Dim 3', 'cluster': 'Cluster'},
        color_continuous_scale='Plasma'
    )

    fig.update_traces(marker=dict(size=3, opacity=0.6))
    fig.update_layout(width=1200, height=800)

    return fig


def create_cluster_distribution_chart(cluster_labels):
    """Create bar chart showing cluster sizes."""
    print("3. Creating cluster distribution chart...")

    cluster_counts = Counter(cluster_labels)

    # Separate noise from clusters
    clusters = sorted([k for k in cluster_counts.keys() if k != -1])
    counts = [cluster_counts[c] for c in clusters]

    if -1 in cluster_counts:
        clusters.append('Noise')
        counts.append(cluster_counts[-1])

    df = pd.DataFrame({
        'Cluster': [f'Cluster {c}' if c != 'Noise' else c for c in clusters],
        'Count': counts
    })

    fig = px.bar(
        df, x='Cluster', y='Count',
        title='Cluster Size Distribution',
        labels={'Count': 'Number of Points'},
        color='Count',
        color_continuous_scale='Blues'
    )

    fig.update_layout(width=1200, height=600)

    return fig


def create_cluster_heatmap(embedding_2d, cluster_labels):
    """Create density heatmap of clusters."""
    print("4. Creating cluster density heatmap...")

    # Filter out noise points
    mask = cluster_labels != -1
    embedding_filtered = embedding_2d[mask]
    cluster_filtered = cluster_labels[mask]

    df = pd.DataFrame({
        'x': embedding_filtered[:, 0],
        'y': embedding_filtered[:, 1],
        'cluster': cluster_filtered
    })

    fig = px.density_heatmap(
        df, x='x', y='y',
        title='Cluster Density Heatmap (2D UMAP Space)',
        labels={'x': 'UMAP Dimension 1', 'y': 'UMAP Dimension 2'},
        color_continuous_scale='Hot'
    )

    fig.update_layout(width=1200, height=800)

    return fig


def create_interactive_exploration_plot(embedding_2d, cluster_labels, texts, sample_size=2000):
    """Create interactive plot with text tooltips for exploration."""
    print("5. Creating interactive exploration plot...")

    # Sample data for better performance
    if len(texts) > sample_size:
        indices = np.random.choice(len(texts), sample_size, replace=False)
        embedding_2d_sample = embedding_2d[indices]
        cluster_labels_sample = cluster_labels[indices]
        texts_sample = [texts[i] for i in indices]
    else:
        embedding_2d_sample = embedding_2d
        cluster_labels_sample = cluster_labels
        texts_sample = texts

    # Create color mapping for clusters
    unique_clusters = sorted(set(cluster_labels_sample))
    colors = px.colors.qualitative.Plotly * (len(unique_clusters) // len(px.colors.qualitative.Plotly) + 1)

    fig = go.Figure()

    for i, cluster in enumerate(unique_clusters):
        mask = cluster_labels_sample == cluster
        cluster_name = f'Cluster {cluster}' if cluster != -1 else 'Noise'

        fig.add_trace(go.Scatter(
            x=embedding_2d_sample[mask, 0],
            y=embedding_2d_sample[mask, 1],
            mode='markers',
            name=cluster_name,
            marker=dict(size=6, opacity=0.6, color=colors[i]),
            text=[texts_sample[j] for j in range(len(texts_sample)) if mask[j]],
            hovertemplate='<b>%{text}</b><br>Cluster: ' + cluster_name + '<extra></extra>'
        ))

    fig.update_layout(
        title='Interactive Exploration: Hover to See Full Text',
        xaxis_title='UMAP Dimension 1',
        yaxis_title='UMAP Dimension 2',
        width=1200,
        height=800,
        hovermode='closest'
    )

    return fig


def create_cluster_statistics_chart(embedding_2d, cluster_labels):
    """Create chart showing cluster statistics."""
    print("6. Creating cluster statistics chart...")

    clusters = sorted(set(cluster_labels))
    cluster_stats = []

    for cluster in clusters:
        if cluster == -1:
            continue

        mask = cluster_labels == cluster
        cluster_points = embedding_2d[mask]

        # Calculate statistics
        centroid = cluster_points.mean(axis=0)
        distances = np.linalg.norm(cluster_points - centroid, axis=1)

        cluster_stats.append({
            'Cluster': f'Cluster {cluster}',
            'Size': mask.sum(),
            'Mean Distance from Centroid': distances.mean(),
            'Std Distance': distances.std(),
            'Max Distance': distances.max()
        })

    df = pd.DataFrame(cluster_stats)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df['Cluster'],
        y=df['Mean Distance from Centroid'],
        name='Mean Distance',
        marker_color='lightblue'
    ))

    fig.add_trace(go.Scatter(
        x=df['Cluster'],
        y=df['Max Distance'],
        name='Max Distance',
        mode='markers+lines',
        marker=dict(size=10, color='red'),
        yaxis='y2'
    ))

    fig.update_layout(
        title='Cluster Compactness Statistics',
        xaxis_title='Cluster',
        yaxis_title='Mean Distance from Centroid',
        yaxis2=dict(title='Max Distance', overlaying='y', side='right'),
        width=1200,
        height=600
    )

    return fig


def main():
    print("="*80)
    print("EMBEDDING VISUALIZATION WITH UMAP AND HDBSCAN")
    print("="*80)

    # Load embeddings
    texts, embeddings = load_embeddings('embeddings.pkl')

    # Apply UMAP for 2D
    embedding_2d = apply_umap(embeddings, n_components=2)

    # Apply UMAP for 3D
    embedding_3d = apply_umap(embeddings, n_components=3)

    # Apply HDBSCAN clustering on 2D UMAP
    cluster_labels, clusterer = apply_hdbscan(embedding_2d)

    # Calculate silhouette score (excluding noise points)
    mask = cluster_labels != -1
    if mask.sum() > 0:
        silhouette_avg = silhouette_score(embedding_2d[mask], cluster_labels[mask])
        print(f"\nSilhouette Score: {silhouette_avg:.4f}")

    # Create visualizations
    print("\n" + "="*80)
    print("CREATING INTERACTIVE VISUALIZATIONS")
    print("="*80)

    figures = []

    # 1. 2D Scatter Plot
    fig1 = create_2d_scatter_plot(embedding_2d, cluster_labels, texts)
    figures.append(('2d_scatter.html', fig1))

    # 2. 3D Scatter Plot
    fig2 = create_3d_scatter_plot(embedding_3d, cluster_labels, texts)
    figures.append(('3d_scatter.html', fig2))

    # 3. Cluster Distribution
    fig3 = create_cluster_distribution_chart(cluster_labels)
    figures.append(('cluster_distribution.html', fig3))

    # 4. Density Heatmap
    fig4 = create_cluster_heatmap(embedding_2d, cluster_labels)
    figures.append(('density_heatmap.html', fig4))

    # 5. Interactive Exploration
    fig5 = create_interactive_exploration_plot(embedding_2d, cluster_labels, texts)
    figures.append(('interactive_exploration.html', fig5))

    # 6. Cluster Statistics
    fig6 = create_cluster_statistics_chart(embedding_2d, cluster_labels)
    figures.append(('cluster_statistics.html', fig6))

    # Save all figures
    print("\n" + "="*80)
    print("SAVING HTML FILES")
    print("="*80)

    for filename, fig in figures:
        fig.write_html(filename)
        print(f"Saved: {filename}")

    # Create a combined dashboard
    print("\n7. Creating combined dashboard...")

    # Create HTML with all charts
    dashboard_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Embedding Visualization Dashboard</title>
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
        </style>
    </head>
    <body>
        <h1>Embedding Visualization Dashboard</h1>
        <p style="text-align: center; color: #666;">
            UMAP Dimensionality Reduction + HDBSCAN Clustering<br>
            Total Embeddings: {len(texts)} | Clusters: {len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)}
        </p>

        <div class="chart-container">
            <h2 class="chart-title">1. 2D UMAP Projection</h2>
            <iframe src="2d_scatter.html" height="850"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">2. 3D UMAP Projection</h2>
            <iframe src="3d_scatter.html" height="850"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">3. Cluster Size Distribution</h2>
            <iframe src="cluster_distribution.html" height="650"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">4. Cluster Density Heatmap</h2>
            <iframe src="density_heatmap.html" height="850"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">5. Interactive Exploration (Hover for Text)</h2>
            <iframe src="interactive_exploration.html" height="850"></iframe>
        </div>

        <div class="chart-container">
            <h2 class="chart-title">6. Cluster Statistics</h2>
            <iframe src="cluster_statistics.html" height="650"></iframe>
        </div>
    </body>
    </html>
    """

    with open('dashboard.html', 'w', encoding='utf-8') as f:
        f.write(dashboard_html)

    print("Saved: dashboard.html")

    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE!")
    print("="*80)
    print(f"\nGenerated {len(figures)} individual charts + 1 combined dashboard")
    print("\nOpen 'dashboard.html' in your browser to view all visualizations")
    print("\nIndividual files:")
    for filename, _ in figures:
        print(f"  - {filename}")


if __name__ == "__main__":
    main()
