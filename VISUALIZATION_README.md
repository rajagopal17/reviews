# Embedding Visualization with UMAP and HDBSCAN

This program creates interactive HTML visualizations of embeddings using UMAP dimensionality reduction and HDBSCAN clustering.

## Features

- **UMAP Dimensionality Reduction**: Reduces high-dimensional embeddings to 2D and 3D for visualization
- **HDBSCAN Clustering**: Automatically discovers clusters in the embedding space
- **Interactive Charts**: 6+ interactive Plotly visualizations with hover tooltips and zoom capabilities
- **Combined Dashboard**: Single HTML page displaying all visualizations

## Installation

```bash
pip install -r requirements.txt
```

Required packages:
- umap-learn
- hdbscan
- plotly
- scikit-learn
- pandas
- numpy

## Usage

Simply run:

```bash
python visualize_embeddings.py
```

The program will:
1. Load embeddings from `embeddings.pkl`
2. Apply UMAP reduction to 2D and 3D
3. Perform HDBSCAN clustering
4. Generate 6 interactive HTML charts
5. Create a combined dashboard

## Results from Latest Run

### Clustering Statistics
- **Total Embeddings**: 101,650
- **Clusters Found**: 412
- **Clustered Points**: 66,154 (65%)
- **Noise Points**: 35,496 (35%)
- **Silhouette Score**: 0.5363 (moderate cluster quality)

### Generated Files

1. **dashboard.html** (2.3 KB)
   - Combined view of all visualizations
   - **Open this file to view everything in one place**

2. **2d_scatter.html** (5.2 MB)
   - 2D UMAP projection with color-coded clusters
   - Interactive zoom and pan
   - Hover to see text snippets

3. **3d_scatter.html** (5.2 MB)
   - 3D UMAP projection with clusters
   - Rotate, zoom, and explore in 3D
   - Interactive cluster visualization

4. **cluster_distribution.html** (4.7 MB)
   - Bar chart showing cluster sizes
   - Identifies largest and smallest clusters
   - Shows noise point count

5. **density_heatmap.html** (5.4 MB)
   - Density heatmap of cluster distribution
   - Shows concentration areas
   - Helps identify cluster overlap

6. **interactive_exploration.html** (5.0 MB)
   - Full text tooltips on hover
   - Explore individual data points
   - Color-coded by cluster

7. **cluster_statistics.html** (4.7 MB)
   - Cluster compactness metrics
   - Mean and max distances from centroids
   - Helps assess cluster quality

## How to View

1. Open `dashboard.html` in your web browser for a unified view of all charts
2. Alternatively, open individual HTML files for specific visualizations
3. All charts are interactive:
   - **Zoom**: Scroll or use zoom tools
   - **Pan**: Click and drag
   - **Hover**: See detailed information
   - **Legend**: Click to show/hide clusters

## Understanding the Visualizations

### UMAP (Uniform Manifold Approximation and Projection)
- Reduces 768-dimensional embeddings to 2D/3D
- Preserves local and global structure
- Similar items appear close together

### HDBSCAN (Hierarchical Density-Based Spatial Clustering)
- Automatically finds clusters of varying density
- Points labeled as -1 are noise (don't belong to any cluster)
- No need to specify number of clusters in advance

### Silhouette Score
- Measures how well-separated clusters are
- Range: -1 to 1
- Score of 0.5363 indicates moderate cluster separation
- Higher is better (1.0 = perfect separation)

## Customization

Edit `visualize_embeddings.py` to adjust:

```python
# UMAP parameters
n_neighbors=15,    # Local neighborhood size (5-50)
min_dist=0.1,      # Minimum distance between points (0.0-1.0)

# HDBSCAN parameters
min_cluster_size=50,  # Minimum points for a cluster
min_samples=10,       # Core point threshold
```

## Performance Notes

- Processing 101,650 embeddings takes approximately 2-5 minutes
- HTML files are 2-5 MB each for interactive features
- Sampling is used for some charts to improve rendering performance
- Charts display 2,000-5,000 points for optimal browser performance

## Tips

1. **Finding similar content**: Look for tight clusters in the 2D/3D plots
2. **Identifying outliers**: Check noise points (cluster -1)
3. **Exploring themes**: Hover over cluster regions to see what topics they contain
4. **Cluster quality**: Check cluster statistics for compactness metrics

## Example Use Cases

- Identify topic clusters in text data
- Find duplicate or near-duplicate content
- Discover semantic relationships
- Detect anomalies (noise points)
- Explore data distribution patterns

## Troubleshooting

**Issue**: Charts not loading
- **Solution**: Ensure JavaScript is enabled in your browser

**Issue**: Slow performance
- **Solution**: Reduce sample_size parameter in the code

**Issue**: Memory error
- **Solution**: Process embeddings in batches or reduce dataset size
