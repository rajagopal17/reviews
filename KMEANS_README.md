# K-means Clustering with Optimal K Selection

This program performs K-means clustering on embeddings with comprehensive analysis to determine the optimal number of clusters using multiple validation methods.

## Features

- **Multiple Optimization Methods**: Tests 4 different methods to find optimal k
- **Visual Analysis**: 7+ interactive charts showing how to choose the best k
- **Automated Selection**: Recommends optimal k based on multiple metrics
- **Comprehensive Metrics**: Evaluates clustering quality with multiple scores

## Installation

```bash
pip install -r requirements.txt
```

Required packages already in requirements.txt:
- scikit-learn
- umap-learn
- plotly
- pandas
- numpy
- tqdm

## Usage

Simply run:

```bash
python kmeans_clustering.py
```

The program will:
1. Load embeddings from `embeddings.pkl`
2. Apply UMAP reduction to 2D
3. Test k values from 2 to 30
4. Generate optimization visualizations
5. Select optimal k
6. Apply K-means with optimal k
7. Create clustering visualizations

## Optimization Methods

### 1. Elbow Method
- **Metric**: Inertia (Within-Cluster Sum of Squares)
- **Goal**: Find the "elbow" where adding clusters gives diminishing returns
- **How to read**: Look for the k where the curve bends (elbow point)

### 2. Silhouette Score
- **Range**: -1 to 1
- **Goal**: Maximize (higher = better cluster separation)
- **Interpretation**:
  - 0.7-1.0: Strong structure
  - 0.5-0.7: Reasonable structure
  - 0.25-0.5: Weak structure
  - < 0.25: No substantial structure

### 3. Davies-Bouldin Index
- **Range**: 0 to ∞
- **Goal**: Minimize (lower = better cluster separation)
- **Interpretation**: Measures average similarity between clusters

### 4. Calinski-Harabasz Score
- **Range**: 0 to ∞
- **Goal**: Maximize (higher = more defined clusters)
- **Interpretation**: Ratio of between-cluster to within-cluster dispersion

## Results from Latest Run

### Dataset Information
- **Total Embeddings**: 101,650
- **Sample Size for Optimization**: 10,000 (for speed)
- **K Range Tested**: 2 to 30

### Optimal K Recommendations

| Method | Recommended k | Reasoning |
|--------|--------------|-----------|
| Elbow Method | k = 4 | Identified elbow point in inertia curve |
| Silhouette Score | k = 2 | Maximum silhouette score |
| Davies-Bouldin Index | k = 7 | Minimum DB index |
| Calinski-Harabasz | k = 30 | Maximum CH score |

**Final Selection**: k = 2 (based on Silhouette Score method)

### Final Clustering Metrics (k=2)
- **Silhouette Score**: 0.3874 (weak-moderate structure)
- **Davies-Bouldin Index**: 0.9980 (good separation)
- **Calinski-Harabasz Score**: 71,119.9 (well-defined clusters)

### Cluster Distribution
- **Cluster 0**: 54,527 points (53.6%)
- **Cluster 1**: 47,123 points (46.4%)

## Generated Visualizations

### 1. kmeans_elbow_method.html
Shows inertia vs k with marked elbow point. Use this to identify where adding more clusters stops being beneficial.

### 2. kmeans_silhouette_score.html
Shows silhouette score vs k with marked optimal point. Higher scores indicate better-separated clusters.

### 3. kmeans_davies_bouldin.html
Shows Davies-Bouldin index vs k with marked optimal point. Lower scores indicate better cluster quality.

### 4. kmeans_calinski_harabasz.html
Shows Calinski-Harabasz score vs k with marked optimal point. Higher scores indicate more defined clusters.

### 5. kmeans_combined_metrics.html
All metrics normalized and overlaid for easy comparison. Look for consensus across methods.

### 6. kmeans_2d_scatter.html
2D UMAP projection showing the final cluster assignments with the optimal k.

### 7. kmeans_cluster_distribution.html
Bar chart showing how many points belong to each cluster.

### 8. kmeans_dashboard.html
**Main file** - Combined dashboard with all visualizations and summary statistics.

## How to Determine Optimal K

The program uses multiple methods because different methods may suggest different k values:

1. **Conservative Approach**: Use the lowest k suggested (simplest model)
2. **Silhouette Approach**: Use k with highest silhouette score (best separation)
3. **Consensus Approach**: Look for k values suggested by multiple methods
4. **Domain Knowledge**: Consider what makes sense for your data

In this implementation, **Silhouette Score** is used as the primary metric.

## Understanding the Results

### Why k=2?

The silhouette score suggests k=2, which indicates the data naturally forms two broad groups. This might mean:
- The questions fall into two main categories
- The embedding space has a binary structure
- The data might be better served by hierarchical clustering

### Why Different Methods Disagree?

- **Elbow (k=4)**: Suggests a small number of interpretable groups
- **Silhouette (k=2)**: Indicates only 2 well-separated clusters
- **Davies-Bouldin (k=7)**: Balances intra-cluster compactness and inter-cluster separation
- **Calinski-Harabasz (k=30)**: Tends to favor more clusters for large datasets

This disagreement is normal and shows why multiple methods are important!

## Customization

Edit `kmeans_clustering.py` to adjust:

```python
# K range to test
k_range=range(2, 31)  # Tests k from 2 to 30

# Sample size for optimization
sample_size=10000  # Number of points to use for testing

# Choose primary metric
# Options: 'silhouette_k', 'elbow_k', 'db_k', 'ch_k'
optimal_k = silhouette_k  # Line 274
```

## Performance

- **Optimization Phase**: ~45 seconds (testing 29 k values on 10,000 points)
- **Final Clustering**: ~5-10 seconds (clustering all 101,650 points)
- **Total Runtime**: ~2-3 minutes including UMAP and visualization generation

## Tips for Interpretation

1. **Look at all methods**: Don't rely on just one optimization metric
2. **Consider domain knowledge**: What number of clusters makes sense for your data?
3. **Check cluster sizes**: Ensure clusters aren't too small or imbalanced
4. **Visualize results**: Use the 2D scatter plot to see if clusters are well-separated
5. **Iterate**: Try k values near the optimum to see how results change

## Comparison with HDBSCAN

| Aspect | K-means | HDBSCAN |
|--------|---------|---------|
| Cluster Count | Fixed (you choose k) | Automatic |
| Shape | Spherical | Any shape |
| Noise Handling | Assigns all points | Marks outliers as noise |
| Speed | Fast | Slower |
| Best For | Well-separated, spherical clusters | Varying density, irregular shapes |

**From our data**:
- K-means (k=2): 2 clusters, all points assigned
- HDBSCAN: 412 clusters + 35,496 noise points

This suggests the data has complex structure that K-means (especially with k=2) oversimplifies.

## Recommendations

For this dataset, consider:
1. **Using k=7-10**: Middle ground between different methods
2. **Hierarchical clustering**: To explore nested structure
3. **HDBSCAN**: Better for discovering natural groupings (already implemented in visualize_embeddings.py)
4. **Manual inspection**: Look at cluster contents to validate

## How to View

Open **`kmeans_dashboard.html`** in your web browser to see all visualizations and metrics in one place!
