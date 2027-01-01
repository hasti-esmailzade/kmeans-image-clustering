# K-Means Image Clustering

[![CI](https://github.com/hasti-esmailzade/kmeans-image-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/hasti-esmailzade/kmeans-image-clustering/actions/workflows/ci.yml)

A numerical machine-learning coursework experiment comparing centroid initialization strategies and clustering flattened 40 × 30 digit images. It uses scikit-learn KMeans one iteration at a time, compares 10 and 20 clusters, and assigns held-out samples to their nearest centroids.

## Reproduce

Install the dependencies and provide the original compatible CSV-formatted image data as `TrainData.txt` and `TestData.txt` (1,200 pixel features per row). Open `image_clustering.ipynb` in Jupyter and execute the cells in order. The data and previously saved outputs are not distributed.

The portfolio version includes a maximum iteration limit to prevent unbounded runs. All code cells were rerun using the original 20,000 × 1,200 training matrix and 13 × 1,200 test matrix. All seven clustering configurations produced 13 assignments. No ground-truth evaluation labels were available. Random initialization is seeded; plotting is optional.

To run the notebook without Jupyter: `python run_notebook.py /path/to/data`.

## Quantitative evaluation

20,000 training images, 13 held-out images; silhouette estimated on 1,000 training samples. Distortion is the mean squared Euclidean distance to the assigned centroid.

| Configuration | Train distortion | Test distortion | Silhouette |
|---|---:|---:|---:|
| k10 random pixels | 89.40 | 94.89 | 0.086 |
| k10 random rows | 90.66 | 96.91 | 0.079 |
| k10 block means | 90.05 | 97.92 | 0.080 |
| k10 selected rows | 89.40 | 94.77 | 0.086 |
| k20 random pixels | 80.00 | 84.73 | 0.076 |
| k20 random rows | 80.30 | 82.73 | 0.074 |
| k20 block means | 80.25 | 85.43 | 0.074 |

Lower distortion for 20 clusters is expected with more centroids and does not establish better semantic clustering. Silhouette values are low and the test set is very small. There are no labels for accuracy assessment.

[Full metrics and cluster sizes](results/metrics.json). Reproduce: `python evaluate.py /path/to/data`.
