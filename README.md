# K-Means Image Clustering

A numerical machine-learning coursework experiment comparing centroid initialization strategies and clustering flattened 40 × 30 digit images. It uses scikit-learn KMeans one iteration at a time, compares 10 and 20 clusters, and assigns held-out samples to their nearest centroids.

## Reproduce

Install the dependencies and provide the original compatible CSV-formatted image data as `TrainData.txt` and `TestData.txt` (1,200 pixel features per row). Open `image_clustering.ipynb` in Jupyter and execute the cells in order. The data and previously saved outputs are not distributed.

The portfolio version includes a maximum iteration limit to prevent unbounded runs. The original numerical results have not been independently regenerated.
