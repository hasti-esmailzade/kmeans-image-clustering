import json
import unittest
from pathlib import Path
import numpy as np

class ClusteringTests(unittest.TestCase):
    def test_separated_clusters(self):
        cells = json.loads(Path(__file__).with_name("image_clustering.ipynb").read_text())["cells"]
        env = {"plot_centroids": lambda _: None}
        for i in (0, 3):
            exec("".join(cells[i]["source"]), env)
        points = np.array([[0., 0.], [0., 1.], [10., 10.], [10., 11.]])
        centroids, _ = env["adaptive_kmeans"](points, points[[0, 2]], 2)
        np.testing.assert_allclose(centroids, [[0., .5], [10., 10.5]])
