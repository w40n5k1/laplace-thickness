"""
PNG2binary_mask.py
by Bruno Mota
metaBIO lab


Cluster the colors of a PNG image in RGB space, find the largest N clusters,
and output one CSV mask per cluster.

Usage:
    py PNG2binary_mask.py <file>.png

Dependencies:
    pip install pillow numpy scikit-learn
"""

import sys
import os
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

# Number of clusters to output
TOP_N = 5

def main():
    if len(sys.argv) != 2:
        print("Usage: py PNG2binary_mask.py <file>.png")
        sys.exit(1)

    input_path = sys.argv[1]
    if not os.path.isfile(input_path):
        print(f"Error: file '{input_path}' not found.")
        sys.exit(1)

    # Load image as RGB
    img = Image.open(input_path).convert("RGB")
    arr = np.array(img)
    H, W, _ = arr.shape

    # Flatten pixels to (num_pixels, 3)
    pixels = arr.reshape(-1, 3).astype(np.float32)

    # Choose number of clusters for KMeans
    # We can over-cluster to allow finer grouping, then pick top N
    n_clusters = max(TOP_N, 10)  # at least TOP_N, maybe more
    print(f"Clustering {H*W} pixels into {n_clusters} clusters...")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixels)

    # Count pixels per cluster
    counts = np.bincount(labels)
    # Sort clusters by size
    top_cluster_indices = np.argsort(-counts)[:TOP_N]

    print(f"Top {TOP_N} clusters by size:")
    for rank, ci in enumerate(top_cluster_indices, start=1):
        center_color = tuple(map(int, kmeans.cluster_centers_[ci]))
        print(f"{rank}: cluster {ci}, size={counts[ci]}, center={center_color}")

    # Base name without extension
    base_name = os.path.splitext(os.path.basename(input_path))[0]

    # Output binary masks for top clusters
    labels_2d = labels.reshape(H, W)
    for rank, ci in enumerate(top_cluster_indices, start=1):
        mask_bool = (labels_2d == ci)
        mask_int = mask_bool.astype(int)
        out_path = f"{base_name}_{rank}.csv"
        np.savetxt(out_path, mask_int, fmt="%d", delimiter=",")
        print(f"Saved mask for cluster {ci} to {out_path}")

if __name__ == "__main__":
    main()