#! /usr/bin/python

# jposuper.py - Find superclusters of haloes


import pandas as pd
import numpy as np
import argparse
from scipy.spatial import cKDTree
import networkx as nx

def supercluster_friends_of_friends(halodata, linking_length, minsize=10):
    """
    Find superclusters of haloes using the friends-of-friends algorithm.

    Parameters:
    - halodata: DataFrame containing halo positions
    - linking_length: distance threshold for linking haloes into superclusters

    Returns:
    - DataFrame with an additional 'cluster_id' column indicating supercluster membership
    """
    positions = halodata[['x', 'y', 'z']].values  # Assuming the columns are named 'x', 'y', 'z'

    # Build a KD-tree for efficient neighbor searching
    tree = cKDTree(positions)
    
    # 2. Identify all "friendship" pairs
    # Returns pairs of indices that are within the linking_length
    pairs = tree.query_pairs(r=linking_length)
    
    # 3. Build a graph of connections
    G = nx.Graph()
    G.add_nodes_from(range(len(positions)))
    G.add_edges_from(pairs)
    
    # 4. Extract connected components (clusters)
    clusters = list(nx.connected_components(G))

# 5. Filter and Label
    halodata['cluster_id'] = -1  # Default value for noise/unclustered
    
    current_cluster_id = 0
    for nodes in clusters:
        # Apply the "more than 10 items" rule
        if len(nodes) >= minsize:
            halodata.loc[list(nodes), 'cluster_id'] = current_cluster_id
            current_cluster_id += 1
            
    print(halodata)
    return halodata



def main():
    parser = argparse.ArgumentParser(description="Find superclusters of haloes")
    parser.add_argument("halofile", help="File containing halo data")
    parser.add_argument("--linking_length", type=float, default=0.2, help="Linking length for friends-of-friends algorithm")
    args = parser.parse_args()

    # Load halo data
    print(f"Loading halo catalogue from {args.halofile}...")
    halodata = pd.read_csv(args.halofile)


    # Find superclusters using friends-of-friends algorithm
    superclusters = supercluster_friends_of_friends(halodata, args.linking_length)

    # Output results
    print(f"Found {len(superclusters)} superclusters.")
    for i, cluster in enumerate(superclusters):
        print(f"Supercluster {i}: {len(cluster)} haloes")



if __name__ == "__main__":
    main()
        