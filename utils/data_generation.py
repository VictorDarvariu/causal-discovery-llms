import os
import warnings
from pathlib import Path

import bnlearn as bn
import networkx as nx
import pandas as pd


def get_source_directory():
    """
    Returns the source directory for the project.
    """
    root_dir = Path(os.getenv("LLM_CD_SOURCE_DIR"))
    return root_dir


def get_codebook_by_network_name(network_name):
    """
    Load codebook for a known given network by network name.
    :param network_name: Name of the network.
    :return: pandas DataFrame with variable name and description; domain description string.
    """
    root_dir = get_source_directory()
    codebook_df = pd.read_csv(root_dir / 'codebooks' / (network_name + '.csv'))
    domain_description_file = root_dir / 'codebooks' / f"{network_name}-domain.txt"
    with open(domain_description_file) as fh:
        domain_description = fh.read()

    return codebook_df, domain_description


def get_codebook_from_files(codebook_file, domain_file):
    """
    Load codebook for a given network from pre-specified files.
    :param codebook_file: .csv file containing codebook.
    :param domain_file: plaintext file with textual description of the domain.
    :return: pandas DataFrame with variable name and description; domain description string.
    """
    codebook_df = pd.read_csv(codebook_file)
    with open(domain_file) as fh:
        domain_description = fh.read()

    return codebook_df, domain_description


def get_node_id_list(network_name, codebook=None):
    """
    Get the node list for a given network.
    :param network_name: Name of the network.
    :param codebook: Metadata codebook for the network; will be loaded from disk if not supplied.
    :return: List of integer node IDs as specified in the codebook.
    """
    if codebook is None:
         codebook = get_codebook_by_network_name(network_name)

    cdf, dd = codebook
    nodelist = sorted(list(cdf['node']))
    return nodelist

def order_graph(graph):
    """
    Reorder the nodes in a networkx DiGraph by their keys.
    :param graph: networkx DiGraph
    :return:networkx DiGraph with relabeled nodes.
    """
    H = nx.DiGraph()
    H.add_nodes_from(sorted(graph.nodes(data=True)))
    H.add_edges_from(graph.edges(data=True))
    return H

def get_true_G(network_name):
    """
    Retrieve the true Bayesian network structure.
    :param network_name: Name of the network.
    :return: networkx DiGraph with node names as labels.
    """
    bn_path = str(get_source_directory() / "networks" / f"{network_name}.bif")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*")
        model = bn.import_DAG(bn_path, verbose=0)

    G = nx.from_pandas_adjacency(model["adjmat"].astype(int), create_using=nx.DiGraph)
    # Label nodes in causal graph with their names
    nx.relabel_nodes(G, dict(zip(range(len(G.nodes())), model["adjmat"].columns)))
    # Relabel nodes so that they are ordered alphabetically
    G = order_graph(G)
    return G