import multiprocessing
import pickle
import time
from copy import deepcopy
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

import os
from tqdm import tqdm

from llm.prompting_strategy import PromptingStrategy
from datastorage.storage import FilePaths, EvaluationStorage
from utils.data_generation import get_true_G

"""
This script takes the probabilistic judgments output by an LLM for a particular experiment ID
and prepares the matrices of edge scores to be used by CD-UCT.
These are written under the scores/ directory under $CD_EXPERIMENT_DATA_DIR.
"""
def main(args):

    # A default score that is assigned to an edge
    # in case its value is very small, less than zero, or NaN.
    DEFAULT_SCORE = 1e-5

    fp = FilePaths(args.experiment_id, setup_directories=False)
    es = EvaluationStorage(fp)

    adf = es.get_all_evaluation_data()
    all_networks = set(adf['network'])
    all_models = set(adf['model_name'])

    for network in all_networks:
        for model in all_models:
            for verb_id, causal_verb in enumerate(PromptingStrategy.CAUSAL_VERBS):

                print(f"working with verb id {verb_id}.")

                should_incl_varlist = model.startswith("llama") # proved beneficial for LLaMA models; but not used here.
                print(f"should include varlist: {should_incl_varlist} for {model}")
                prompt_strategy = PromptingStrategy(network, strategy_type="threewayplain", include_priming=False, include_example=False, include_varlist=should_incl_varlist)
                data_df = adf[(adf["network"] == network) &
                              (adf["model_name"] == model) &
                              (adf["prompt_strategy"] == prompt_strategy.get_name()) &
                              (adf["causal_verb"] == causal_verb)]

                edge_probs_dict, edge_probs_entries = es.extract_edge_probs_dict(data_df)
                print(edge_probs_dict)
                print("=" * 20)

                true_G = get_true_G(network)
                nodes = list(true_G.nodes())

                sorted_nodes = sorted(nodes)
                assert nodes == sorted_nodes


                d = len(nodes)
                all_edge_scores = np.zeros((d, d), dtype=np.float64)

                for i, first_node in enumerate(nodes):
                    for j, second_node in enumerate(nodes):
                        if i != j:
                            if (first_node, second_node) not in edge_probs_dict:
                                print(f"Relationship ({first_node, second_node}) not found in LLM query results. Assigning default score of {DEFAULT_SCORE}.")
                            else:
                                all_edge_scores[i, j] = edge_probs_dict[(first_node, second_node)]

                all_edge_scores[np.isnan(all_edge_scores)] = DEFAULT_SCORE
                all_edge_scores[all_edge_scores < 0.] = DEFAULT_SCORE
                all_edge_scores[all_edge_scores < DEFAULT_SCORE] = DEFAULT_SCORE
                all_edge_scores[range(d), range(d)] = 0.

                storage_dir = Path(os.getenv("CD_EXPERIMENT_DATA_DIR"))
                network_scores_dir = storage_dir / "scores" / network
                network_scores_dir.mkdir(parents=True, exist_ok=True)

                scores_path = network_scores_dir / f"{model}_scores_latest_{verb_id}.npy"
                np.save(scores_path, all_edge_scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute and write LLM scores to be used as priors with CD-UCT.")
    parser.add_argument("--experiment_id", type=str, required=True)

    args = parser.parse_args()
    main(args)

