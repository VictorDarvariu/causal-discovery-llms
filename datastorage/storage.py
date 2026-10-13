import itertools
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from utils.data_generation import get_true_G


class FilePaths(object):
    """
    Simple class that encapsulates file paths for storing and retrieving experiment data.
    """

    DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"

    def __init__(self, experiment_id, setup_directories=True):
        """

        :param experiment_id: Identifier of the experiment (functions as root directory).
        :param setup_directories: Whether to create directories if they do not exist already.
        """
        self.experiment_id = experiment_id

        storage_dir = Path(os.getenv("CD_EXPERIMENT_DATA_DIR"))
        llm_expert_dir_name = "llm_expert" + "_" + experiment_id

        self.experiment_dir = Path(storage_dir) / llm_expert_dir_name
        self.tasks_dir = self.experiment_dir / "tasks"
        self.results_dir = self.experiment_dir / "results"
        self.figures_dir = self.experiment_dir / "figures"

        if setup_directories:
            for dir in [self.experiment_dir, self.tasks_dir, self.results_dir, self.figures_dir]:
                dir.mkdir(parents=True, exist_ok=True)

    def get_task_file_for_id(self, chunk_id):
        """Returns the corresponding task file associated with a chunk id.

        :param chunk_id: The id of the chunk of tasks.
        :return: Corresponding pickle file.
        """
        return self.tasks_dir / f"{chunk_id}.obj"

    def get_results_file_for_id(self, chunk_id):
        """Returns the corresponding results file associated with a chunk id.

        :param chunk_id: The id of the chunk of tasks.
        :return: Corresponding json results file.
        """
        return self.results_dir / f"{chunk_id}.json"


class EvaluationStorage(object):
    """
    Class for storing and retrieving evaluation data.
    """
    def __init__(self, file_paths):
        """

        :param file_paths: associated FilePaths from which files will be read and written.
        """
        self.file_paths = file_paths

    def get_all_evaluation_data(self):
        """
        Reads all evaluation data generated in an experiment and returns them as a pandas DataFrame.
        :return: Evaluation results as pandas DataFrame.
        """
        all_data = []

        for f in self.file_paths.results_dir.iterdir():
            if (not f.is_dir()) and f.suffix == ".json":
                # print(f"reading {f}")
                with open(f) as fh:
                    json_dict = json.load(fh)
                all_data.extend(json_dict)

        data_df = pd.DataFrame(all_data)
        return data_df

    def extract_edge_probs_dict(self, data_df):
        """
        Extracts and processes edge probabilities from raw evaluation results.
        :param data_df: pandas DataFrame of evaluation results, as returned by `get_all_evaluation_data`.
        :return: Two dictionaries containing edge probabilities. The keys are (x, y) pairs, where x and y are the variable metadata names.
        Regarding values: the first dictionary contains the probability averaged across all runs; the second contains a list with all the probabilities that were output.
        """
        probs_entries = {}
        for row in data_df.to_dict(orient="records"):
            row_cp = deepcopy(row)
            is_threeway = row_cp['prompt_strategy'].startswith("threeway")

            x, y = row_cp['x_name'], row_cp['y_name']
            p_x_y, p_y_x, p_no_rel = row_cp['p_x_y'], row_cp['p_y_x'], row_cp['p_no_rel']
            if is_threeway:
                probs_sum = p_x_y + p_y_x + p_no_rel
            else:
                probs_sum = p_x_y + p_y_x

            p_x_y_normalized = p_x_y / probs_sum
            p_y_x_normalized = p_y_x / probs_sum

            if (x, y) not in probs_entries:
                probs_entries[(x, y)] = []
            if (y, x) not in probs_entries:
                probs_entries[(y, x)] = []

            probs_entries[(x, y)].append(p_x_y_normalized)
            probs_entries[(y, x)].append(p_y_x_normalized)


        probs_dict = {k: np.mean(v) for k, v in probs_entries.items()}
        return probs_dict, probs_entries

    def compute_metrics_for_experiment(self):
        """
        Retrieves evaluation data and computes a series of metrics to be used in tables and figures.
        :return: pandas DataFrame containing metrics assessing probabilistic judgements made by LLMs for a given causal discovery experiment.
        """
        eval_data = []

        adf = self.get_all_evaluation_data()
        all_networks = set(adf['network'])
        all_models = set(adf['model_name'])
        all_ps = set(adf['prompt_strategy'])
        all_verbs = set(adf['causal_verb'])

        for network in all_networks:

            true_G = get_true_G(network)
            nodes = list(true_G.nodes())
            edges = list(true_G.edges())
            rev_edges = [(e[1], e[0]) for e in edges]

            node_pairs = [pair for pair in list(itertools.product(nodes, nodes)) if pair[0] != pair[1]]
            non_edges = [ne for ne in node_pairs if (ne not in edges and ne not in rev_edges)]

            for model in all_models:
                for prompt_strategy in all_ps:
                    for verb in all_verbs:
                        data_df = adf[(adf["network"] == network) &
                                      (adf["model_name"] == model) &
                                      (adf["prompt_strategy"] == prompt_strategy) &
                                      (adf["causal_verb"] == verb)]

                        edge_probs_dict, edge_probs_entries = self.extract_edge_probs_dict(data_df)

                        true_edge_scores = np.mean([edge_probs_dict[e] for e in edges if e in edge_probs_dict])
                        rev_edge_scores = np.mean([edge_probs_dict[e] for e in rev_edges if e in edge_probs_dict])
                        non_edge_scores = np.mean([edge_probs_dict[e] for e in non_edges if e in edge_probs_dict])

                        te_to_re_ratio = true_edge_scores / rev_edge_scores
                        te_to_ne_ratio = true_edge_scores / non_edge_scores
                        correct_orientation = np.mean([(1 if edge_probs_dict[e] > edge_probs_dict[(e[1], e[0])] else 0) for e in edges if e in edge_probs_dict and edge_probs_dict[e] != edge_probs_dict[(e[1], e[0])]])


                        disagreement = np.mean([abs(edge_probs_entries[pair][0] - edge_probs_entries[pair][1]) for pair in node_pairs])

                        first_row = data_df.iloc[0]

                        entry = {
                            "network_name": network,
                            "model_name": model,
                            "prompt_strategy": prompt_strategy,
                            "strategy_type": prompt_strategy.split("-")[0],
                            "prompt_structure": "-".join(prompt_strategy.split("-")[1:]),
                            "te_to_re_ratio": te_to_re_ratio,
                            "te_to_ne_ratio": te_to_ne_ratio,
                            "frac_correct_orientations": correct_orientation,
                            "disagreement": disagreement,

                            "is_threeway": prompt_strategy.split("-")[0] == "threewayplain",

                            "priming": first_row["priming"],
                            "example": first_row["example"],
                            "varlist": first_row["varlist"],
                            "verb_id": first_row["verb_id"],
                            "causal_verb": first_row["causal_verb"]
                        }

                        eval_data.append(entry)

        return pd.DataFrame(eval_data)