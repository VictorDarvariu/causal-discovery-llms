import os
import sys
sys.path.append(os.getenv("LLM_CD_SOURCE_DIR"))

import itertools
import pickle
from copy import deepcopy
import argparse

from datastorage.storage import FilePaths
from llm.prompting_strategy import PromptingStrategy
from tasks import RunLLMTask
from utils.data_generation import get_node_id_list

base_experiment_conditions = {
    "primary": {
        "networks": ["asia", "child", "insurance"],
        "models": ["mistral-7b"],
        "strategy_types" : ["twowayplain", "threewayplain"],
        "modifiers": [None, "priming", "example", "varlist"],
    },
}

def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def create_and_store_tasks(args):
    """
    Create and store (via pickling) the tasks that will be executed as part of a given experiment.
    """
    fp = FilePaths(args.experiment_id)
    task_chunks = []

    for network in base_experiment_conditions[args.which]["networks"]:
        for model_name in base_experiment_conditions[args.which]["models"]:
            for strategy_type in base_experiment_conditions[args.which]["strategy_types"]:
                for modifier in base_experiment_conditions[args.which]["modifiers"]:
                    uniform_tasks = []

                    if args.dev:
                        verb_ids = [0]
                    elif "verb_id" in args and args.verb_id is not None:
                        verb_ids = [args.verb_id]
                    else:
                        verb_ids = list(range(args.verb_id_start, args.verb_id_end))

                    nodelist = get_node_id_list(network)
                    nodepairs = [pair for pair in list(itertools.product(nodelist, nodelist)) if pair[0] != pair[1]]
                    if args.dev:
                        nodepairs = [nodepairs[0]]

                    for x, y in nodepairs:
                        for verb_id in verb_ids:
                            args_cp = deepcopy(args)

                            args_cp.network = network
                            args_cp.model_name = model_name
                            args_cp.strategy_type = strategy_type
                            args_cp.modifier = modifier

                            args_cp.x = x
                            args_cp.y = y
                            args_cp.verb_id = verb_id

                            uniform_tasks.append(args_cp)

                    uniform_chunks = list(chunks(uniform_tasks, args.chunk_size))
                    task_chunks.extend(uniform_chunks)

                    print(f"adding {len(uniform_chunks)} chunks with sizes " + ",".join([str(len(chunk)) for chunk in uniform_chunks]))


    count_file = fp.tasks_dir / f"tasks.count"

    count_file_out = open(count_file, 'w')
    count_file_out.write(f'{len(task_chunks)}\n')
    count_file_out.close()


    chunk_id = 1
    for chunk in task_chunks:

        task = RunLLMTask(chunk_id, chunk, fp)

        out_file = fp.get_task_file_for_id(chunk_id)
        with open(out_file, 'wb') as fh:
            pickle.dump(task, fh)

        chunk_id += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run LLM inference.")
    parser.add_argument("--experiment_id", type=str, required=True)
    parser.add_argument("--which", type=str, required=True, choices=["primary"])

    parser.add_argument("--chunk_size", type=int, help="Number of causal relationships to group in a single task.", required=False, default=250)

    parser.add_argument("--verb_id", type=int, help="Causal verb to use.", required=False)
    parser.add_argument("--verb_id_start", type=int, help="Verb ID to start from.", required=False, default=0)
    parser.add_argument("--verb_id_end", type=int, help="Verb ID to end (exclusive).", required=False, default=PromptingStrategy.NUM_CAUSAL_VERBS)

    parser.add_argument("--verbose", action='store_true', help="Use verbose output.")
    parser.add_argument("--dev", action='store_true', help="Whether to run a single inference instead of all node pairs (useful for profiling and testing).")


    args = parser.parse_args()
    create_and_store_tasks(args)

