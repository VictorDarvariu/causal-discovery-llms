import argparse
import json
import pickle
import sys
import time
from pathlib import Path

from tqdm import tqdm

from datastorage.storage import FilePaths
from llm.causality_expert import LlamaCausalityExpert
from llm.prompting_strategy import PromptingStrategy

d = Path(__file__).resolve().parents[1]
sys.path.append(str(d.absolute()))

class RunLLMTask(object):
    """
    Represents a unit of execution for the experiments.
    """
    def __init__(self, task_id, args_chunk, file_paths):
        """
        :param task_id: Identifier of the task.
        :param args_chunk: Subset of all the combinations of conditions that forms the experiment.
        :param file_paths: FilePaths instance.
        """
        self.task_id = task_id
        self.args_chunk = args_chunk
        self.file_paths = file_paths

    def run(self):
        results_file = self.file_paths.get_results_file_for_id(self.task_id)
        if results_file.exists():
            print(f"not running task with id {self.task_id} as results file already found.")
            return
        else:
            print(f"running task with id {self.task_id}.")

        local_results = []

        first_args = self.args_chunk[0]
        priming = ("priming" == first_args.modifier)
        example = ("example" == first_args.modifier)
        varlist = ("varlist" == first_args.modifier)


        ps = PromptingStrategy(first_args.network,
                               first_args.strategy_type,
                                priming,
                                example,
                                varlist)

        expert = LlamaCausalityExpert(first_args.model_name, ps, n_threads=1, verbose=first_args.verbose)

        for args in tqdm(self.args_chunk, disable=(not first_args.verbose)):
            probs, explanation = expert.predict_causal_probabilities(args.x, args.y, args.verb_id)
            result_entry = {
                "network": args.network,
                "model_name": args.model_name,
                "prompt_strategy": ps.get_name(),
                "x": args.x,
                "x_name": ps.varnames_dict[args.x],
                "x_meta": ps.varmetas_dict[args.x],
                "y": args.y,
                "y_name": ps.varnames_dict[args.y],
                "y_meta": ps.varmetas_dict[args.y],
                "p_x_y": probs["A"],
                "p_y_x": probs["B"],
                "p_no_rel": probs["C"] if (ps.is_threeway() and "C" in probs) else -1.,
                "explanation": explanation.strip().replace("\n", " "),
                "epoch_completed": time.time(),
                "priming": priming,
                "example": example,
                "varlist": varlist,
                "verb_id": args.verb_id,
                "causal_verb": ps.CAUSAL_VERBS[args.verb_id]
            }

            local_results.append(result_entry)


        with open(results_file, "w") as fh:
            json.dump(local_results, fh, indent=4, sort_keys=True)

def main():
    parser = argparse.ArgumentParser(description="Run a given task.")
    parser.add_argument("--experiment_id", required=True, help="experiment id to use")
    parser.add_argument("--task_id", type=str, required=True, help="Task id to run. Must have already been generated.")

    args = parser.parse_args()

    fp = FilePaths(args.experiment_id, setup_directories=False)
    task_file = fp.get_task_file_for_id(args.task_id)
    with open(task_file, 'rb') as fh:
        task = pickle.load(fh)

    task.run()



if __name__ == "__main__":
    main()

