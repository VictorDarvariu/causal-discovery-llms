# Code for Large Language Models are Effective Priors for Causal Graph Discovery

This repository contains the code for the article [_Large Language Models are Effective Priors for Causal Graph Discovery_](https://doi.org/10.1098/rspa.2025.0439) by [Victor-Alexandru Darvariu](https://victor.darvariu.me), [Stephen Hailes](https://profiles.ucl.ac.uk/11262-steve-hailes) and [Mirco Musolesi](https://mircomusolesi.org), which has been accepted for publication in Proceedings of the Royal Society A subject to minor revisions. If you use this code, please consider citing [our article](https://doi.org/10.1098/rspa.2025.0439):

```
@article{darvariu2026llms,
    author = {Darvariu, Victor-Alexandru and Hailes, Stephen and Musolesi, Mirco},
    title = {Large language models are effective priors for causal graph discovery},
    journal = {Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences},
    volume = {482},
    number = {2352},
    pages = {20250439},
    year = {2026},
    month = {12},
}
```

## License
This code is licensed under the Apache 2.0 license. Consult the LICENSE file for more details.

## Prerequisites
**Please ensure that you clone this repository under the `cd-llm` root directory**, e.g. 
```
git clone git@github.com:VictorDarvariu/causal-discovery-llms.git cd-llm
```  

Currently tested on Linux and MacOS (specifically, CentOS 7.4.1708 and Mac OS Ventura 14.4.1), can also be adapted to Windows through [WSL](https://docs.microsoft.com/en-us/windows/wsl/about).

The implementation for CD-UCT should be installed following the instructions at https://github.com/VictorDarvariu/causal-discovery-mbrl. Specifically, this code relies on the discrete random variables version (`causal-discovery-dv`). 

You should also ensure you have the required dependencies for https://github.com/ggerganov/llama.cpp before attempting to install it.

## Configuration
Set the following environment variables e.g. in your `.bashrc`:

```bash
export LLM_CD_SOURCE_DIR=/home/jane/git/cd-llm # directory where this repository is stored
export LLM_STORAGE_DIR=/home/jane/models # LLM weights will be stored here
export LLM_LLAMACPP_HOME=/home/jane/local/llama.cpp # llama.cpp dependency will be installed here

export CDDV_SOURCE_DIR=/home/jane/git/causal-discovery-mbrl/code/causal-discovery-dv # directory where code for CD-UCT with discrete vars is stored
export CD_EXPERIMENT_DATA_DIR=/home/jane/experiments/causal-discovery # experiment results will be stored here.
```

## Setting up the data
Underlying datasets for all experiments are provided in the `datasets` subdirectory. To set up this data, copy the `datasets` subdirectory to `$CD_EXPERIMENT_DATA_DIR`. Paths such as `$CD_EXPERIMENT_DATA_DIR/datasets/bnlearn`, etc. should now be accessible.

## Installation

Run the `llm_setup.sh` script below to download model weights, install the llama.cpp library, and the Python virtualenv. Consult the script before running it as there may be platform-specific adjustments needed (alternative commands are supplied).

```bash
$LLM_CD_SOURCE_DIR/scripts/llm_setup.sh
```

## Running tests 

Run the following tests to check everything is set up correctly. This will run the Mistral-7B prompt for a single causal relationship using the various prompt styles for all 3 datasets.

```bash
cd $LLM_CD_SOURCE_DIR
source venv/bin/activate && python -m pytest
```

## Running experiments and plotting results

To run the standalone LLM experiments (Figure 2, Table 3):

```bash
# Full experiments as reported in the paper
$LLM_CD_SOURCE_DIR/scripts/run_experiments.sh primary setup
# Small subset of experiments useful for testing
$LLM_CD_SOURCE_DIR/scripts/run_experiments.sh primary setup --dev
# Command to run all tasks is identical regardless of whether --dev is used
$LLM_CD_SOURCE_DIR/scripts/run_experiments.sh primary run
```

The experiments are trivially parallelizable by running the tasks with different IDs on different machines. The `$LLM_CD_SOURCE_DIR/scripts/run_experiments.sh` script can be modified to e.g. submit a job to a cluster instead of running the code locally.  

To run the analysis and produce the tables and figures, run all cells in the `notebooks/llm_analysis.ipynb` notebook. The results will be generated and stored under `$CD_EXPERIMENT_DATA_DIR/llm_expert_aggregate`. Given the lack of a managed Jupyter server, the notebook can also be executed without one using `jupytext --execute notebooks/llm_analysis.ipynb` from the command line.

## Preparing priors for CD-UCT

To prepare the prior matrices for use with CD-UCT starting from these experiments, run the commands below. These will be stored under `$CD_EXPERIMENT_DATA_DIR/scores`. 

We note that "ready to use" matrices of priors are supplied in the `scores/` directory of the supplementary material, which will be released upon official publication. This gives the procedure to compute them from scratch.

```bash
# Computing standalone LLM prior scores.
# Note that this relies on the primary experiments mentioned above, which issue queries to LLMs, having been completed.
source $LLM_CD_SOURCE_DIR/venv/bin/activate
python $LLM_CD_SOURCE_DIR/write_llm_scores.py --experiment_id primary

# Computing scores for MI and MI+LLM combinations -- this is performed inside the CD-UCT discrete variables container.
# First, bring up the relevant container.
$CDDV_SOURCE_DIR/scripts/manage_container.sh up

# Run the relevant commands to compute the scores.
docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name asia --method mi"
docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name child --method mi"
docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name insurance --method mi"

docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name asia --method mi+mistral-7b"
docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name child --method mi+mistral-7b"
docker exec -it cddv-manager /bin/bash -c "python /causal-discovery-dv/cdrl/priors/compute_scores.py --instance_name insurance --method mi+mistral-7b"
```

## Running CD-UCT with specified priors

To run the CD-UCT algorithm with a specific matrix of prior edge scores, use a command such as 

```
docker exec -it cddv-manager /bin/bash -c "source activate cddv-env && python cdrl/run_causal_discovery.py \
    --dataset_file datasets/bnlearn/processed/asia-1000.csv \
    --gt_file datasets/bnlearn/processed/asia-1000-gt.npy \
    --sim_policy score \
    --scores_file scores/asia/mi+llama3-8b-instruct_scores_latest_0.npy \
    --output_directory scores_demo \
    --edge_budget 8 \
    --expansion_budget_modifier 10"
````

This will produce an output such as:

```
==================================================
Final results after construction phase:
==================================================
Score Function Value: 			-2.222
Number of Edges: 			8
True Positive Rate (TPR): 		0.250
False Discovery Rate (FDR): 		0.750
Structural Hamming Distance (SHD): 	8.000
Wrote causal discovery results to file /experiment_data/scores_demo/asia-1000_results.json.
```

You may adjust the dataset, scores matrix, and edge / MCTS budgets to suit your needs.

## Contact
If you run into any issues when using this code, please contact Victor-Alexandru Darvariu at [v.darvariu@sheffield.ac.uk](mailto:v.darvariu@sheffield.ac.uk).
