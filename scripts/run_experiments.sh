#! /bin/bash
expId=$1
expWhat=$2

echo "Running with experiment suffix $expId."

source $LLM_CD_SOURCE_DIR/venv/bin/activate

if [[ $expWhat == "setup" ]]; then
    python $LLM_CD_SOURCE_DIR/setup_experiments.py --which primary --experiment_id ${expId} $3
    taskCount=$(cat $CD_EXPERIMENT_DATA_DIR/llm_expert_${expId}/tasks/tasks.count | tr -d '\n')
    echo "Created ${taskCount} tasks."
else
    taskCount=$(cat $CD_EXPERIMENT_DATA_DIR/llm_expert_${expId}/tasks/tasks.count | tr -d '\n')
    for i in $(seq 1 $taskCount); do
      (python $LLM_CD_SOURCE_DIR/tasks.py --experiment_id ${expId} --task_id $i) &
    done
    echo "Launched ${taskCount} tasks."
fi

