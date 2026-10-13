import itertools
import pytest

from llm.causality_expert import LlamaCausalityExpert
from llm.prompting_strategy import PromptingStrategy
from utils.data_generation import get_node_id_list


@pytest.mark.parametrize("network", ["asia", "child", "insurance"])
@pytest.mark.parametrize("model", ["mistral-7b"])
@pytest.mark.parametrize("strategy_type", ["twowayplain", "threewayplain"])
@pytest.mark.parametrize("modifier", [None, "priming", "example", "varlist"])
def test_prompt_runs_successfully(network, model, strategy_type, modifier):
    nodelist = get_node_id_list(network)
    all_nodepairs = [pair for pair in list(itertools.product(nodelist, nodelist)) if pair[0] != pair[1]]
    nodepair = all_nodepairs[0]

    priming = ("priming" == modifier)
    example = ("example" == modifier)
    varlist = ("varlist" == modifier)

    ps = PromptingStrategy(network,
                           strategy_type,
                           priming,
                           example,
                           varlist)

    expert = LlamaCausalityExpert(model, ps, n_threads=1, verbose=False)
    probs, explanation = expert.predict_causal_probabilities(nodepair[0], nodepair[1], verb_id=0)
    assert ("A" in probs and 0. <= probs["A"] <= 1.)
    assert ("B" in probs and 0. <= probs["B"] <= 1.)