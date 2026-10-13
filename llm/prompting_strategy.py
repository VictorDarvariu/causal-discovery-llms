import os
from pathlib import Path
from string import Template

import pandas as pd

from utils.data_generation import get_codebook_by_network_name, get_node_id_list, get_codebook_from_files


class PromptingStrategy(object):
    """
    Class that encapsulates the logic of how the prompt is constructed.
    This is determined by various "traits".
    Refer to the paper for explanations and examples of the different traits.
    """

    # Different causal verbs are used to induce stochasticity in LLM outputs
    # so that analyses are statistically reliable.
    CAUSAL_VERBS = [
        "causes",
        "provokes",
        "triggers",
        "leads to",
        "induces",
        "results in",
        "brings about",
        "yields",
        "generates",
        "initiates",
        "produces",
        "stimulates",
        "instigates",
        "fosters",
        "engenders",
        "promotes",
        "catalyzes",
        "gives rise to",
        "spurs",
        "sparks"
    ]
    NUM_CAUSAL_VERBS = len(CAUSAL_VERBS)

    def __init__(self, network, strategy_type, include_priming, include_example, include_varlist, codebook_file=None, domain_file=None):
        """

        :param network: name of the dataset on which causal discovery is performed. corresponding files must exist in networks/ and codebooks/ directories.
        :param strategy_type: Type of strategy, currently one of ["twowayplain", "threewayplain"]. The latter means P(no direct relationship) is also a possibility.
        :param include_priming: boolean that determines whether to include the priming trait.
        :param include_example: boolean that determines whether to include the example trait.
        :param include_varlist: boolean that determines whether to include the variable list trait.

        :param codebook_file: pathlib Path to codebook file. If None, will be loaded from codebooks/ source directory.
        :param include_varlist: pathlib Path to domain description file. If None, will be loaded from codebooks/ source directory.
        """
        self.network = network
        self.strategy_type = strategy_type
        self.include_priming = include_priming
        self.include_example = include_example
        self.include_varlist = include_varlist

        self.codebook_file = codebook_file
        self.domain_file = domain_file

        self.strategy_name = self.get_name()
        self.root_dir = Path(os.getenv("LLM_CD_SOURCE_DIR"))

        self.load_prompt_templates()
        self.load_codebooks()



    def assemble_prompt(self, x, y, verb_id):
        """
        Assembles the prompt depending on the configured traits.
        :param x: Integer node identifier for variable x.
        :param y: Integer node identifier for variable y.
        :param verb_id: Identifier of the causal verb.
        :return: string corresponding to the prompt that will be issued to the LLM.
        """
        prompt = ""
        causal_verb = self.CAUSAL_VERBS[verb_id]

        if self.include_priming:
            priming_part = Template(self.priming_prompt).substitute({"domain": self.domain_description})
            prompt += priming_part + "\n\n"

        if self.include_example:
            prompt += Template(self.example_prompt).substitute({"verb": causal_verb}) + "\n\n"

        if self.include_varlist:
            varlist_str = ",\n".join([meta.strip() for meta in self.varmetas_dict.values()])
            varlist_str += ".\n"
            prompt += Template(self.varlist_prompt).substitute({"varlist": varlist_str})


        query = Template(self.query_prompt).substitute({
            "xvar": self.varmetas_dict[x],
            "yvar": self.varmetas_dict[y],
            "verb": causal_verb
        })

        prompt += query

        return prompt

    def get_stop_tokens(self):
        """
        Tokens that, when encountered, stop the LLM inference process.
        """
        return ["User:", "Among"]

    def is_twoway(self):
        return self.strategy_type.startswith("twoway")


    def is_threeway(self):
        return self.strategy_type.startswith("threeway")


    def load_codebooks(self):
        """
        Loads the corresponding metadata under codebooks/ from disk.
        This consists of the domain description, variable names and their descriptions.
        """
        if self.codebook_file is None and self.domain_file is None:
            self.codebook_df, self.domain_description = get_codebook_by_network_name(self.network)
        else:
            self.codebook_df, self.domain_description = get_codebook_from_files(self.codebook_file, self.domain_file)


        self.nodelist = get_node_id_list(self.network, (self.codebook_df, self.domain_description))
        self.varnames_dict, self.varmetas_dict = {}, {}
        for row in self.codebook_df.itertuples(index=False):
            self.varnames_dict[row.node] = row.var_name
            self.varmetas_dict[row.node] = row.var_description


    def load_prompt_templates(self):
        """
        Loads the corresponding templates under prompts/templates/ from disk.
        """
        query_prompt_file = self.root_dir / "prompts" / "templates" / f"{self.strategy_type}-query.txt"
        priming_prompt_file = self.root_dir / "prompts" / "templates" / f"{self.strategy_type}-priming.txt"
        example_prompt_file = self.root_dir / "prompts" / "templates" / f"{self.strategy_type}-example.txt"
        varlist_prompt_file = self.root_dir / "prompts" / "templates" / f"{self.strategy_type}-varlist.txt"

        with open(query_prompt_file) as fh:
            self.query_prompt = fh.read()

        with open(priming_prompt_file) as fh:
            self.priming_prompt = fh.read()

        with open(example_prompt_file) as fh:
            self.example_prompt = fh.read()

        with open(varlist_prompt_file) as fh:
            self.varlist_prompt = fh.read()

    def get_name(self):
        """
        Returns a "name" for the strategy that is used as an identifier when analysing experiment data.
        """
        strategy_name = self.strategy_type
        strategy_name += f"-{'w' if self.include_priming else 'n'}pr"
        strategy_name += f"-{'w' if self.include_example else 'n'}ex"
        strategy_name += f"-{'w' if self.include_varlist else 'n'}vl"
        return strategy_name