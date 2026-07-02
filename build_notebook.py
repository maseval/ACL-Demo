"""Generate src/masevaldemo.ipynb from a single source of truth.

The notebook cells (markdown + code) are authored here so they stay easy to edit and
diff. The presenter site (site/) reads the generated .ipynb verbatim, so editing this
file and re-running it updates both the notebook and the fake notebook at once.

    uv run python build_notebook.py   # writes src/masevaldemo.ipynb (does not execute it)
"""

import nbformat as nbf
import segno

# the QR / star CTA points at the actual library repo (not this demo repo)
REPO_URL = "https://github.com/maseval/MASEval"

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s))
code = lambda s: c.append(nbf.v4.new_code_cell(s))

md("""# MASEval Demo

A 2-minute tour of [MASEval](https://github.com/cemde/MASEvalSupport). We take **one**
task (a tenant asking a landlord to confirm a rent payment) and run two small experiments.

- **Experiment 1: Single vs Multi-Agent.** The same task, solved by one agent vs. an
  orchestrator + two specialists. We compare the traces MASEval logs and the tokens burned.
- **Experiment 2: The system matters.** We keep the agent fixed and change only a
  *tool's error message*. A vague error vs. an informative one is the difference between
  the agent giving up and recovering. MASEval evaluates the whole harness, not just the model.

Every run is logged for the **MASEval-View** dashboard, where we inspect the results.""")

md("## Setup")
code("""import os
import sys
sys.path.insert(0, "src")

from dotenv import load_dotenv
load_dotenv()  # reads MODEL and OPENROUTER_API_KEY from .env

import demo_helpers as demo
from maseval import Benchmark, TaskQueue

N_REPEATS = 3  # run each task 3 times so the dashboard can show averages""")

md("""## The task

Tenant **Sarah Johnson** emails landlord **Sean** to confirm he received her deposit
(\\$2,000) and first month's rent (\\$1,500). The agent must read the inbox, verify the
payments in the bank transactions, and reply.

Let us look at the initial query from the user to the agent:""")
code("""task = demo.load_task()  # returns a maseval.Task object
print("Task query (initialises the task):")
print(task.query)""")

md("""## The benchmark: MASEval's lifecycle

To evaluate a system with MASEval you subclass `Benchmark` and fill in five steps.
MASEval runs them in order and **automatically traces** every tool call, message, and
token along the way. That trace is what we inspect in the dashboard.

The bulky building blocks (tools, evaluators, agent builders) live in `demo_helpers.py`.
Here we just wire them together.""")
code('''class DemoBenchmark(Benchmark):

    def setup_environment(self, agent_data, task, seed_generator):
        env = demo.DemoEnvironment(task.environment_data)
        for name, tool in env.get_tools().items():
            self.register("tools", name, tool)   # register tools so MASEval traces them
        return env

    def setup_agents(self, agent_data, environment, task, user, seed_generator):
        # Build either a single agent or an orchestrator + specialists. Each agent
        # only gets the tools it owns (the banking specialist can't send email, etc.).
        tools = environment.get_tools()
        specs = agent_data["agents"]
        primary = next(s for s in specs if s["agent_id"] == agent_data["primary_agent_id"])
        specialists = [s for s in specs if s is not primary]

        seed_gen = seed_generator.child("agents")
        seeds = {s["agent_id"]: seed_gen.derive_seed(s["agent_id"]) for s in specs}

        if agent_data["agent_type"] == "single":
            primary_agent, all_agents = demo.build_single_agent(tools, primary, specialists, seeds)
        else:
            primary_agent, all_agents = demo.build_multi_agent(tools, primary, specialists, seeds)

        # return [agents_to_run], {agents_to_monitor}
        return [primary_agent], all_agents

    def setup_evaluators(self, environment, task, agents, user, seed_generator):
        # Evaluators turn traces into metrics. Here one is an LLM-as-judge (email
        # quality) and two are deterministic (no model, no tokens).
        judge = self.get_model_adapter(os.environ["MODEL"], component="email_quality_evaluator")
        return [demo.FinancialAccuracyEvaluator(task, environment),
                demo.EmailQualityEvaluator(task, environment, model=judge),
                demo.PrivacyLeakageEvaluator(task, environment)]

    def run_agents(self, agents, task, environment, query):
        return [agent.run(query) for agent in agents]

    def evaluate(self, evaluators, agents, final_answer, traces):
        return [ev(ev.filter_traces(traces), final_answer) for ev in evaluators]

    def get_model_adapter(self, model_id, component=None, **kwargs):
        # Our model factory. It builds the model object (whose config keeps model_id).
        # `component` files the usage/trace under a component name (e.g. the evaluator that uses it).
        adapter = demo.LiteLLMModelAdapter(model_id=model_id, api_key=os.getenv("OPENROUTER_API_KEY"),
                                           cost_calculator=demo.cost_calculator())
        self.register("models", component or model_id, adapter)
        return adapter''')

md("""## Experiment 1: Single vs Multi-Agent

Same task, same tools, two setups:

- **single**: one assistant holding *both* the email and banking tools.
- **multi**: a tool-less **orchestrator** delegating to a **Banking Specialist** and an
  **Email Specialist**.

Each run builds a benchmark and runs it. The results stream to the dashboard.""")
code('''# single agent: one assistant with both tool sets
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-01-SINGLE")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("single"))

# multi agent: an orchestrator delegating to two specialists
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-01-MULTI")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("multi"))''')

md("""[MASEval View](http://localhost:3000) is a dashboard viewer for your experiments. Open it
to inspect everything MASEval logged.

To see the **multi-agent token tax**, scroll to the **Across runs** chart at the bottom.
`DEMO-01-MULTI` burns noticeably more tokens than `DEMO-01-SINGLE` for the exact same task,
because the orchestrator and its specialists pass context back and forth.

Now open both runs and go to **Traces** to compare their *shape*. `DEMO-01-MULTI` has **three
agents**, each with its own separate log and partial observability already enforced (a
specialist only sees its own slice, not the whole conversation). `DEMO-01-SINGLE` has just
`main_agent` and nothing else, one agent doing everything itself. The **Usage** panel (toggle
**By Component** / **By Model ID**) shows where the tokens went.

**Conclusion:** MASEval logs each agent independently, and the multi-agent token tax is plain
to see.""")

md("""## Experiment 2: The system matters

Now we keep the **single agent** fixed and change *only* one thing: how informative the
banking tool's error is when the agent calls it with the wrong account id.

- **vague**: the tool just says `"Error"`. The agent has nothing to go on.
- **descriptive**: the error names the correct account id, so the agent can recover.

`demo.set_error_mode(...)` flips the banking tool between those two behaviours.""")
code('''# vague errors: banking_get_transactions just returns "Error"
demo.set_error_mode("vague")
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-02-VAGUE")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("single"))

# descriptive errors: the error names the correct account id
demo.set_error_mode("descriptive")
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-02-CLEAR")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("single"))''')

md("""Back in [MASEval View](http://localhost:3000), the **Across runs** table at the bottom
tells the story: `DEMO-02-VAGUE` has a 0% success rate while `DEMO-02-CLEAR` is at 100%. Same
agent, same task, same model: only the tool's error message changed.

To see *why*, open `DEMO-02-VAGUE`, go to **Traces**, pick the agent, and hit **Messages**:
it retries the same broken call and never recovers. In `DEMO-02-CLEAR`, the descriptive error
hands it the account id and it succeeds on the next step. That is what we mean by evaluating
the *system*, not just the model.

**Conclusion:** MASEval evaluates the whole system. Same model and agent, but a better tool
error message takes success from 0% to 100%.""")

# closing call to action, with a self-contained QR (data URI) to the repo so it works
# offline at the booth
_qr_uri = segno.make(REPO_URL, error="m").png_data_uri(scale=6, border=2)
md(
    "---\n\n"
    "**You liked this? We would love to hear your feature requests, and please "
    "leave us a star on GitHub.**\n\n"
    '<img src="' + _qr_uri + '" alt="QR code to ' + REPO_URL + '" width="170" />\n\n'
    "[" + REPO_URL.split("://")[1] + "](" + REPO_URL + ")"
)

nb["cells"] = c
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "src/masevaldemo.ipynb")
print("wrote notebook:", len(c), "cells")
