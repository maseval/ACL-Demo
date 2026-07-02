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

> **If you are starting the demo, first press "Reset" in the top right corner.**

This notebook is a **4-minute tour of what MASEval lets you do**. It runs two tiny toy
experiments on a single task. Each experiment reaches one small conclusion about
multi-agent systems. The experiments themselves are deliberately simple. The real point is
the workflow they show off: run a system, let MASEval trace every step, then evaluate the
whole thing in a dashboard.

This demonstration uses two webpages:

- **`masevaldemo.ipynb`** (this website) with the notebook to run the experiment.
- **`MASEval View`** with a dashboard to view results. This is a dumbed down version of a
  real dashboard under development. Stay tuned!

### The task both experiments use

Tenant **Sarah Johnson** emails landlord **Sean** to confirm he received her deposit
(2,000 USD) and first month's rent (1,500 USD). The agent must read the inbox, check the
bank transactions, and reply.

- **Experiment 1: Single vs Multi-Agent.** One agent versus an orchestrator plus two
  specialists, on the same task. We compare their traces and their token use.
- **Experiment 2: The system matters.** We hold the agent fixed and change only one tool's
  error message. Success goes from 0% to 100%.""")

md("""## Setup

*You do NOT need to understand this cell to follow the experiment. Run it and move on, or
skim it if you are curious.*""")
code("""import os
import sys
sys.path.insert(0, "src")

from dotenv import load_dotenv
load_dotenv()  # reads MODEL and OPENROUTER_API_KEY from .env

import demo_helpers as demo
from maseval import Benchmark, TaskQueue

N_REPEATS = 3  # run each task 3 times so the dashboard can show averages""")

md("""## The task

Run the cell to see the exact query the user sends the agent.""")
code("""task = demo.load_task()  # returns a maseval.Task object
print("Task query (initialises the task):")
print(task.query)""")

md("""## Defining the Benchmark in MASEval

*You do NOT need to understand this cell either. It wires up MASEval's five lifecycle
steps so it can trace every tool call, message, and token. Run it and move on, or read it
if you want to see how a benchmark is defined.*

To evaluate a system with MASEval you subclass `Benchmark` and fill in five steps. The
bulky building blocks (tools, evaluators, agent builders) live in `demo_helpers.py`, so
here we just wire them together.""")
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

- **single**: one assistant that holds *both* the email and banking tools.
- **multi**: a tool-less **orchestrator** that delegates to a **Banking Specialist** and an
  **Email Specialist**.

Run the cell below. Each run streams its results to the dashboard.""")
code('''# single agent: one assistant with both tool sets
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-01-SINGLE")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("single"))

# multi agent: an orchestrator delegating to two specialists
benchmark = DemoBenchmark(seed=42, n_task_repeats=N_REPEATS,
                          callbacks=[demo.result_logger("DEMO-01-MULTI")])
benchmark.run(tasks=TaskQueue([task]), agent_data=demo.load_config("multi"))''')

md("""### Let us look at the results!

**-> For the dashboard, go to the `MASEval View` tab, or <a href="http://localhost:3000"
target="_blank" rel="noopener">click here to open it</a>.**

**Compare the traces.** First we see how MASEval logs traces. In the `MASEval View` tab, open
a run's traces:

1. In the **Runs** table, click on `DEMO-01-MULTI`, the id of one of our runs.
2. On the right-hand side, in the **Tasks** section, click on `email_banking`, the one task
   we ran.
3. Open the **Traces** panel.

`DEMO-01-MULTI` shows **three separate agents**, each with its own log and its own partial
view. Now go back with `Runs` in the top left corner and repeat for `DEMO-01-SINGLE`. It
just shows `main_agent`, which does everything itself.

Now that we understand what MASEval logs, let us see how efficient the multi-agent setup is.

**The multi-agent token tax.** On the home page, scroll to the **Across Runs** chart at the
bottom. `DEMO-01-MULTI` burns noticeably more tokens than `DEMO-01-SINGLE` for the exact same
task, because the orchestrator and its specialists pass context back and forth.

**Conclusion:** MASEval logs each agent independently, and the multi-agent token tax is easy
to see in the Usage statistics.""")

md("""## Experiment 2: The system matters

Now we keep the **single agent** fixed and change *only* one thing: how informative the
banking tool's error is when the agent calls it with the wrong account id.

- **vague**: the tool just returns `"Error"`. The agent has nothing to go on.
- **descriptive**: the error names the correct account id, so the agent can recover.

`demo.set_error_mode(...)` flips the banking tool between those two behaviours. Run the cell
below.""")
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

md("""### What happened

**-> Switch back to the `MASEval View` tab, or <a href="http://localhost:3000"
target="_blank" rel="noopener">click here to open it</a>.**

**The result.** In the **Across runs** table at the bottom, `DEMO-02-VAGUE` has a 0% success
rate and `DEMO-02-CLEAR` is at 100%. Same agent, same task, same model. Only the tool's
error message changed.

**Why.** Open the `DEMO-02-VAGUE` traces the same way as before (**Runs** table, then the
`email_banking` task, then the **Traces** panel), pick the agent, and hit **Messages**. It
retries the same broken call and never recovers. In `DEMO-02-CLEAR`, the descriptive error
hands it the account id and it succeeds on the next step.

**Conclusion:** One better tool error message took success from 0% to 100%. This is what we
mean by *the system matters*. MASEval makes these effects visible and helps you experiment!""")

# closing call to action, with a self-contained QR (data URI) to the repo so it works
# offline at the booth
_qr_uri = segno.make(REPO_URL, error="m").png_data_uri(scale=6, border=2)
md(
    "---\n\n"
    "**You liked this? We would love to hear your feature requests, and please "
    "leave us a star on GitHub.**\n\n"
    '<img src="' + _qr_uri + '" alt="QR code to ' + REPO_URL + '" width="170" />\n\n'
    '<a href="' + REPO_URL + '" target="_blank" rel="noopener">'
    + REPO_URL.split("://")[1] + "</a>"
)

nb["cells"] = c
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "src/masevaldemo.ipynb")
print("wrote notebook:", len(c), "cells")
