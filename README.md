# MASEval Demo

A ~2-minute, runnable demo of [MASEval](https://github.com/maseval/MASEval) for the
ACL 2026 Demo track. We run one task, a tenant asking a landlord to confirm a rent payment,
in two ways:

- **Experiment 1: Single vs Multi-Agent.** Same task, one agent versus an orchestrator plus
  two specialists. Compare the traces MASEval logs and the tokens each burns.
- **Experiment 2: the *system* matters.** Keep the agent fixed and change only a tool's
  *error message*. A vague error makes the agent give up; an informative one lets it recover.
  MASEval evaluates the whole harness, not just the model.

MASEval logs every run, and you can open it in the **MASEval-View** dashboard.

There are two ways to run this demo:

- **Presenter mode** replays pre-recorded runs. Use it for talks. No API key needed.
- **Live mode** actually executes the agents. Needs an OpenRouter key.

## Layout

This repo holds the notebook. The dashboard lives next to it:

```
Repositories/
├── MASEvalDemo/         <- you are here (notebook + helpers)
└── MASEval-View-Demo/   <- the dashboard (Next.js)
```

The demo installs `maseval` from a pinned GitHub commit. See [`pyproject.toml`](pyproject.toml).

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)**: Python package manager (`brew install uv`)
- **Node.js 20+ and npm**: for the dashboard (`brew install node`)
- **[just](https://github.com/casey/just)**: task runner (`brew install just`)

These `brew` commands are for macOS. On other platforms, check each tool's own install
instructions.

## Setup

Clone this repo and the dashboard side by side, then install:

```bash
mkdir -p ~/Repositories && cd ~/Repositories       # or wherever you keep code
git clone https://github.com/maseval/ACL-Demo.git MASEvalDemo
git clone https://github.com/maseval/MASEval-View-Demo.git
cd MASEvalDemo
just install        # Python deps (incl. dev) + the dashboard's npm packages
```

## Presenter mode

This is what you run at a conference. Nothing executes for real, so there is no `.env`, no
OpenRouter key, and no risk from the room's Wi-Fi. The presenter (`just site`) looks like the
notebook is running live. It drives the **real** dashboard from real logfiles.

Start both servers, each in its own terminal:

```bash
just site           # the presenter at http://localhost:5005
just dashboard      # the real dashboard at http://localhost:3000 (watches ./logs/)
```

See [`site/README.md`](site/README.md) for how it works.

### Day-of checklist

1. **Start both servers before the talk** (after `just install`). Use `just site` and
   `just dashboard`, not the live-mode commands.

2. **Present from a clean browser profile.** It should not be signed into personal accounts,
   and it should have no extensions, notifications, or autofill that could pop up mid-talk.

3. **Bookmark every tab you'll show, in order**, in a dedicated folder, so one click reopens
   any tab that closes live:

   - Presenter Notebook: <http://localhost:5005>
   - `MASEval-View` Dashboard: <http://localhost:3000>
   - `MASEval` Documentation: <https://maseval.readthedocs.io/en/stable/>
   - `MASEval` GitHub: <https://github.com/maseval/MASEval>
   - `MASEval` Project Page: <https://maseval.github.io/MASEval/>

   Once the folder is ready, you can reopen the whole set at once and never fumble with a
   terminal in front of the audience.

## Live mode

This actually executes the agents, costs OpenRouter tokens, and regenerates the dashboard run
folders. Use it for development and to refresh the logs. It needs an OpenRouter key.

Create your `.env` from the template and fill in your key:

```bash
cp .env.example .env
```

`.env` needs two values:

```bash
OPENROUTER_API_KEY=sk-or-...           # an OpenRouter key (use a spend-capped one for demos)
MODEL=openrouter/openai/gpt-4o-mini    # any OpenRouter model with solid tool-calling
```

Open the notebook and run all cells (~2 min):

```bash
just lab            # opens Jupyter Lab on the notebook
```

To run it headlessly instead:

```bash
just run
```

Then view the runs in a second terminal:

```bash
just dashboard      # serves http://localhost:3000 against the dynamic ./logs/
```

Open <http://localhost:3000> and explore `DEMO-01-SINGLE`, `DEMO-01-MULTI`, `DEMO-02-VAGUE`,
`DEMO-02-CLEAR`. You get full traces, messages, evaluations, and token usage.

## All tasks

Run `just` in the terminal to list all recipes, or open the `justfile`.