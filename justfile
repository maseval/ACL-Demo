# MASEval demo — common tasks. Run `just` to list them.
#
# Layout: this repo holds the notebook; the dashboard lives next to it at
# ../MASEval-View-Demo. The notebook writes runs into ./logs/, and
# `just dashboard` serves that folder.

dashboard_dir := "../MASEval-View-Demo"
notebook := "src/masevaldemo.ipynb"
logs := justfile_directory() / "logs"
permanent_logs := justfile_directory() / "permanent-logs"

# List available recipes
default:
    @just --list

# Install everything: Python deps (incl. dev) + the dashboard's npm packages
install: install-py install-npm

# Install Python deps (incl. dev)
install-py:
    uv sync --all-groups --all-extras

# Install the dashboard's npm packages
install-npm:
    cd {{dashboard_dir}} && npm install

# Open the notebook in Jupyter Lab to run it interactively
lab:
    uv run jupyter lab {{notebook}}

# Run the notebook end-to-end (regenerates the run folders in ./logs/), ~2 min
run:
    uv run jupyter nbconvert --to notebook --execute --inplace {{notebook}} --ExecutePreprocessor.timeout=300

# Start the dashboard on the dynamic demo logs (filled live by `just site`)
dashboard:
    cd {{dashboard_dir}} && MASEVAL_RESULTS_DIR="{{logs}}" npm run dev

# Start the dashboard on the always-populated permanent logs (for development)
dashboard-dev:
    cd {{dashboard_dir}} && MASEVAL_RESULTS_DIR="{{permanent_logs}}" npm run dev

# Run the fake-notebook presenter site at http://localhost:5005 (Ctrl-C to stop)
site:
    uv run python site/app.py

# Run the unit tests
test:
    uv run pytest -q
