import os

# Tests build agents (lazy model construction, no network), which read MODEL.
# Provide one so tests don't require a real .env.
os.environ.setdefault("MODEL", "openrouter/openai/gpt-4o-mini")
