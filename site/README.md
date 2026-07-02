# Presenter site (the fake notebook)

A standalone little web app that *looks* like `masevaldemo.ipynb` running live —
per-cell Run buttons, a spinner, an animated `tqdm` bar, a green check. It exists for
one reason: giving a **reliable, offline** talk without betting it on conference Wi-Fi or
running a model on a laptop. The run is pre-recorded; the page says so, honestly, at the
bottom.

It is deliberately **separate from the dashboard** (which is a real project) and shares
nothing with it but a directory on disk.

## How the illusion works

- The cell content is read **verbatim** from `../src/masevaldemo.ipynb` at startup, so it
  can never drift from the real notebook. The only added material is the baked cell
  **outputs** and the honest-moment footer.
- The four real, pre-recorded run folders live frozen in `../permanent-logs/`.
- When a benchmark cell finishes its animation, the site copies the matching folders into
  `../logs/` — the directory the **live-demo dashboard** watches (`just dashboard`). The
  dashboard lights up as if the run had just produced them.
- **Reset** (and opening the page) removes those four folders from `../logs/` again, so you
  always start clean. It only ever touches the four `DEMO-*` folders.

## Run it

```bash
just site          # http://localhost:5005
just dashboard     # http://localhost:3000, watching the dynamic logs/
```

Click **Run all** (or run cells one by one), then flip to the dashboard tab and reload —
the runs are there. Hit **Reset** to clear and do it again.

## Config

Both default sensibly; override only if your layout differs:

| Env var | Default | Meaning |
|---|---|---|
| `SOURCE_DIR` | `../permanent-logs` | frozen real runs (read-only) |
| `TARGET_DIR` | `../logs` | where runs are revealed (the dashboard's dir) |

No network access, no CDNs — everything is served locally.
