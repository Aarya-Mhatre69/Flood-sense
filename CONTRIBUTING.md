# Contributing to FloodSense

Thanks for helping. FloodSense is a research prototype, so the most valuable contributions are the ones that make its claims more honest or more measurable.

## Ground rules

* **Every number in the docs must come from a file in `results/`** that a script in this repo produced. No unmeasured claims.
* Networks built from open data stay labelled **approximate**. The research-prototype disclaimer stays visible.
* Open data only, with credit in the UI. Do not add proprietary or scraped data.

## Set up

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .                 # lint, must pass
pytest tests -q --ignore=tests/ml     # fast tests
pytest tests/ml -q           # model tests, 1 to 2 minutes
cd dashboard && npm install && npm run build
```

Run the API (`uvicorn app.main:app --reload`) and the dashboard (`npm run dev`) together to try changes. [`docs/TESTING.md`](docs/TESTING.md) has the manual checklist.

## Good first contributions

* **A new city**: build an approximate network with `swmm/osm_network.py`, generate a dataset, train, and report the results with the same scripts.
* **Better evidence**: more seeds, a held-out real storm, or a calibration check against any open observed flood data.
* **Docs and UX**: clearer wording, accessibility fixes, translations of the dashboard.
* **Tests** for any endpoint or edge case you find untested.

## Pull requests

1. Open an issue first for anything bigger than a small fix.
2. Keep a PR to one change. Add or update tests.
3. Make sure `ruff check .`, the tests and `npm run build` pass; CI runs the same.
4. Do not commit model weights, datasets (`*.pt`, `*.npz`, `data/`) or local logs. They are git-ignored on purpose.

By contributing you agree your work is released under the MIT licence.
