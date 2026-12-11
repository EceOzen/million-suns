# A Million Suns in Orbit — Part 1: The Math

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EceOzen/million-suns/blob/main/orbital-dc-part1/part1_the_math.ipynb)

Back-of-the-envelope physics for SpaceX's million-satellite orbital data center (Starmind).

- `part1_the_math.ipynb` — the narrative notebook (executed, with figures)
- `orbital_dc.py` — all calculations (sunlight, radiators, re-entry/alumina, launches, payback)
- `test_orbital_dc.py` — sanity tests

```bash
pip install numpy matplotlib pytest jupyter
pytest -q
jupyter lab part1_the_math.ipynb
```

Change the scenario cell at the top of the notebook and re-run everything.
