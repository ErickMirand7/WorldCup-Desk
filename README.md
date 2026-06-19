# The Temperature of a Tournament

*A Monte Carlo forecast of the 2026 World Cup, and why the best team probably won't win.*
By Erick Miranda

This folder is the full, reproducible package for the forecast: the article, every figure, the methodology, the simulation pipeline, the data seed, and the script that draws the charts. Nothing here is hand-tuned, and nothing is fit to a result the model should not have seen.

## What's in here

- **article_final.md** — the finished Substack piece, with the new title, all equations, and a numbered caption at each figure slot.
- **how_the_model_works.md** — the deeper methodology companion, end to end, with the real code: data, Elo seed, the Poisson goals fit, Monte Carlo, validation, calibration, the temperature framework, the market layer, and fragility.
- **figures/** — the ten figures, numbered to match the captions in the article (figure_01 through figure_10).
- **make_figures.py** — regenerates all ten figures from the numbers and the Elo seed.
- **wc_ensemble_pipeline.py** — the forecast engine: Elo seed, the goals model, the group and bracket simulation, entropy, fragility, and the market comparison.
- **elo_ratings_wc2026.csv** — the pre-kickoff Elo seed, snapshot dated 2026-05-27.
- **desk_index.html** — the interactive trading desk (also live at the GitHub Pages link in the article).

## The forecast in one line

Ability sets the mean, temperature sets the spread. Spain leads at about 23 percent, Argentina is the value buy at about 14.5 against a market near 9, and the field is wide open, about 16 of 48 teams realistically alive (entropy 3.96 bits).

## The model, in numbers

- Goals model: a Poisson GLM on the Elo gap, `B0 = 0.178`, `B1 = 0.566`, fit once on history and frozen.
- Host bonus: `+65` Elo for USA, Mexico, Canada.
- Ability seed: Elo snapshot dated `2026-05-27`, two weeks pre-kickoff, no in-tournament leakage.
- Simulation: `N = 9000` tournaments, `seed = 11`, full 48-team bracket.
- Validation: leave-one-tournament-out plus a permutation-calibrated skill gate. Only Elo clears.

## Reproduce the figures

The figure script needs only Python with numpy and matplotlib, plus the Elo seed in this folder.

```bash
pip install numpy matplotlib
python make_figures.py
```

It writes the ten PNGs into `figures/`. Figure 2 (group openness) is computed live from `elo_ratings_wc2026.csv`, so it will match the article. The rest are drawn from the canonical numbers in the article. Figure 5 samples champions from the model's own probabilities to make the point that one run is one accident; swap in a real bracket from a single pipeline run if you prefer.

## Reproduce the forecast

The full forecast runs from `wc_ensemble_pipeline.py` against a flat data folder. It expects the Elo seed plus the 2026 group draw and historical results.

```bash
python wc_ensemble_pipeline.py --data ./data
```

The one rule that cannot be broken: the Elo seed stays frozen at 2026-05-27. If a rating ever updates with a result from the tournament itself, the future has leaked into the forecast and the whole thing is worthless.

## Data sources

- Fjelstul World Cup Database (jfjelstul/worldcup): tournament history, 1930 to 2026.
- International football results, 1872 to present (martj42/international_results).
- 2026 FIFA World Cup, Historical Elo Ratings (Kaggle): the pre-kickoff seed.
- StatsBomb Open Data (statsbomb/open-data): event-level match and player data.
- Dixon and Coles (1997), Modelling Association Football Scores. Applied Statistics 46(2).

This is analysis, not financial advice.
