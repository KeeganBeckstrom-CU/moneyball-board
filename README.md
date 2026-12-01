# Moneyball Fantasy Board

Stat lab, 2027/dynasty board, trade calculator, model vs KTC, outliers and research for all of Keegan's Sleeper leagues. The Moneyball Playbook opens from the Playbook button (top right).

- `index.html` the board
- `data.json` player data (stats through Week 11, 2026)
- `playbook.html` the playbook shown in the pop-up
- `valueplus.json` Value+ model output: per-stat stickiness/predictiveness/edge, every player's projected 2027/2028 PPG and Value+ (100 = average starter at his position), and the 2021–25 backtest (Value+ and Model test tabs)
- `valueplus/` the Python that builds it from nflverse data (`pbp.py` → `seasons.py` → `model.py`)
- `live.js` the **↻ Check Sleeper** button: reads records, standings, this week's opponent, rosters and injury tags for every league from Sleeper's public API, saves them on that phone and reloads. Model stats still come from `data.json`.

Live: https://keeganbeckstrom-cu.github.io/moneyball-board/
