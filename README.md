# Moneyball Fantasy Board

Stat lab, 2027/dynasty board, trade calculator, model vs KTC, outliers and research for all of Keegan's Sleeper leagues. The Moneyball Playbook opens from the Playbook button (top right).

- `index.html` the board. Navigation: **Rankings** (default: clean True Value / next-season list, tap a player for his sheet), **This season** (Rest of 2026), **Trade**, and **More** (full tables, Value+, model test, Model vs KTC, Outliers, Research, old dynasty board)
- `data.json` player data (stats through Week 11, 2026)
- `playbook.html` the playbook shown in the pop-up
- `valueplus.json` Value+ model output: per-stat stickiness/predictiveness/edge, every player's projected 2027/2028 PPG and Value+ (100 = average starter at his position), and the 2021–25 backtest (Value+ and Model test tabs)
- `dynasty.json` True Value tab: every player's projected PPG × games for 2027–30 (aging curve, injury history, contract, draft-capital prior for young players), turned into points above replacement for the chosen league format on the page, plus the 2020/2021 dynasty backtest
- `valueplus/` the Python that builds them from nflverse data (`pbp.py` → `seasons.py` → `model.py` → `dynasty.py`)
- `live.js` the **↻ Check Sleeper** button: reads records, standings, this week's opponent, rosters and injury tags for every league from Sleeper's public API, saves them on that phone and reloads. Model stats still come from `data.json`.

Live: https://keeganbeckstrom-cu.github.io/moneyball-board/
