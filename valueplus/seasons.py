"""Player-season table 2006-2026 (REG, PPR) with every Research-tab stat."""
import pandas as pd, numpy as np
R = '/home/claude/vp/raw/'
YRS = range(2006, 2027)
POS = ['QB', 'RB', 'WR', 'TE']

pl = pd.read_csv(R + 'players.csv', low_memory=False)
pl2 = pl.drop_duplicates('gsis_id').set_index('gsis_id')
pfr2g = dict(zip(pl.pfr_id, pl.gsis_id))

W = pd.concat([pd.read_csv(R + f'week_{y}.csv', low_memory=False) for y in YRS], ignore_index=True)
W = W[(W.season_type == 'REG') & W.position.isin(POS)]
num = W.select_dtypes('number').columns
W[num] = W[num].fillna(0)
S = []
for y in YRS:
    try:
        s = pd.read_csv(R + f'snaps_{y}.csv')
    except Exception:
        continue
    if len(s):
        s = s[s.game_type == 'REG'].assign(player_id=lambda d: d.pfr_player_id.map(pfr2g))
        S.append(s[['season', 'week', 'player_id', 'offense_pct', 'offense_snaps']])
S = pd.concat(S).dropna(subset=['player_id']).groupby(['season', 'week', 'player_id'], as_index=False).max()
W = W.merge(S, on=['season', 'week', 'player_id'], how='left')
A = W.groupby(['player_id', 'season']).agg(
    name=('player_display_name', 'last'), pos=('position', 'last'), team=('team', 'last'), gp=('week', 'nunique'),
    fp=('fantasy_points_ppr', 'sum'), att_w=('attempts', 'sum'), pyd_w=('passing_yards', 'sum'), ptd_w=('passing_tds', 'sum'),
    int_w=('passing_interceptions', 'sum'), sk_w=('sacks_suffered', 'sum'), sky_w=('sack_yards_lost', 'sum'),
    car_w=('carries', 'sum'), ryd_w=('rushing_yards', 'sum'), rec_w=('receptions', 'sum'), tgt_w=('targets', 'sum'),
    snap_share=('offense_pct', 'mean'), snaps=('offense_snaps', 'sum')).reset_index()
A['snap_share'] *= 100

B = pd.read_pickle('/home/claude/vp/pbp_seasons.pkl')
A = A.merge(B, on=['player_id', 'season'], how='left')
d = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)
gp = A.gp
A['ppg'] = A.fp / gp
A['tgt_g'] = A.tgt_w / gp
A['rec_g'] = A.rec_w / gp
A['car_g'] = A.car_w / gp
A['tgt_share'] = d(A.tgt, A.t_tgt)
A['ay_share'] = d(A.ay, A.t_ay)
A['wopr'] = 1.5 * A.tgt_share + .7 * A.ay_share
A['yptpa'] = d(A.recyd, A.t_att)
A['tptpa'] = d(A.tgt, A.t_att)
A['deep_share'] = d(A.deep, A.t_deep)
A['third_share'] = d(A.third, A.t_third)
A['rz_tgt_share'] = d(A.rztgt, A.t_rztgt)
A['i10_tgt_share'] = d(A.i10tgt, A.t_i10tgt)
A['dominator'] = (np.nan_to_num(d(A.recyd, A.t_recyd)) + np.nan_to_num(d(A.rectd, A.t_rectd))) / 2
A.loc[A.t_recyd.fillna(0) == 0, 'dominator'] = np.nan
A['adot'] = d(A.ay, A.tgt)
A['racr'] = d(A.recyd, np.where(A.ay > 0, A.ay, 0))
A['ypt'] = d(A.recyd, A.tgt)
A['catch_rate'] = d(A.rec, A.tgt)
A['yac_rec'] = d(A.yac, A.rec)
A['epa_tgt'] = d(A.repa, A.tgt)
A['fd_tgt'] = d(A.recfd, A.tgt)
xfp = A.xfp_r.fillna(0) + A.xfp_c.fillna(0) + A.xfp_p.fillna(0)
A['xfp_g'] = xfp / gp
A['xfp_share'] = d(xfp, A.t_xfp)
A['fpoe_g'] = (A.fp_r.fillna(0) + A.fp_c.fillna(0) + A.fp_p.fillna(0) - xfp) / gp
A['td_oe_g'] = (A.rectd.fillna(0) + A.rutd.fillna(0) - A.xrtd.fillna(0) - A.xrutd.fillna(0)) / gp
A['fd_oe_g'] = (A.recfd.fillna(0) + A.rufd.fillna(0) - A.xrfd.fillna(0) - A.xrufd.fillna(0)) / gp
A['ryoe_rec'] = d(A.recyd - A.xryd, A.tgt)
A['ryoe_att'] = d(A.ruyd - A.xruyd, A.car)
A['team_plays_g'] = d(A.t_plays, A.pbp_games)
A['team_poe'] = d(A.t_poe, A.t_poe_n)
A['team_imp'] = A.imp
A['car_share'] = d(A.car, A.t_car)
A['opp_share'] = d(A.car.fillna(0) + A.tgt.fillna(0), A.t_car + A.t_tgt)
A['rz_car_share'] = d(A.rzcar, A.t_rzcar)
A['i10_car_share'] = d(A.i10car, A.t_i10car)
A['i5_car_share'] = d(A.i5car, A.t_i5car)
A['hvt_g'] = (A.tgt.fillna(0) + A.i10car.fillna(0)) / gp
A['rush_succ'] = d(A.rusucc, A.car)
A['rush_fd_rate'] = d(A.rufd, A.car)
A['expl_rate'] = d(A.expl, A.car)
A['rush_epa'] = d(A.ruepa, A.car)
A['ypc'] = d(A.ruyd, A.car)
routes = A.snaps * d(A.t_db, A.t_plays)
A['tprr_px'] = d(A.tgt, routes)
A['yprr_px'] = d(A.recyd, routes)
# QB
A['db_g'] = A.db / gp
A['pass_epa_db'] = d(A.pepa, A.db)
A['qb_adot'] = d(A.pay, A.att)
A['qb_deep_rate'] = d(A.deepa, A.att)
A['scr_g'] = A.scr.fillna(0) / gp
A['qb_drush_g'] = (A.car.fillna(0) - A.scr.fillna(0)).clip(lower=0) / gp
A['qb_ruyd_g'] = A.ryd_w / gp
A['cpoe'] = d(A.cpoe_s, A.cpoe_n)
A['ypa'] = d(A.pyd_w, A.att_w)
A['anya'] = d(A.pyd_w + 20 * A.ptd_w - 45 * A.int_w - A.sky_w, A.att_w + A.sk_w)
A['int_rate'] = d(A.int_w, A.att_w)
A['ptd_rate'] = d(A.ptd_w, A.att_w)
A['sack_rate'] = d(A.sk_w, A.att_w + A.sk_w)
A['qb_pyoe_att'] = d(A.pyd - A.xpyd, A.att)
A.loc[A.season < 2012, ['snap_share', 'tprr_px', 'yprr_px']] = np.nan  # no snap data

# NGS (season rows, REG)
def ngs(f, m):
    n = pd.read_csv(R + f'{f}.csv.gz')
    n = n[(n.week == 0) & (n.season_type == 'REG')].rename(columns={'player_gsis_id': 'player_id'})
    return n[['player_id', 'season'] + list(m)].rename(columns=m).drop_duplicates(['player_id', 'season'])
for f, m in [('ngs_receiving', {'percent_share_of_intended_air_yards': 'ngs_iay_share', 'avg_separation': 'ngs_sep',
                                'avg_cushion': 'ngs_cushion', 'avg_yac_above_expectation': 'ngs_yacoe'}),
             ('ngs_rushing', {'rush_yards_over_expected_per_att': 'ngs_ryoe_att', 'efficiency': 'ngs_eff',
                              'percent_attempts_gte_eight_defenders': 'ngs_box8', 'avg_time_to_los': 'ngs_ttlos'}),
             ('ngs_passing', {'avg_time_to_throw': 'ngs_ttt', 'aggressiveness': 'ngs_aggr',
                              'completion_percentage_above_expectation': 'ngs_cpoe', 'avg_air_yards_to_sticks': 'ngs_ay_sticks'})]:
    A = A.merge(ngs(f, m), on=['player_id', 'season'], how='left')

# PFR advanced
def pfr(f, m, gcol):
    p = pd.read_csv(R + f'{f}.csv')
    p['player_id'] = p.pfr_id.map(pfr2g)
    for c in m:
        p[c] = pd.to_numeric(p[c].astype(str).str.rstrip('%'), errors='coerce')
    p = p.sort_values(gcol, ascending=False).drop_duplicates(['player_id', 'season'])
    return p[['player_id', 'season'] + list(m)].rename(columns=m)
rec = pd.read_csv(R + 'pfr_season_rec.csv'); rec['player_id'] = rec.pfr_id.map(pfr2g)
rec = rec.sort_values('g', ascending=False).drop_duplicates(['player_id', 'season'])
rec['pfr_brk_rec'] = pd.to_numeric(rec.brk_tkl, errors='coerce') / pd.to_numeric(rec.rec, errors='coerce').replace(0, np.nan)
for c in ['drop_percent', 'ybc_r', 'yac_r']:
    rec[c] = pd.to_numeric(rec[c].astype(str).str.rstrip('%'), errors='coerce')
A = A.merge(rec[['player_id', 'season', 'pfr_brk_rec', 'drop_percent', 'ybc_r', 'yac_r']].rename(
    columns={'drop_percent': 'pfr_drop', 'ybc_r': 'pfr_ybc_r', 'yac_r': 'pfr_yac_r'}), on=['player_id', 'season'], how='left')
A = A.merge(pfr('pfr_season_rush', {'att_br': 'pfr_att_br', 'ybc_att': 'pfr_ybc_att', 'yac_att': 'pfr_yac_att'}, 'g'), on=['player_id', 'season'], how='left')
A = A.merge(pfr('pfr_season_pass', {'pressure_pct': 'pfr_press', 'on_tgt_pct': 'pfr_ontgt', 'bad_throw_pct': 'pfr_bad',
                                    'pocket_time': 'pfr_pocket'}, 'pass_attempts'), on=['player_id', 'season'], how='left')
# pfr pct stored as fraction or pct depending on year -> normalize to %
for c in ['pfr_drop', 'pfr_press', 'pfr_ontgt', 'pfr_bad']:
    A.loc[A[c] <= 1, c] *= 100

bd = pd.to_datetime(A.player_id.map(pl2.birth_date), errors='coerce')
A['age'] = ((pd.to_datetime(A.season.astype(str) + '-09-01') - bd).dt.days / 365.25).round(1)
A['draft_pick'] = A.player_id.map(pl2.draft_pick)
A['exp'] = A.season - A.player_id.map(pl2.rookie_season)
A = A.replace([np.inf, -np.inf], np.nan)
A.to_pickle('/home/claude/vp/seasons.pkl')
print(A.shape, A.age.isna().mean())
cols = ['name', 'gp', 'ppg', 'tgt_share', 'xfp_g', 'fpoe_g', 'yptpa', 'ngs_iay_share', 'pfr_drop', 'team_imp', 'team_poe', 'tprr_px']
print(A[(A.season == 2025) & (A.pos == 'WR')].sort_values('fp', ascending=False)[cols].head(6).round(3).to_string())
print(A[(A.season == 2026) & (A.pos == 'QB')].sort_values('fp', ascending=False)[['name', 'gp', 'ppg', 'pass_epa_db', 'cpoe', 'ngs_ttt', 'pfr_press', 'qb_pyoe_att', 'scr_g']].head(5).round(3).to_string())
print(A[(A.season == 2026) & (A.pos == 'RB')].sort_values('fp', ascending=False)[['name', 'gp', 'ppg', 'opp_share', 'ryoe_att', 'ngs_ryoe_att', 'pfr_att_br', 'hvt_g', 'xfp_share']].head(5).round(3).to_string())
