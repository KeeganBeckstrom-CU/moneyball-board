"""Play-by-play -> player-season advanced stats (shares, xFP, over-expected, team context). 2006-2026 REG."""
import pandas as pd, numpy as np
R = '/home/claude/vp/raw/'
COLS = ['game_id', 'season_type', 'week', 'posteam', 'home_team', 'play_type', 'pass_attempt', 'rush_attempt', 'sack',
        'qb_dropback', 'qb_scramble', 'qb_kneel', 'qb_spike', 'two_point_attempt', 'aborted_play',
        'receiver_player_id', 'rusher_player_id', 'passer_player_id', 'air_yards', 'yards_gained', 'yardline_100',
        'down', 'ydstogo', 'complete_pass', 'pass_touchdown', 'rush_touchdown', 'td_player_id', 'interception',
        'epa', 'success', 'first_down', 'receiving_yards', 'rushing_yards', 'passing_yards', 'yards_after_catch',
        'pass_oe', 'cpoe']
G = pd.read_csv(R + 'games.csv')
G = G[G.game_type == 'REG']
imp = pd.concat([
    pd.DataFrame({'game_id': G.game_id, 'team': G.home_team, 'imp': G.total_line / 2 + G.spread_line / 2}),
    pd.DataFrame({'game_id': G.game_id, 'team': G.away_team, 'imp': G.total_line / 2 - G.spread_line / 2})])

P = []
for y in range(2006, 2027):
    d = pd.read_csv(R + f'pbp_{y}.csv.gz', usecols=COLS, low_memory=False)
    d = d[(d.season_type == 'REG') & (d.two_point_attempt != 1) & (d.qb_kneel != 1) & (d.qb_spike != 1)
          & d.play_type.isin(['pass', 'run'])].copy()
    d['season'] = y
    P.append(d)
P = pd.concat(P, ignore_index=True)
for c in ['air_yards', 'receiving_yards', 'rushing_yards', 'passing_yards', 'yards_after_catch', 'epa', 'success',
          'first_down', 'complete_pass', 'interception', 'pass_touchdown', 'rush_touchdown']:
    P[c] = P[c].astype(float)
P['yl'] = pd.cut(P.yardline_100, [0, 5, 10, 20, 40, 100], labels=False)
P['ab'] = pd.cut(P.air_yards.fillna(-99), [-100, -98, -1, 4, 9, 14, 19, 29, 200], labels=False)
P['dn'] = P.down.fillna(1).clip(1, 3)
P['tg'] = pd.cut(P.ydstogo.fillna(10), [0, 2, 6, 10, 100], labels=False)

tgt = P[P.receiver_player_id.notna() & (P.pass_attempt == 1) & (P.sack != 1)].copy()
tgt['rtd'] = ((tgt.pass_touchdown == 1) & (tgt.td_player_id == tgt.receiver_player_id)).astype(float)
tgt['ryd'] = tgt.receiving_yards.fillna(0)
tgt['fp'] = tgt.complete_pass + .1 * tgt.ryd + 6 * tgt.rtd
tgt['fd'] = tgt.first_down.fillna(0)
car = P[P.rusher_player_id.notna() & (P.rush_attempt == 1)].copy()
car['ruyd'] = car.rushing_yards.fillna(0)
car['rutd'] = ((car.rush_touchdown == 1) & (car.td_player_id == car.rusher_player_id)).astype(float)
car['fp'] = .1 * car.ruyd + 6 * car.rutd
car['fd'] = car.first_down.fillna(0)
pas = P[P.passer_player_id.notna() & (P.pass_attempt == 1) & (P.sack != 1)].copy()
pas['pyd'] = pas.passing_yards.fillna(0)
pas['fp'] = .04 * pas.pyd + 4 * pas.pass_touchdown.fillna(0) - 2 * pas.interception.fillna(0)

# expected-value lookups (pooled over all seasons)
def exp(df, keys, cols):
    t = df.groupby(keys)[cols].mean().add_prefix('x_')
    return df.join(t, on=keys)
tgt = exp(tgt, ['ab', 'yl'], ['fp', 'ryd', 'rtd', 'fd'])
car = exp(car, ['yl', 'dn', 'tg'], ['fp', 'ruyd', 'rutd', 'fd'])
pas = exp(pas, ['ab', 'yl'], ['fp', 'pyd'])

K = ['season', 'game_id', 'posteam']
# ----- team-game totals -----
T = P.groupby(K).agg(t_plays=('play_type', 'size'), t_db=('qb_dropback', 'sum'),
                     t_poe=('pass_oe', 'sum'), t_poe_n=('pass_oe', 'count')).reset_index()
tt = tgt.assign(deep=(tgt.air_yards >= 20).astype(float), third=(tgt.down == 3).astype(float),
                rz=(tgt.yardline_100 <= 20).astype(float), i10=(tgt.yardline_100 <= 10).astype(float))
T = T.merge(tt.groupby(K).agg(t_tgt=('fp', 'size'), t_ay=('air_yards', 'sum'), t_deep=('deep', 'sum'), t_third=('third', 'sum'),
                              t_rztgt=('rz', 'sum'), t_i10tgt=('i10', 'sum'), t_recyd=('ryd', 'sum'), t_rectd=('rtd', 'sum'),
                              t_xfp_r=('x_fp', 'sum')).reset_index(), on=K, how='left')
cc = car.assign(rz=(car.yardline_100 <= 20).astype(float), i10=(car.yardline_100 <= 10).astype(float), i5=(car.yardline_100 <= 5).astype(float))
T = T.merge(cc.groupby(K).agg(t_car=('fp', 'size'), t_rzcar=('rz', 'sum'), t_i10car=('i10', 'sum'), t_i5car=('i5', 'sum'),
                              t_xfp_c=('x_fp', 'sum')).reset_index(), on=K, how='left')
T = T.merge(pas.groupby(K).agg(t_att=('fp', 'size'), t_xfp_p=('x_fp', 'sum')).reset_index(), on=K, how='left')
T = T.fillna(0)
T['t_xfp'] = T.t_xfp_r + T.t_xfp_c + T.t_xfp_p
T = T.merge(imp.rename(columns={'team': 'posteam'}), on=['game_id', 'posteam'], how='left')

# ----- player-game -----
rg = tt.groupby(K + ['receiver_player_id']).agg(
    tgt=('fp', 'size'), rec=('complete_pass', 'sum'), recyd=('ryd', 'sum'), rectd=('rtd', 'sum'), ay=('air_yards', 'sum'),
    yac=('yards_after_catch', 'sum'), recfd=('fd', 'sum'), repa=('epa', 'sum'), deep=('deep', 'sum'), third=('third', 'sum'),
    rztgt=('rz', 'sum'), i10tgt=('i10', 'sum'), xfp_r=('x_fp', 'sum'), xryd=('x_ryd', 'sum'), xrtd=('x_rtd', 'sum'),
    xrfd=('x_fd', 'sum'), fp_r=('fp', 'sum')).reset_index().rename(columns={'receiver_player_id': 'pid'})
cg = cc.groupby(K + ['rusher_player_id']).agg(
    car=('fp', 'size'), ruyd=('ruyd', 'sum'), rutd=('rutd', 'sum'), rufd=('fd', 'sum'), ruepa=('epa', 'sum'),
    rusucc=('success', 'sum'), expl=('ruyd', lambda s: (s >= 10).sum()), rzcar=('rz', 'sum'), i10car=('i10', 'sum'),
    i5car=('i5', 'sum'), xfp_c=('x_fp', 'sum'), xruyd=('x_ruyd', 'sum'), xrutd=('x_rutd', 'sum'), xrufd=('x_fd', 'sum'),
    fp_c=('fp', 'sum')).reset_index().rename(columns={'rusher_player_id': 'pid'})
scr = P[(P.qb_scramble == 1) & P.rusher_player_id.notna()].groupby(K + ['rusher_player_id']).size().rename('scr').reset_index().rename(columns={'rusher_player_id': 'pid'})
pdb = P[P.passer_player_id.notna() & (P.qb_dropback == 1)]
pg = pdb.groupby(K + ['passer_player_id']).agg(db=('qb_dropback', 'sum'), pepa=('epa', 'sum'), sacks=('sack', 'sum')).reset_index().rename(columns={'passer_player_id': 'pid'})
pg2 = pas.assign(deepa=(pas.air_yards >= 20).astype(float)).groupby(K + ['passer_player_id']).agg(
    att=('fp', 'size'), pay=('air_yards', 'sum'), deepa=('deepa', 'sum'), xfp_p=('x_fp', 'sum'), fp_p=('fp', 'sum'),
    pyd=('pyd', 'sum'), xpyd=('x_pyd', 'sum'), cpoe_s=('cpoe', 'sum'), cpoe_n=('cpoe', 'count'),
    ptd=('pass_touchdown', 'sum'), pint=('interception', 'sum')).reset_index().rename(columns={'passer_player_id': 'pid'})
PG = rg.merge(cg, on=K + ['pid'], how='outer').merge(scr, on=K + ['pid'], how='outer') \
       .merge(pg, on=K + ['pid'], how='outer').merge(pg2, on=K + ['pid'], how='outer')
PG = PG.merge(T, on=K, how='left')
num = PG.select_dtypes('number').columns.drop('season')
PG[num] = PG[num].fillna(0)
PG['imp_n'] = PG.imp.notna().astype(float)
S = PG.groupby(['pid', 'season'])[list(num) + ['imp_n']].sum().reset_index()
S['pbp_games'] = PG.groupby(['pid', 'season']).size().values
S['imp'] = PG.groupby(['pid', 'season']).imp.mean().values
S.rename(columns={'pid': 'player_id'}).to_pickle('/home/claude/vp/pbp_seasons.pkl')
print(S.shape)
