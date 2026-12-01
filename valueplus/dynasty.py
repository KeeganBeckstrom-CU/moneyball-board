"""Dynasty True Value.

Each season h = 1..4 ahead:  season points = projected PPG_h x projected games_h
  PPG_h   = a + b*PPG z + c*Edge score + age curve (cubic) + draft slot + experience      (per position, per h)
  games_h = 17 x [a + b*PPG z + games share now + games share last yr + age + draft slot
                  + contract (years left, cap %, guaranteed %)]                          (clipped 0-17)
Young players blend toward a draft-capital prior (what players taken at that slot score in career year k),
trusting their own stats fully after 24 NFL games. Rookies with no snaps are 100% prior.
The page turns these into value over a replacement starter for the chosen lineup (board's alloc()).
Run after model.py:  python3 dynasty.py   (writes ../dynasty.json)"""
import numpy as np, pandas as pd, json, os
from scipy.stats import spearmanr
import model as V

HERE = os.path.dirname(os.path.abspath(__file__))
A, FEAT, CUR, MING = V.A, V.FEAT, V.CUR, V.MING
R = '/home/claude/vp/raw/'
H = 5                      # fit up to 5 ahead (a 2025 base needs 5 to reach 2030)
TRUST = 24                 # NFL games until a player's own stats get full weight
POS = list(FEAT)

# ---------------- extra features ----------------
W = pd.concat([pd.read_csv(R + f'week_{y}.csv', usecols=['season', 'week', 'team', 'season_type']) for y in range(2006, 2027)])
W = W[W.season_type == 'REG']
tg = W.groupby(['season', 'team']).week.nunique().rename('tgames').reset_index()
A = A.merge(tg, on=['season', 'team'], how='left')
A['tgames'] = A.tgames.fillna(pd.Series(np.where(A.season >= 2021, 17, 16), index=A.index))
A['gs'] = (A.gp / A.tgames).clip(0, 1)
A = A.sort_values(['player_id', 'season'])
A['career_g'] = A.groupby('player_id').gp.cumsum()
prev = A[['player_id', 'season', 'gs']].assign(season=lambda d: d.season + 1).rename(columns={'gs': 'gs_prev'})
A = A.merge(prev, on=['player_id', 'season'], how='left')
A['gs_prev'] = A.gs_prev.fillna(0)
A['lpick'] = np.log(A.draft_pick.fillna(300).clip(1, 300))
A['exp'] = A.exp.fillna(0).clip(0, 15)
for h in range(1, H + 1):
    f = A[['player_id', 'season', 'ppg', 'gs', 'gp', 'snap_share']].assign(season=lambda d: d.season - h).rename(
        columns={'ppg': f'ppg_{h}', 'gs': f'gs_{h}', 'gp': f'gp_{h}', 'snap_share': f'sn_{h}'})
    A = A.merge(f, on=['player_id', 'season'], how='left')
    A[f'gp_{h}'] = A[f'gp_{h}'].fillna(0)
    A[f'gs_{h}'] = A[f'gs_{h}'].fillna(0)   # absent = 0 games (injured all year, cut, retired)

C = pd.read_parquet(R + 'contracts.parquet')
C = C[C.gsis_id.notna() & (C.year_signed > 2000)][['gsis_id', 'year_signed', 'years', 'apy_cap_pct', 'guaranteed', 'value']]
C['gtd'] = (C.guaranteed / C.value.replace(0, np.nan)).clip(0, 1).fillna(0)
C['end'] = C.year_signed + C.years.fillna(1) - 1
key = A[['player_id', 'season']].merge(C, left_on='player_id', right_on='gsis_id')
key = key[key.year_signed <= key.season].sort_values('year_signed').drop_duplicates(['player_id', 'season'], keep='last')
key['yrs_left'] = (key.end - key.season).clip(0, 6)
A = A.merge(key[['player_id', 'season', 'yrs_left', 'apy_cap_pct', 'gtd']], on=['player_id', 'season'], how='left')
A['yrs_left'] = A.yrs_left.fillna(0); A['apy_cap_pct'] = A.apy_cap_pct.fillna(0) * 100; A['gtd'] = A.gtd.fillna(0)

pl = pd.read_csv(R + 'players.csv', low_memory=False).drop_duplicates('gsis_id')


def ridge(X, y, lam=1.0):
    k = X.shape[1]; I = np.eye(k); I[0, 0] = 0
    return np.linalg.solve(X.T @ X + lam * I, X.T @ y)


def edge_feats(D, pos, M, ref):
    """PPG z and edge scores (1-yr weights and 2-yr weights) vs that season's starters"""
    W_ = M[pos]['W']
    e1, *_ = V.score(D, pos, W_, ref)
    e2, *_ = V.score(D, pos, W_, ref, 'two')
    S = V.starters(ref, pos)
    return (D.ppg.values - S.ppg.mean()) / S.ppg.std(), e1, e2


A['sr'] = (A.snap_share / 100).clip(0, 1)
A['sr'] = A.sr.fillna(A.groupby('pos').sr.transform('median'))
RATE_COLS = ['1', 'PPG z', 'Edge score', 'age-27', '(age-27)²', '(age-27)³', 'ln(draft pick)', 'years in league (cap 4)']
GAME_COLS = ['1', 'PPG z', 'games share now', 'games share last yr', 'age-27', '(age-27)²', 'ln(draft pick)',
             'contract yrs left', 'cap % of contract', 'guaranteed share']


def Xrate(D, zp, e, h):
    a = D.age.values - 27
    return np.column_stack([np.ones(len(D)), zp, e, a, a ** 2, a ** 3 / 10, D.lpick.values, D.exp.clip(0, 4).values])


ROLE_COLS = RATE_COLS + ['snap share now']
AV_COLS = GAME_COLS


def Xrole(D, zp, e, h):
    return np.column_stack([Xrate(D, zp, e, h), D.sr.values])


def Xgames(D, zp):
    a = D.age.values - 27
    return np.column_stack([np.ones(len(D)), zp, D.gs.values, D.gs_prev.values, a, a ** 2, D.lpick.values,
                            D.yrs_left.values, D.apy_cap_pct.values, D.gtd.values])


def featurize(last_season, M):
    """edge features for every base season <= last_season"""
    out = []
    for pos in POS:
        for s in range(2006, last_season + 1):
            ref = A[(A.pos == pos) & (A.season == s) & (A.gp >= MING)]
            D = A[(A.pos == pos) & (A.season == s) & (A.gp >= 4)].copy()
            if len(ref) < 20:
                continue
            D['zp'], D['e1'], D['e2'] = edge_feats(D, pos, M, ref)
            out.append(D)
    return pd.concat(out)


def fit(last_target, M):
    """all models using only outcomes <= last_target"""
    F = featurize(last_target - 1, M)
    out = {}
    for pos in POS:
        out[pos] = {}
        for h in range(1, H + 1):
            D = F[(F.pos == pos) & (F.season + h <= last_target)]
            r = D[(D[f'gp_{h}'] >= 4) & (D.gp >= MING)]
            br = ridge(Xrate(r, r.zp.values, r.e1.values if h == 1 else r.e2.values, h), r[f'ppg_{h}'].values)
            ro = r[r[f'sn_{h}'].notna() & (r.season >= 2012)]
            brl = ridge(Xrole(ro, ro.zp.values, ro.e1.values if h == 1 else ro.e2.values, h), (ro[f'sn_{h}'] / 100).clip(0, 1).values)
            ac = D[D[f'gp_{h}'] >= 1]   # health: games share among players still active
            bav = ridge(Xgames(ac, ac.zp.values), ac[f'gs_{h}'].values)
            bst = ridge(Xgames(D, D.zp.values), (D[f'gp_{h}'] >= 1).astype(float).values)   # still in the league
            out[pos][h] = {'rate': br, 'role': brl, 'avail': bav, 'stay': bst, 'n_rate': len(r), 'n_role': len(ro),
                           'n_games': len(D), 'n_av': len(ac)}
    # draft-capital prior: career year k, by pick
    dr = A[A.draft_pick.notna()].copy()
    dr['k'] = dr.season - dr.player_id.map(pl.set_index('gsis_id').rookie_season) + 1
    prior = {}
    for pos in POS:
        prior[pos] = {}
        cls = pl[(pl.position == pos) & pl.draft_pick.notna() & (pl.rookie_season >= 2006) & (pl.rookie_season <= last_target)]
        for k in range(1, 7):
            rows = []
            for x in cls.itertuples():
                s = x.rookie_season + k - 1
                if s > last_target:
                    continue
                m = A[(A.player_id == x.gsis_id) & (A.season == s)] if False else None
                rows.append((x.gsis_id, s, np.log(min(max(x.draft_pick, 1), 300))))
            if not rows:
                continue
            T = pd.DataFrame(rows, columns=['player_id', 'season', 'lp']).merge(A[['player_id', 'season', 'ppg', 'gs', 'gp']], on=['player_id', 'season'], how='left')
            T['gs'] = T.gs.fillna(0)
            X = np.column_stack([np.ones(len(T)), T.lp, T.lp ** 2])
            Tr = T[T.gp >= 4]
            prior[pos][k] = {'rate': ridge(np.column_stack([np.ones(len(Tr)), Tr.lp, Tr.lp ** 2]), Tr.ppg.values, .1),
                             'games': ridge(X, T.gs.values, .1)}
    return out, prior


def prior_pred(prior, pos, k, lp):
    k = int(min(max(k, 1), 6)); P = prior[pos].get(k) or prior[pos][max(prior[pos])]
    x = np.array([1, lp, lp * lp])
    return max(0.0, float(x @ P['rate'])), float(np.clip(x @ P['games'], 0, 1)) * 17


def project(D, pos, Mo, prior, M, ref, base, years):
    """per player, per target year: [ppg, games, expected role, availability, stay]"""
    zp, e1, e2 = edge_feats(D, pos, M, ref)
    w = np.minimum(1.0, D.career_g.values / TRUST)
    cols = []
    for t in years:
        h = t - base; m = Mo[pos][h]; e = e1 if h == 1 else e2
        r = Xrate(D, zp, e, h) @ m['rate']
        rh = np.clip(Xrole(D, zp, e, h) @ m['role'], .05, 1)
        av = np.clip(Xgames(D, zp) @ m['avail'], .05, 1)
        st = np.clip(Xgames(D, zp) @ m['stay'], 0, 1)
        pp = np.array([prior_pred(prior, pos, h + x.exp + 1, x.lpick) for x in D.itertuples()]).reshape(-1, 2)
        g = w * (17 * av * st) + (1 - w) * pp[:, 1]
        cols.append((np.maximum(0, w * r + (1 - w) * pp[:, 0]), g, rh, av, st))
    res = [[[round(float(c[0][i]), 2), round(float(c[1][i]), 1), round(float(c[2][i]), 3), round(float(c[3][i]), 3),
             round(float(c[4][i]), 3)] for c in cols] for i in range(len(D))]
    return res, zp, e1, e2


# ---------------- replacement + value (python twin of the page's math, for backtests) ----------------
def sp(x):
    return 1.5 * np.log1p(np.exp(x / 1.5))


def alloc_repl(vals, lu):
    T, QB, RB, WR, TE, FX, SF = lu
    idx = {'QB': QB * T, 'RB': RB * T, 'WR': WR * T, 'TE': TE * T}
    v = lambda p: vals[p][idx[p]] if idx[p] < len(vals[p]) else -99
    for _ in range(FX * T):
        b = max(['RB', 'WR', 'TE'], key=v); idx[b] += 1
    for _ in range(SF * T):
        b = max(['QB', 'RB', 'WR', 'TE'], key=v); idx[b] += 1
    sfq = SF > 0 or QB > 1
    bench = {'QB': round(T * (.7 if sfq else .3)), 'RB': T, 'WR': T, 'TE': round(T * .4)}
    return {p: (vals[p][idx[p] + bench[p]] if idx[p] + bench[p] < len(vals[p]) else 0) for p in idx}


def true_value(rows, lu, disc=.85):
    """rows: list of dict(pos, y=[[ppg,g],...]) -> TV per row"""
    n = len(rows[0]['y']); tv = np.zeros(len(rows))
    for h in range(n):
        vals = {p: sorted([r['y'][h][0] for r in rows if r['pos'] == p and r['y'][h][1] >= 4], reverse=True) for p in POS}
        rp = alloc_repl(vals, lu)
        tv += disc ** h * np.array([r['y'][h][1] * sp(r['y'][h][0] - rp[r['pos']]) for r in rows])
    return tv


LU_BT = (12, 1, 2, 3, 1, 1, 1)   # 12-team superflex for the backtest

if __name__ == '__main__':
    # ---------------- backtest: bases 2020 and 2021, four seasons ahead ----------------
    BT = []
    for base in (2020, 2021):
        M = V.build(base)
        Mo, prior = fit(base, M)
        rows = []
        for pos in POS:
            ref = A[(A.pos == pos) & (A.season == base) & (A.gp >= MING)]
            D = A[(A.pos == pos) & (A.season == base) & (A.gp >= 4)].copy()
            D['rookie_season'] = D.player_id.map(pl.set_index('gsis_id').rookie_season)
            ys, zp, _, _ = project(D, pos, Mo, prior, M, ref, base, range(base + 1, base + 5))
            for x, y, z in zip(D.itertuples(), ys, zp):
                act = []
                for t in range(base + 1, base + 5):
                    a = A[(A.player_id == x.player_id) & (A.season == t)]
                    act.append([float(a.ppg.iloc[0]), float(a.gp.iloc[0]) * 17 / float(a.tgames.iloc[0])] if len(a) else [0.0, 0.0])
                rows.append({'id': x.player_id, 'n': x.name, 'pos': pos, 'tm': x.team, 'age': float(x.age), 'ppg': float(x.ppg),
                             'gs': float(x.gs), 'y': [yy[:2] for yy in y], 'act': act})
        tv = true_value(rows, LU_BT)
        av = true_value([{'pos': r['pos'], 'y': r['act']} for r in rows], LU_BT)
        naive = true_value([{'pos': r['pos'], 'y': [[r['ppg'], r['gs'] * 17]] * 4} for r in rows], LU_BT)
        for r, a, b, c in zip(rows, tv, av, naive):
            r['tv'], r['atv'], r['ntv'] = float(a), float(b), float(c)
        df = pd.DataFrame(rows)
        df['mr'] = df.tv.rank(ascending=False, method='first').astype(int)
        df['ar'] = df.atv.rank(ascending=False, method='first').astype(int)
        df['nr'] = df.ntv.rank(ascending=False, method='first').astype(int)
        top = lambda c, k: set(df.nsmallest(k, c).id)
        met = {'base': base, 'n': len(df), 'rho': round(spearmanr(df.tv, df.atv)[0], 3), 'nrho': round(spearmanr(df.ntv, df.atv)[0], 3),
               'hits50': len(top('mr', 50) & top('ar', 50)), 'nhits50': len(top('nr', 50) & top('ar', 50)),
               'hits100': len(top('mr', 100) & top('ar', 100)), 'nhits100': len(top('nr', 100) & top('ar', 100))}
        for pos in POS:
            d = df[df.pos == pos]
            met['rho_' + pos] = round(spearmanr(d.tv, d.atv)[0], 3); met['nrho_' + pos] = round(spearmanr(d.ntv, d.atv)[0], 3)
        print(met)
        L = lambda d: [{'r': int(x.mr), 'ar': int(x.ar), 'nr': int(x.nr), 'n': x.n, 'pos': x.pos, 'tm': x.tm, 'age': round(x.age, 1),
                        'ppg': round(x.ppg, 1), 'tv': round(x.tv), 'atv': round(x.atv),
                        'appg': [round(a[0], 1) for a in x.act], 'ag': [round(a[1]) for a in x.act]} for x in d.itertuples()]
        BT.append({'m': met, 'model': L(df.nsmallest(100, 'mr')), 'actual': L(df.nsmallest(100, 'ar'))})

    # ---------------- current: 2027-2030 ----------------
    M = V.build(CUR - 1)
    Mo, prior = fit(CUR - 1, M)
    years = list(range(CUR + 1, CUR + 5))
    vp = {p['id']: p for p in json.load(open(os.path.join(HERE, '..', 'valueplus.json')))['players']}
    board = json.load(open(os.path.join(HERE, '..', 'data.json')))
    BP = {p['id']: p for p in board['players']}
    pl_i = pl.set_index('gsis_id')
    out, seen = [], set()
    for pos in POS:
        for base, ming in ((CUR, 4), (CUR - 1, 4)):
            ref = A[(A.pos == pos) & (A.season == base) & (A.gp >= (MING if base < CUR else 4))]
            D = A[(A.pos == pos) & (A.season == base) & (A.gp >= ming) & ~A.player_id.isin(seen)].copy()
            if base < CUR:   # 2025 base only for players who missed most of 2026 and are still around
                D = D[D.player_id.isin(BP) | D.player_id.isin(A[(A.season == CUR)].player_id)]
            D['rookie_season'] = D.player_id.map(pl_i.rookie_season)
            # current contract from the board (OverTheCap history lags extensions)
            cy = D.player_id.map(lambda i: (BP.get(i) or {}).get('c_yrs')); ca = D.player_id.map(lambda i: (BP.get(i) or {}).get('c_apy'))
            D['yrs_left'] = np.where(cy.notna(), pd.to_numeric(cy, errors='coerce') + (CUR - base) * 0, D.yrs_left)
            D['apy_cap_pct'] = np.where(ca.notna(), pd.to_numeric(ca, errors='coerce') * 100, D.apy_cap_pct)
            D[['yrs_left', 'apy_cap_pct']] = D[['yrs_left', 'apy_cap_pct']].astype(float).fillna(0)
            ys, zp, e1, e2 = project(D, pos, Mo, prior, M, ref, base, years)
            _, parts, den = V.score(D, pos, M[pos]['W'], ref)
            for i, (x, y, z, e, ee) in enumerate(zip(D.itertuples(), ys, zp, e1, e2)):
                seen.add(x.player_id)
                b = BP.get(x.player_id, {}); v = vp.get(x.player_id, {})
                es = [[V.LAB[f], None if pd.isna(getattr(x, f, np.nan)) else round(float(getattr(x, f)), 3),
                       None if np.isnan(zz[i]) else round(float(zz[i]), 2), round(float(wt[i]), 3)] for f, (zz, wt) in parts.items()]
                out.append({'id': x.player_id, 'n': x.name, 'pos': pos, 'tm': b.get('tm') or x.team, 'age': round(float(x.age) + CUR - base, 1),
                            'x': {'zp': round(float(z), 3), 'e1': round(float(e), 3), 'e2': round(float(ee), 3), 'age': round(float(x.age), 2),
                                  'lp': round(float(x.lpick), 3), 'pick': None if pd.isna(x.draft_pick) else int(x.draft_pick), 'exp': int(x.exp),
                                  'gs': round(float(x.gs), 3), 'gsp': round(float(x.gs_prev), 3), 'yl': int(x.yrs_left), 'cap': round(float(x.apy_cap_pct), 2),
                                  'gtd': round(float(x.gtd), 3), 'sr': round(float(x.sr), 3), 'bppg': round(float(x.ppg), 2)}, 'est': es,
                            'role': {k: b.get(k) for k in ['depth', 'rival', 'rv_role', 'status', 'inj_part', 'inj_w', 'share_full', 'late_role', 'hurt']} | {'rs': [b.get(f'rs{h}') for h in range(1, 5)]} if b else None,
                            'b': base, 'gp': int(x.gp), 'ppg': round(float(x.ppg), 1), 'rec': round(float(x.rec_g), 2) if not pd.isna(x.rec_g) else 0,
                            'cg': int(x.career_g), 'tr': round(min(1, x.career_g / TRUST), 2), 'zp': round(float(z), 2), 'es': round(float(e), 2),
                            'yl': int(x.yrs_left), 'cap': round(float(x.apy_cap_pct), 1), 'y': y, 'vp': v.get('vp'),
                            'mine': len(b.get('mine') or []), 'ksf': b.get('ktc_sf') or 0, 'k1': b.get('ktc_1q') or 0})
    # rookies / no-stat players on rosters or drafted 2025-26: pure draft-capital prior
    R0 = pl[pl.position.isin(POS) & pl.rookie_season.isin([CUR - 1, CUR]) & pl.draft_pick.notna() & ~pl.gsis_id.isin(seen)]
    for x in R0.itertuples():
        lp = np.log(min(max(x.draft_pick, 1), 300))
        y = []
        for t in years:
            r, g = prior_pred(prior, x.position, t - x.rookie_season + 1, lp)
            y.append([round(r, 2), round(g, 1)])
        b = BP.get(x.gsis_id, {})
        age = (pd.Timestamp(f'{CUR}-09-01') - pd.to_datetime(x.birth_date)).days / 365.25 if not pd.isna(x.birth_date) else 22
        out.append({'id': x.gsis_id, 'n': x.display_name, 'pos': x.position, 'tm': b.get('tm') or x.latest_team, 'age': round(age, 1),
                    'b': 0, 'gp': 0, 'ppg': 0, 'rec': 0, 'cg': 0, 'tr': 0, 'zp': None, 'es': None, 'yl': None, 'cap': None, 'y': [yy + [None, None, None] for yy in y],
                    'role': {k: b.get(k) for k in ['depth', 'rival', 'rv_role', 'status', 'inj_part', 'inj_w', 'share_full', 'late_role', 'hurt']} | {'rs': [b.get(f'rs{h}') for h in range(1, 5)]} if b else None,
                    'vp': None, 'pk': int(x.draft_pick), 'rs': int(x.rookie_season), 'mine': len(b.get('mine') or []),
                    'ksf': b.get('ktc_sf') or 0, 'k1': b.get('ktc_1q') or 0})
    coef = {pos: {k: {h: [round(float(v), 4) for v in Mo[pos][h][k]] for h in range(1, 6)} for k in ['rate', 'role', 'avail', 'stay']}
            | {'n': {h: [Mo[pos][h]['n_rate'], Mo[pos][h]['n_role'], Mo[pos][h]['n_av'], Mo[pos][h]['n_games']] for h in range(1, 6)}} for pos in POS}
    # aging curve implied by the 1-yr rate model (PPG change vs age 27, everything else equal)
    aging = {pos: {a: round(float(np.dot(Mo[pos][1]['rate'][3:6], [a - 27, (a - 27) ** 2, (a - 27) ** 3 / 10])), 2) for a in range(21, 37)} for pos in POS}
    tv = true_value([{'pos': r['pos'], 'y': [yy[:2] for yy in r['y']]} for r in out], (10, 1, 2, 2, 1, 2, 1))
    for r, t in zip(out, tv):
        r['_tv'] = t
    out.sort(key=lambda r: -r['_tv'])
    for r in out:
        r.pop('_tv')
    json.dump({'years': years, 'players': out, 'bt': BT, 'coef': coef, 'aging': aging, 'trust': TRUST,
               'rate_cols': RATE_COLS, 'game_cols': GAME_COLS, 'role_cols': ROLE_COLS, 'formula_stats': {pos: [V.LAB[f] for f in M[pos]['W']] for pos in POS}, 'bt_lu': '|'.join(map(str, LU_BT))},
              open(os.path.join(HERE, '..', 'dynasty.json'), 'w'), separators=(',', ':'), allow_nan=False)
    print(len(out), 'players')
    for r in out[:30]:
        print(r['n'], r['pos'], r['age'], r['b'], [yy[:3] for yy in r['y']])
    print({p: aging[p] for p in POS})
