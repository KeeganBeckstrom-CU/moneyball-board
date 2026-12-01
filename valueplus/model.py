"""Advanced-stat model: per-stat stickiness / predicts / edge / 2yr / age splits,
age-aware ridge model -> projected PPG -> Value+ (100 = league average at position),
plus a 5-season out-of-sample backtest. Output: valueplus.json"""
import pandas as pd, numpy as np, json
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr, rankdata

A = pd.read_pickle('/home/claude/vp/seasons.pkl')
MING, MING_CUR, CUR = 6, 4, 2026

_RS = json.load(open('/home/claude/keeganbeckstrom-cu/moneyball-board/data.json'))['research']['stats']
FEAT = {p: ['ppg'] + [r['stat'] for r in _RS[p] if r['stat'] != 'ppg'] for p in _RS}
LAB = {r['stat']: r['label'] for p in _RS for r in _RS[p]}
AGEB = {'QB': (25, 31), 'RB': (24, 27), 'WR': (24, 28), 'TE': (25, 29)}  # young <= a, vet > b
CTX = ['age', 'age2', 'exp', 'gp', 'lpick']


def bucket(pos, age):
    a, b = AGEB[pos]
    return np.where(age <= a, 'young', np.where(age > b, 'vet', 'prime'))


A['lpick'] = np.log(A.draft_pick.fillna(300).clip(1, 300))
A['exp'] = A.exp.fillna(A.exp.median()).clip(0, 20)
A['age2'] = (A.age - 27) ** 2
nxt = A[['player_id', 'season', 'ppg', 'gp']].rename(columns={'ppg': 'ppg_n', 'gp': 'gp_n'})
A = A.merge(nxt.assign(season=nxt.season - 1), on=['player_id', 'season'], how='left')
n2 = nxt.rename(columns={'ppg_n': 'ppg_n2', 'gp_n': 'gp_n2'})
A = A.merge(n2.assign(season=n2.season - 2), on=['player_id', 'season'], how='left')
st = A[['player_id', 'season'] + sorted({f for v in FEAT.values() for f in v})]
A = A.merge(st.assign(season=st.season - 1).add_suffix('_nx').rename(columns={'player_id_nx': 'player_id', 'season_nx': 'season'}),
            on=['player_id', 'season'], how='left')
A['bucket'] = 'prime'
for p in AGEB:
    m = A.pos == p
    A.loc[m, 'bucket'] = bucket(p, A.loc[m, 'age'].values)


NSTART = {'QB': 32, 'RB': 64, 'WR': 96, 'TE': 32}
def avg_starter(pred, pos):
    v = np.sort(np.asarray(pred, float)[~np.isnan(np.asarray(pred, float))])[::-1]
    return float(v[:NSTART[pos]].mean())


def rho(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(spearmanr(x[m], y[m])[0]) if m.sum() > 30 else None


def partial(x, y, z, a):
    """rank partial corr of x with y controlling for z (PPG) and a (age)"""
    m = ~(np.isnan(x) | np.isnan(y) | np.isnan(z) | np.isnan(a))
    if m.sum() < 40:
        return None
    rx, ry, rz = (rankdata(v[m]) for v in (x, y, z))
    aa = a[m]
    C = np.column_stack([np.ones(m.sum()), rz, aa, (aa - aa.mean()) ** 2])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


r3 = lambda v: None if v is None or not np.isfinite(v) else round(v, 3)

# ---------- per-stat research table ----------
STATS = {}
for pos, feats in FEAT.items():
    D = A[(A.pos == pos) & (A.gp >= MING) & (A.season < CUR)]
    P1 = D[D.gp_n >= MING]
    P2 = D[D.gp_n2 >= MING]
    rows = []
    for f in feats:
        x1 = P1[f].values.astype(float)
        yrs = A.loc[(A.pos == pos) & A[f].notna(), 'season']
        r = {'stat': f, 'label': LAB[f], 'n': int((~np.isnan(x1)).sum()), 'yrs': f"{int(yrs.min())}–{str(int(min(yrs.max(), CUR)))[2:]}",
             'stick': r3(rho(x1, P1[f + '_nx'].values.astype(float))),
             'pred': r3(rho(x1, P1.ppg_n.values)),
             'edge': None if f == 'ppg' else r3(partial(x1, P1.ppg_n.values, P1.ppg.values, P1.age.values)),
             'pred2': r3(rho(P2[f].values.astype(float), P2.ppg_n2.values)),
             'two': None if f == 'ppg' else r3(partial(P2[f].values.astype(float), P2.ppg_n2.values, P2.ppg.values, P2.age.values))}
        for b in ['young', 'prime', 'vet']:
            S = P1[P1.bucket == b]
            r[b] = None if f == 'ppg' else r3(partial(S[f].values.astype(float), S.ppg_n.values, S.ppg.values, S.age.values))
            r['n_' + b] = int(len(S))
        rows.append(r)
    STATS[pos] = rows

# ---------- model ----------
def design(D, pos, mu=None, sd=None, med=None):
    cols = FEAT[pos] + CTX
    X = D[cols].astype(float).copy()
    if med is None:
        med, mu = X.median(), None
    X = X.fillna(med)
    if mu is None:
        mu, sd = X.mean(), X.std().replace(0, 1)
    Z = (X - mu) / sd
    y = (D.bucket.values == 'young').astype(float)[:, None]
    v = (D.bucket.values == 'vet').astype(float)[:, None]
    M = np.hstack([Z.values, Z.values * y, Z.values * v, y, v])
    return M, mu, sd, med


def fit(pos, maxseason, horizon):
    tcol, gcol = ('ppg_n', 'gp_n') if horizon == 1 else ('ppg_n2', 'gp_n2')
    D = A[(A.pos == pos) & (A.gp >= MING) & (A[gcol] >= MING) & (A.season + horizon <= maxseason)]
    M, mu, sd, med = design(D, pos)
    m = RidgeCV(alphas=np.logspace(-1, 3.5, 25)).fit(M, D[tcol].values)
    return {'m': m, 'mu': mu, 'sd': sd, 'med': med, 'n': len(D)}


def predict(F, D, pos):
    M, *_ = design(D, pos, F['mu'], F['sd'], F['med'])
    return np.clip(F['m'].predict(M), 0, None)


def contribs(F, D, pos):
    """per-player stat contributions (coef * z, age-bucket specific) -> top drivers"""
    M, *_ = design(D, pos, F['mu'], F['sd'], F['med'])
    k = len(FEAT[pos]) + len(CTX)
    c = F['m'].coef_
    base, cy, cv = c[:k], c[k:2 * k], c[2 * k:3 * k]
    Z = M[:, :k]
    y = M[:, 3 * k][:, None]; v = M[:, 3 * k + 1][:, None]
    return Z * (base + y * cy + v * cv)


# weights for the table (final model, horizon 1), per age bucket, in PPG per 1 SD
FINAL = {pos: {h: fit(pos, CUR - 1 + 0, h) for h in (1, 2)} for pos in FEAT}
for pos, rows in STATS.items():
    F = FINAL[pos][1]; k = len(FEAT[pos]) + len(CTX); c = F['m'].coef_
    for i, r in enumerate(rows):
        r['w_prime'] = round(float(c[i]), 2)
        r['w_young'] = round(float(c[i] + c[k + i]), 2)
        r['w_vet'] = round(float(c[i] + c[2 * k + i]), 2)

# ---------- backtest 2021-2025 ----------
def pool(season, ming):
    return A[(A.season == season) & (A.gp >= ming)]

BT = []
for Y in range(2021, 2026):
    preds = []
    for pos in FEAT:
        F = fit(pos, Y - 1, 1)
        D = pool(Y - 1, MING)
        D = D[D.pos == pos].copy()
        D['pred'] = predict(F, D, pos)
        D['vp'] = 100 * D.pred / avg_starter(D.pred, pos)
        preds.append(D)
    P = pd.concat(preds)
    act = A[A.season == Y][['player_id', 'name', 'pos', 'team', 'fp', 'gp', 'ppg']].copy()
    act = act.sort_values('fp', ascending=False).reset_index(drop=True)
    act['arank'] = np.arange(1, len(act) + 1)
    # PPG rank among 6+ games for fairer comparison
    P = P.sort_values('pred', ascending=False).reset_index(drop=True)
    P['mrank'] = np.arange(1, len(P) + 1)
    P['nrank'] = rankdata(-P.ppg.values, method='ordinal').astype(int)
    Pm = P.merge(act[['player_id', 'arank', 'fp', 'gp', 'ppg']].rename(columns={'fp': 'a_fp', 'gp': 'a_gp', 'ppg': 'a_ppg'}), on='player_id', how='left')
    am = act.merge(P[['player_id', 'mrank', 'pred', 'vp']], on='player_id', how='left')
    topA = set(act.player_id[:100])
    m_hit = len(set(P.player_id[:100]) & topA)
    n_hit = len(set(P.sort_values('ppg', ascending=False).player_id[:100]) & topA)
    both = Pm[Pm.a_gp >= MING]
    met = {'yr': Y, 'model_hits': m_hit, 'naive_hits': n_hit,
           'model_rho': r3(spearmanr(both.pred, both.a_ppg)[0]), 'naive_rho': r3(spearmanr(both.ppg, both.a_ppg)[0]),
           'model_mae': round(float(np.abs(both.pred - both.a_ppg).mean()), 2),
           'naive_mae': round(float(np.abs(both.ppg - both.a_ppg).mean()), 2), 'n': int(len(both)),
           'rookies_in_top100': int(act[:100].player_id.isin(P.player_id).__invert__().sum())}
    for pos in FEAT:
        b = both[both.pos == pos]
        met['rho_' + pos] = r3(spearmanr(b.pred, b.a_ppg)[0]); met['nrho_' + pos] = r3(spearmanr(b.ppg, b.a_ppg)[0])
    model_list = [{'r': int(x.mrank), 'id': x.player_id, 'n': x.name, 'pos': x.pos, 'tm': x.team, 'age': r3(x.age),
                   'pr': round(float(x.pred), 1), 'vp': int(round(x.vp)), 'lp': round(float(x.ppg), 1),
                   'ar': None if pd.isna(x.arank) else int(x.arank), 'appg': None if pd.isna(x.a_ppg) else round(float(x.a_ppg), 1),
                   'agp': None if pd.isna(x.a_gp) else int(x.a_gp)} for x in Pm.head(100).itertuples()]
    act_list = [{'r': int(x.arank), 'id': x.player_id, 'n': x.name, 'pos': x.pos, 'tm': x.team, 'fp': round(float(x.fp), 1),
                 'gp': int(x.gp), 'ppg': round(float(x.ppg), 1), 'mr': None if pd.isna(x.mrank) else int(x.mrank),
                 'vp': None if pd.isna(x.vp) else int(round(x.vp))} for x in am.head(100).itertuples()]
    BT.append({'m': met, 'model': model_list, 'actual': act_list})
    print(met)

# ---------- current Value+ (projecting 2027) ----------
board = json.load(open('/home/claude/keeganbeckstrom-cu/moneyball-board/data.json'))
BP = {p['id']: p for p in board['players']}
out = []
for pos in FEAT:
    cur = pool(CUR, MING_CUR); cur = cur[cur.pos == pos].copy(); cur['base'] = CUR
    old = pool(CUR - 1, MING); old = old[(old.pos == pos) & ~old.player_id.isin(cur.player_id)].copy(); old['base'] = CUR - 1
    F1, F2 = FINAL[pos][1], FINAL[pos][2]
    cur['p1'] = predict(F1, cur, pos); cur['p2'] = predict(F2, cur, pos)
    old['p1'] = predict(F2, old, pos); old['p2'] = np.nan  # 2025 base -> 2027 is two seasons out
    avg1 = avg_starter(np.r_[cur.p1, old.p1], pos); avg2 = avg_starter(cur.p2, pos)
    C1 = contribs(F1, cur, pos); C0 = contribs(F2, old, pos)
    names = FEAT[pos] + CTX
    for D, C in ((cur, C1), (old, C0)):
        for i, x in enumerate(D.itertuples()):
            ci = C[i]; idx = np.argsort(-np.abs(ci))
            drv = [[LAB.get(names[j], {'age': 'Age', 'age2': 'Age curve', 'exp': 'Experience', 'gp': 'Games played', 'lpick': 'Draft slot'}.get(names[j], names[j])), round(float(ci[j]), 2)] for j in idx[:4]]
            bp = BP.get(x.player_id, {})
            out.append({'id': x.player_id, 'n': x.name, 'pos': pos, 'tm': bp.get('tm') or x.team, 'age': r3(x.age),
                        'b': int(x.base), 'gp': int(x.gp), 'ppg': round(float(x.ppg), 1), 'p1': round(float(x.p1), 1),
                        'vp': int(round(100 * x.p1 / avg1)), 'p2': None if pd.isna(x.p2) else round(float(x.p2), 1),
                        'vp2': None if pd.isna(x.p2) else int(round(100 * x.p2 / avg2)), 'bk': x.bucket,
                        'mine': len(bp.get('mine') or []), 'dr': drv})
    print(pos, 'avg proj', round(avg1, 2), 'n', len(cur), len(old))

out.sort(key=lambda r: -r['p1'])
json.dump({'asof': f'{CUR} through Week {int(pd.read_csv("/home/claude/vp/raw/week_2026.csv", usecols=["week"]).week.max())}',
           'stats': STATS, 'ageb': AGEB, 'players': out, 'bt': BT,
           'n_train': {p: FINAL[p][1]['n'] for p in FEAT}, 'nstart': NSTART},
          open('/home/claude/vp/valueplus.json', 'w'), separators=(',', ':'), allow_nan=False)
print('players', len(out))
for r in out[:25]:
    print(r['n'], r['pos'], r['b'], r['ppg'], r['p1'], r['vp'], r['vp2'])
