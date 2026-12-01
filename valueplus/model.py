"""Value+ (edge-weighted, OPS+-style).

For each position:
  1. Every Research-tab stat gets Sticky / Predicts / Edge / 2 yrs / Young / Prime / Vet
     (Edge = partial rank corr with next-season PPG after this season's PPG and age).
  2. Keep the 6-8 stats with the biggest real edge (|edge| >= .04, 300+ seasons), skipping near-duplicates (|r| > .85).
  3. z-score each stat against that season's starters at the position (QB32 / RB64 / WR96 / TE32 by PPG).
  4. Score = sum(w * z) / sum(|w|), w = the stat's edge for the player's age group (0 if it flips sign).
  5. Projected PPG = a + b * PPG z + c * Edge score + young bonus / vet adjustment (5 numbers per position, fit on history).
  6. Value+ = 100 + 15 * (proj - avg starter proj) / starter SD  -> 100 = average starter, 115 = 1 SD better.
Backtest: for each season 2021-25 everything above is re-fit using only earlier seasons.
Run order: pbp.py -> seasons.py -> model.py  (writes ../valueplus.json)"""
import pandas as pd, numpy as np, json, os
from scipy.stats import spearmanr, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
A = pd.read_pickle('/home/claude/vp/seasons.pkl')
MING, MING_CUR, CUR = 6, 4, 2026
_RS = json.load(open(os.path.join(HERE, '..', 'data.json')))['research']['stats']
FEAT = {p: [r['stat'] for r in _RS[p] if r['stat'] != 'ppg'] for p in _RS}
LAB = {r['stat']: r['label'] for p in _RS for r in _RS[p]}
LAB['ppg'] = 'Fantasy PPG'
AGEB = {'QB': (25, 31), 'RB': (24, 27), 'WR': (24, 28), 'TE': (25, 29)}
NSTART = {'QB': 32, 'RB': 64, 'WR': 96, 'TE': 32}
MAXK, MINEDGE, MAXCORR, SCALE = 8, 0.04, 0.85, 15

A['bucket'] = 'prime'
for p, (a, b) in AGEB.items():
    m = A.pos == p
    A.loc[m, 'bucket'] = np.where(A.loc[m, 'age'] <= a, 'young', np.where(A.loc[m, 'age'] > b, 'vet', 'prime'))
nx = A[['player_id', 'season', 'ppg', 'gp']]
A = A.merge(nx.assign(season=nx.season - 1).rename(columns={'ppg': 'ppg_n', 'gp': 'gp_n'}), on=['player_id', 'season'], how='left')
A = A.merge(nx.assign(season=nx.season - 2).rename(columns={'ppg': 'ppg_n2', 'gp': 'gp_n2'}), on=['player_id', 'season'], how='left')
allf = sorted({f for v in FEAT.values() for f in v} | {'ppg'})
st = A[['player_id', 'season'] + allf]
A = A.merge(st.assign(season=st.season - 1).rename(columns={f: f + '_nx' for f in allf}), on=['player_id', 'season'], how='left')
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)


def rho(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    return float(spearmanr(x[m], y[m])[0]) if m.sum() > 30 else None


def partial(x, y, z, a):
    m = ~(np.isnan(x) | np.isnan(y) | np.isnan(z) | np.isnan(a))
    if m.sum() < 40:
        return None
    rx, ry, rz = (rankdata(v[m]) for v in (x, y, z))
    aa = a[m]
    C = np.column_stack([np.ones(m.sum()), rz, aa, (aa - aa.mean()) ** 2])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def research(pos, last_target):
    """stat table using pairs whose target season <= last_target"""
    D = A[(A.pos == pos) & (A.gp >= MING)]
    P1 = D[(D.gp_n >= MING) & (D.season + 1 <= last_target)]
    P2 = D[(D.gp_n2 >= MING) & (D.season + 2 <= last_target)]
    out = []
    for f in ['ppg'] + FEAT[pos]:
        x1 = P1[f].values.astype(float)
        yrs = A.loc[(A.pos == pos) & A[f].notna(), 'season']
        r = {'stat': f, 'label': LAB[f], 'n': int((~np.isnan(x1)).sum()), 'yrs': f"{int(yrs.min())}–{str(int(yrs.max()))[2:]}",
             'stick': r3(rho(x1, P1[f + '_nx'].values.astype(float))), 'pred': r3(rho(x1, P1.ppg_n.values)),
             'edge': None if f == 'ppg' else r3(partial(x1, P1.ppg_n.values, P1.ppg.values, P1.age.values)),
             'two': None if f == 'ppg' else r3(partial(P2[f].values.astype(float), P2.ppg_n2.values, P2.ppg.values, P2.age.values))}
        for b in ['young', 'prime', 'vet']:
            S = P1[P1.bucket == b]
            r[b] = None if f == 'ppg' else r3(partial(S[f].values.astype(float), S.ppg_n.values, S.ppg.values, S.age.values))
        out.append(r)
    return out


def select(pos, rows, last_season):
    """top edge stats, no near-duplicates"""
    D = A[(A.pos == pos) & (A.gp >= MING) & (A.season <= last_season)]
    cand = sorted([r for r in rows if r['edge'] is not None and abs(r['edge']) >= MINEDGE and r['n'] >= 300],
                  key=lambda r: -abs(r['edge']))
    pick = []
    for r in cand:
        ok = True
        for q in pick:
            m = D[[r['stat'], q['stat']]].dropna()
            if len(m) > 50 and abs(spearmanr(m.iloc[:, 0], m.iloc[:, 1])[0]) > MAXCORR:
                ok = False; break
        if ok:
            pick.append(r)
        if len(pick) == MAXK:
            break
    W = {}
    for r in pick:
        W[r['stat']] = {}
        for b in ['young', 'prime', 'vet']:
            v = r[b] if r[b] is not None else r['edge']
            W[r['stat']][b] = round(v, 3) if np.sign(v) == np.sign(r['edge']) else 0.0
        W[r['stat']]['two'] = round(r['two'], 3) if r['two'] is not None and np.sign(r['two']) == np.sign(r['edge']) else 0.0
    return W


def starters(D, pos):
    return D.sort_values('ppg', ascending=False).head(NSTART[pos])


def score(D, pos, W, ref, key=None):
    """weighted z vs the reference season's starters; returns raw score + per-stat contributions"""
    S = starters(ref, pos)
    num = np.zeros(len(D)); den = np.zeros(len(D)); parts = {}
    for f, w in W.items():
        mu, sd = S[f].mean(), S[f].std()
        if not np.isfinite(sd) or sd == 0:
            continue
        z = ((D[f] - mu) / sd).clip(-3, 3).values
        wt = np.array([w[key] if key else w[b] for b in D.bucket]) if True else None
        if key:
            wt = np.full(len(D), w[key])
        has = ~np.isnan(z)
        num += np.where(has, wt * np.nan_to_num(z), 0); den += np.where(has, np.abs(wt), 0)
        parts[f] = (z, wt)
    raw = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return raw, parts, den


def valueplus(D, pos, W, ref, key=None):
    raw, parts, den = score(D, pos, W, ref, key)
    rr, _, _ = score(starters(ref, pos), pos, W, ref, key)
    return 100 + SCALE * (raw - rr.mean()) / rr.std(), parts, den


def design(D, pos, W, ref, key=None):
    raw, parts, den = score(D, pos, W, ref, key)
    S = starters(ref, pos)
    zp = (D.ppg.values - S.ppg.mean()) / S.ppg.std()
    return np.column_stack([np.ones(len(D)), zp, raw, (D.bucket.values == 'young'), (D.bucket.values == 'vet')]).astype(float), parts, den, raw, zp


def calib(pos, W, last_season, horizon):
    """Proj PPG = a + b*PPG(z vs starters) + c*Edge score + young bonus + vet adj, fit on history"""
    tcol, gcol = ('ppg_n', 'gp_n') if horizon == 1 else ('ppg_n2', 'gp_n2')
    xs, ys = [], []
    for s in range(2006, last_season + 1):
        ref = A[(A.pos == pos) & (A.season == s) & (A.gp >= MING)]
        D = ref[ref[gcol] >= MING]
        if len(D) < 20:
            continue
        X, *_ = design(D, pos, W, ref, 'two' if horizon == 2 else None)
        xs.append(X); ys.append(D[tcol].values)
    X, y = np.vstack(xs), np.concatenate(ys)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def project(D, pos, m, ref, horizon=1):
    X, parts, den, raw, zp = design(D, pos, m['W'], ref, 'two' if horizon == 2 else None)
    return X @ (m['c1'] if horizon == 1 else m['c2']), parts, den, raw, zp


def vplus(pred, refpred, pos):
    S = np.sort(refpred)[::-1][:NSTART[pos]]
    return 100 + SCALE * (pred - S.mean()) / S.std()


def build(last_target):
    """everything fit with seasons whose outcome <= last_target"""
    M = {}
    for pos in FEAT:
        rows = research(pos, last_target)
        W = select(pos, rows, last_target - 1)
        M[pos] = {'rows': rows, 'W': W, 'c1': calib(pos, W, last_target - 1, 1), 'c2': calib(pos, W, last_target - 2, 2)}
    return M


if __name__ == '__main__':
    # ---------- backtest ----------
    BT = []
    for Y in range(2021, 2026):
        M = build(Y - 1)
        preds = []
        for pos in FEAT:
            ref = A[(A.pos == pos) & (A.season == Y - 1) & (A.gp >= MING)].copy()
            ref['pred'], *_ = project(ref, pos, M[pos], ref)
            ref['vp'] = vplus(ref.pred.values, ref.pred.values, pos)
            preds.append(ref)
        P = pd.concat(preds).sort_values('pred', ascending=False).reset_index(drop=True)
        P['mrank'] = np.arange(1, len(P) + 1)
        act = A[A.season == Y].sort_values('fp', ascending=False).reset_index(drop=True)
        act['arank'] = np.arange(1, len(act) + 1)
        Pm = P.merge(act[['player_id', 'arank', 'fp', 'gp', 'ppg']].rename(columns={'fp': 'a_fp', 'gp': 'a_gp', 'ppg': 'a_ppg'}), on='player_id', how='left')
        am = act.merge(P[['player_id', 'mrank', 'pred', 'vp']], on='player_id', how='left')
        topA = set(act.player_id[:100])
        both = Pm[Pm.a_gp >= MING]
        met = {'yr': Y, 'model_hits': len(set(P.player_id[:100]) & topA),
               'naive_hits': len(set(P.sort_values('ppg', ascending=False).player_id[:100]) & topA),
               'model_rho': r3(spearmanr(both.pred, both.a_ppg)[0]), 'naive_rho': r3(spearmanr(both.ppg, both.a_ppg)[0]),
               'model_mae': round(float(np.abs(both.pred - both.a_ppg).mean()), 2),
               'naive_mae': round(float(np.abs(both.ppg - both.a_ppg).mean()), 2), 'n': int(len(both)),
               'rookies_in_top100': int((~act[:100].player_id.isin(P.player_id)).sum())}
        for pos in FEAT:
            b = both[both.pos == pos]
            met['rho_' + pos] = r3(spearmanr(b.pred, b.a_ppg)[0]); met['nrho_' + pos] = r3(spearmanr(b.ppg, b.a_ppg)[0])
        BT.append({'m': met,
                   'model': [{'r': int(x.mrank), 'id': x.player_id, 'n': x.name, 'pos': x.pos, 'tm': x.team, 'age': r3(x.age),
                              'pr': round(float(x.pred), 1), 'vp': int(round(x.vp)), 'lp': round(float(x.ppg), 1),
                              'ar': None if pd.isna(x.arank) else int(x.arank), 'appg': None if pd.isna(x.a_ppg) else round(float(x.a_ppg), 1),
                              'agp': None if pd.isna(x.a_gp) else int(x.a_gp)} for x in Pm.head(100).itertuples()],
                   'actual': [{'r': int(x.arank), 'id': x.player_id, 'n': x.name, 'pos': x.pos, 'tm': x.team, 'fp': round(float(x.fp), 1),
                               'gp': int(x.gp), 'ppg': round(float(x.ppg), 1), 'mr': None if pd.isna(x.mrank) else int(x.mrank),
                               'vp': None if pd.isna(x.vp) else int(round(x.vp))} for x in am.head(100).itertuples()]})
        print(met)

    # ---------- current (2026 stats -> 2027/2028) ----------
    M = build(CUR - 1)
    board = json.load(open(os.path.join(HERE, '..', 'data.json')))
    BP = {p['id']: p for p in board['players']}
    out, FORM = [], {}
    for pos in FEAT:
        m = M[pos]; W = m['W']
        ref = A[(A.pos == pos) & (A.season == CUR) & (A.gp >= MING_CUR)].copy()
        old = A[(A.pos == pos) & (A.season == CUR - 1) & (A.gp >= MING) & ~A.player_id.isin(ref.player_id)].copy()
        ref25 = A[(A.pos == pos) & (A.season == CUR - 1) & (A.gp >= MING)]
        ref['p1'], parts, den, ref['es'], ref['zp'] = project(ref, pos, m, ref, 1)
        ref['p2'], *_ = project(ref, pos, m, ref, 2)
        old['p1'], parts_o, den_o, old['es'], old['zp'] = project(old, pos, m, ref25, 2)
        old['p2'] = np.nan
        allp1 = np.r_[ref.p1.values, old.p1.values]
        ref['vp'] = vplus(ref.p1.values, allp1, pos); old['vp'] = vplus(old.p1.values, allp1, pos)
        ref['vp2'] = vplus(ref.p2.values, ref.p2.values, pos)
        S = starters(ref, pos)
        FORM[pos] = {'stats': [{'stat': f, 'label': LAB[f], 'w': w, 'mu': r3(S[f].mean()), 'sd': r3(S[f].std())} for f, w in W.items()],
                     'c1': [round(float(v), 2) for v in m['c1']], 'c2': [round(float(v), 2) for v in m['c2']],
                     'ppg_mu': r3(S.ppg.mean()), 'ppg_sd': r3(S.ppg.std())}
        for D, PT, DN, base in ((ref, parts, den, CUR), (old, parts_o, den_o, CUR - 1)):
            for i, x in enumerate(D.itertuples()):
                contrib = []
                for f, (z, wt) in PT.items():
                    if not np.isnan(z[i]) and DN[i] > 0:
                        contrib.append([LAB[f], round(float(z[i]), 1), round(float(wt[i] * z[i] / DN[i]), 3)])
                contrib.sort(key=lambda c: -abs(c[2]))
                bp = BP.get(x.player_id, {})
                out.append({'id': x.player_id, 'n': x.name, 'pos': pos, 'tm': bp.get('tm') or x.team, 'age': r3(x.age), 'b': base,
                            'gp': int(x.gp), 'ppg': round(float(x.ppg), 1), 'p1': round(float(x.p1), 1), 'vp': int(round(x.vp)),
                            'p2': None if pd.isna(x.p2) else round(float(x.p2), 1), 'vp2': None if base < CUR else int(round(x.vp2)),
                            'bk': x.bucket, 'es': round(float(x.es), 2), 'zp': round(float(x.zp), 2), 'mine': len(bp.get('mine') or []), 'dr': contrib[:4]})
    STATS = {pos: M[pos]['rows'] for pos in FEAT}
    for pos in FEAT:
        for r in STATS[pos]:
            w = M[pos]['W'].get(r['stat'])
            r['in'] = bool(w)
    out.sort(key=lambda r: -r['p1'])
    wk = int(pd.read_csv('/home/claude/vp/raw/week_2026.csv', usecols=['week']).week.max())
    json.dump({'asof': f'{CUR} through Week {wk}', 'stats': STATS, 'ageb': AGEB, 'players': out, 'bt': BT, 'formula': FORM,
               'nstart': NSTART, 'scale': SCALE, 'n_train': {p: int(((A.pos == p) & (A.gp >= MING) & (A.gp_n >= MING)).sum()) for p in FEAT}},
              open(os.path.join(HERE, '..', 'valueplus.json'), 'w'), separators=(',', ':'), allow_nan=False)
    for pos in FEAT:
        print(pos, [(s['label'][:22], s['w']['prime']) for s in FORM[pos]['stats']], FORM[pos]['c1'])
    for r in out[:20]:
        print(r['n'], r['pos'], r['ppg'], r['p1'], r['vp'], r['vp2'], r['dr'][:2])
