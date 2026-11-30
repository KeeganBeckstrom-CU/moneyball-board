/* Check Sleeper: the board's model numbers come from data.json (built offline), but your leagues change every week.
   Tapping "Check Sleeper" reads each league straight from Sleeper's public API (records, standings, this week's
   opponent, your roster and injury tags), saves it on this phone, and reloads. Nothing leaves the browser. */
(function () {
  const KEY = 'mbLive1', USER = 'keeganbeckstrom', API = 'https://api.sleeper.app/v1';
  const get = (u) => fetch(API + u, { cache: 'no-store' }).then((r) => { if (!r.ok) throw new Error(r.status + ' ' + u); return r.json(); });
  const short = (p) => (p.first_name ? p.first_name[0] + ' ' : '') + (p.last_name || p.full_name || '');
  const TAG = { Questionable: 'Q', Doubtful: 'D', Out: 'Out', IR: 'IR', PUP: 'PUP', Sus: 'Sus', COV: 'COV', NA: 'NA' };

  // Called by index.html right after data.json loads, before anything is drawn.
  window.mbOverlay = function (D) {
    let s = null; try { s = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch (e) {}
    if (!s || !s.leagues || !(s.at > Date.parse(D.asof + 'T23:59:59'))) return;
    for (const L of D.leagues) {
      const n = s.leagues[L.id]; if (!n) continue;
      const projOf = new Map(L.players.map((p) => [p.pid, p.proj]));
      Object.assign(L, n.info);
      if (n.players) L.players = n.players.map((p) => ({ ...p, proj: projOf.has(p.pid) ? projOf.get(p.pid) : null }));
    }
    D.live = s;
  };

  async function check(btn, out, D) {
    btn.disabled = true; out.textContent = 'Reading your leagues from Sleeper…';
    try {
      const [state, me] = await Promise.all([get('/state/nfl'), get('/user/' + USER)]);
      const wk = state.display_week || state.week;
      out.textContent = 'Reading the Sleeper player list (a few MB, once per check)…';
      const all = await get('/players/nfl');
      const gsis = (sid) => (all[sid] && all[sid].gsis_id ? String(all[sid].gsis_id).trim() : '');
      const res = { at: Date.now(), week: wk, leagues: {} };
      let done = 0;
      for (const L of D.leagues || []) {
        out.textContent = `Reading ${L.name} (${++done}/${D.leagues.length})…`;
        const [users, rosters, mus] = await Promise.all([get(`/league/${L.id}/users`), get(`/league/${L.id}/rosters`), get(`/league/${L.id}/matchups/${wk}`).catch(() => [])]);
        const name = (r) => { const u = users.find((x) => x.user_id === r.owner_id); return (u && (u.metadata && u.metadata.team_name || u.display_name)) || 'Team ' + r.roster_id; };
        const rec = (r) => { const t = r.settings || {}; return t.wins + '-' + t.losses + (t.ties ? '-' + t.ties : ''); };
        const mine = rosters.find((r) => r.owner_id === me.user_id || (r.co_owners || []).includes(me.user_id));
        if (!mine) continue;
        const info = { wk, winp: null, proj: null, oproj: null };
        if (L.kind !== 'guillotine') {
          info.rec = rec(mine);
          const pts = (r) => (r.settings.fpts || 0) + (r.settings.fpts_decimal || 0) / 100;
          const order = rosters.slice().sort((a, b) => (b.settings.wins - a.settings.wins) || (pts(b) - pts(a)));
          info.rank = (order.indexOf(mine) + 1) + '/' + rosters.length;
          const m = mus.find((x) => x.roster_id === mine.roster_id);
          const o = m && m.matchup_id != null && mus.find((x) => x.matchup_id === m.matchup_id && x.roster_id !== mine.roster_id);
          const or = o && rosters.find((r) => r.roster_id === o.roster_id);
          info.opp = or ? `${name(or)} (${rec(or)})` : 'No game this week';
        }
        const starters = new Set(mine.starters || []), ir = new Set(mine.reserve || []), tx = new Set(mine.taxi || []);
        const players = (mine.players || []).map((sid) => {
          const p = all[sid] || {};
          return { slot: starters.has(sid) ? 'S' : ir.has(sid) ? 'IR' : tx.has(sid) ? 'TX' : 'B', name: short(p) || sid,
            pos: p.position || '', team: p.team || 'FA', status: TAG[p.injury_status] || p.injury_status || '', pid: gsis(sid) };
        });
        res.leagues[L.id] = { info, players };
      }
      localStorage.setItem(KEY, JSON.stringify(res));
      out.textContent = 'Updated. Reloading…';
      setTimeout(() => location.reload(), 400);
    } catch (e) {
      out.textContent = 'Sleeper check failed: ' + e.message + '. Try again in a minute.';
      btn.disabled = false;
    }
  }

  window.mbLiveUI = function (D) {
    const a = document.getElementById('asof'); if (!a) return;
    const box = document.createElement('div'); box.className = 'live-row';
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'live-btn'; btn.textContent = '↻ Check Sleeper';
    const out = document.createElement('span'); out.className = 'live-note';
    const t = D.live ? new Date(D.live.at) : null;
    out.textContent = t ? `Leagues, records and rosters from Sleeper ${t.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })} ${t.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })} (Week ${D.live.week}). Model stats still through Week ${D.lastweek}.`
      : `Records and rosters are from ${D.asof}. Tap to pull the latest from Sleeper.`;
    btn.onclick = () => check(btn, out, D);
    box.append(btn, out); a.after(box);
  };
  const css = document.createElement('style');
  css.textContent = '.live-row{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:6px 0 10px}.live-btn{min-height:40px;padding:0 14px;border-radius:10px;border:1px solid var(--line);background:var(--panel);color:inherit;font:600 14px system-ui,sans-serif;cursor:pointer}.live-btn:disabled{opacity:.6}.live-note{color:var(--mute);font-size:13px;flex:1 1 220px}';
  document.head.appendChild(css);
})();
