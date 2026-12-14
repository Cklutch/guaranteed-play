# Provenance script for data/raw/college_production_backfill.csv (run 2026-12-14).
# Inputs: a sparse clone of sportsdataverse/cfbfastR-data (player_stats/csv, 2016-2025)
# and nflverse players.csv + combine.csv; paths below are from the session that built it.
"""Fill dominator (yards-only) and breakout age for the players in the
missing-data sheet, from cfbfastR play-by-play player stats (2016-2025),
nflverse birth dates, and nflverse Combine results."""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

PBP = '/home/claude/sportsdataverse/cfbfastr-data/player_stats/csv/player_stats_{}.csv'


def norm(n):
    n = unicodedata.normalize('NFKD', str(n)).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r"[.'’\-]", '', n)
    n = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', n)
    return re.sub(r'\s+', ' ', n).strip()


def norm_school(s):
    s = str(s).lower()
    s = s.replace('(fl)', '').replace('(oh)', '')
    s = re.sub(r'\bst\.?$', 'state', s.strip())
    s = re.sub(r'\bst\.? ', 'state ', s)
    s = s.replace('col.', 'college').replace('ala-birmingham', 'uab').replace('central florida', 'ucf')
    s = s.replace('southern california', 'usc').replace('mississippi', 'ole miss') if s.strip() == 'mississippi' else s
    s = re.sub(r'[^a-z ]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


# --- the players to fill
wr = json.load(open('/home/claude/out/wr_rows.json'))
rb = json.load(open('/home/claude/out/rb_rows.json'))
targets = [dict(player=r[1], pos='WR', cls=r[2], college=r[8]) for r in wr] + \
          [dict(player=r[1], pos='RB', cls=r[2], college=r[9]) for r in rb]
names = {norm(t['player']) for t in targets}
ALIAS = {'kevin concepcion': 'kc concepcion', 'reginald virgil': 'reggie virgil', 'keandre lambert': 'keandre lambertsmith',
         'jerrod means': 'bub means', 'markeise irving': 'bucky irving', 'cameron skattebo': 'cam skattebo',
         'jacory merritt': 'jacory croskeymerritt', 'jamarion miller': 'jam miller', 'remahn davis': 'ray davis'}

# --- per-season player and team totals (team = offense on the row; a few rows carry the other team,
# so a player's yards also count rows where his team is listed as the opponent)
pl_rows, tm_rows, games = [], [], []
for yr in range(2016, 2026):
    d = pd.read_csv(PBP.format(yr), usecols=['game_id', 'play_id', 'team', 'opponent', 'reception_player', 'reception_yds',
                                             'completion_yds', 'rush_player', 'rush_yds'], low_memory=False)
    d = d.drop_duplicates(['game_id', 'play_id'])
    tm = d.groupby('team').agg(team_pass=('completion_yds', 'sum'), team_rush=('rush_yds', 'sum')).reset_index()
    g = pd.concat([d[['game_id', 'team']], d[['game_id', 'opponent']].rename(columns={'opponent': 'team'})]).drop_duplicates()
    tm = tm.merge(g.groupby('team').size().rename('games').reset_index(), on='team', how='left')
    tm['season'] = yr
    tm_rows.append(tm)
    for kind, pcol, ycol in [('rec', 'reception_player', 'reception_yds'), ('rush', 'rush_player', 'rush_yds')]:
        x = d.dropna(subset=[pcol]).copy()
        x['n'] = x[pcol].map(norm).replace(ALIAS)
        x = x[x.n.isin(names)]
        a = x.groupby(['n', 'team', 'opponent'])[ycol].sum().reset_index().rename(columns={ycol: 'yds'})
        gp = x.groupby(['n', 'team']).game_id.nunique().rename('pg').reset_index()
        a = a.merge(gp, on=['n', 'team'], how='left')
        a['kind'] = kind
        a['season'] = yr
        pl_rows.append(a)
pl = pd.concat(pl_rows)
tm = pd.concat(tm_rows)
team_names = tm.team.unique()
school_map = {norm_school(t): t for t in team_names}
manual_school = {'Miami (FL)': 'Miami', 'Mississippi': 'Ole Miss', 'Boston Col.': 'Boston College', 'Ala-Birmingham': 'UAB',
                 'Central Florida': 'UCF', 'Connecticut': 'UConn', 'Western Kentucky': 'Western Kentucky',
                 'North Dakota St.': 'North Dakota State', 'Georgia St.': 'Georgia State', 'New Hampshire': 'New Hampshire'}


def to_team(college):
    if college in manual_school and manual_school[college] in team_names:
        return manual_school[college]
    return school_map.get(norm_school(college))


# player-season by team: yards when listed on offense for team T, plus rows where T was listed as opponent
def player_seasons(n, kind):
    x = pl[(pl.n == n) & (pl.kind == kind)]
    out = {}
    for (season), xs in x.groupby('season'):
        teams = set(xs.team) | set(xs.opponent)
        best = None
        for t in teams:
            y = xs[(xs.team == t)].yds.sum() + xs[(xs.opponent == t) & (xs.team != t)].yds.sum() * 0  # placeholder
            y = xs[xs.team == t].yds.sum()
            if best is None or y > best[1]:
                best = (t, y)
        t = best[0]
        y = xs[xs.team == t].yds.sum() + xs[(xs.opponent == t)].yds.sum()
        # how many distinct teams had this name with real volume (name collision check)
        vol = xs.groupby('team').yds.sum()
        others = vol[(vol.index != t) & (vol >= 100)]
        pg = xs[xs.team == t].pg.max()
        out[season] = dict(team=t, yds=float(y), collision=len(others) > 0, pg=0 if pd.isna(pg) else int(pg))
    return out


# --- birth dates (nflverse players) and Combine
P = pd.read_csv('/home/claude/nfl2026/players.csv', low_memory=False)
P['n'] = P.display_name.map(norm)
C = pd.read_csv('/home/claude/nfl2026/combine.csv')
C['n'] = C.player_name.map(norm)

results = []
for t in targets:
    n = norm(t['player'])
    kind = 'rec' if t['pos'] == 'WR' else 'rush'
    final_season = t['cls'] - 1
    fteam = to_team(t['college'])
    ps = player_seasons(n, kind)
    notes = []
    # keep seasons up to the final season; if the final season's team doesn't match his college, flag
    ps = {s: v for s, v in ps.items() if s <= final_season}
    if final_season in ps and fteam and ps[final_season]['team'] != fteam:
        notes.append(f"final-season team in data is {ps[final_season]['team']}, not {t['college']}")
    if fteam is None:
        notes.append(f"couldn't match college '{t['college']}' to a team in the data")
    # drop seasons with a name collision
    coll = [s for s, v in ps.items() if v['collision']]
    if coll:
        notes.append('another player with this name in ' + ', '.join(map(str, coll)) + '; used his team only')

    def share(s):
        v = ps[s]
        row = tm[(tm.season == s) & (tm.team == v['team'])]
        if row.empty:
            return None, None
        r0 = row.iloc[0]
        denom = r0.team_pass if kind == 'rec' else r0.team_rush
        return (100 * v['yds'] / denom if denom else None), int(r0.games)

    dom = None
    if t['pos'] == 'WR':
        use = final_season
        if final_season in ps:
            _, g0 = share(final_season)
            if g0 and ps[final_season]['pg'] < 0.5 * g0:
                earlier = [s for s in sorted(ps, reverse=True) if s < final_season and share(s)[1] and ps[s]['pg'] >= 0.5 * share(s)[1]]
                if earlier:
                    use = earlier[0]
                    notes.append(f"played {ps[final_season]['pg']} of {g0} games in {final_season}; dominator uses {use}, his last full season")
        if use in ps:
            dom, g = share(use)
            if g is not None and g < 8:
                notes.append(f'only {g} of his team’s games in {final_season} are in the data (likely FCS); left blank')
                dom = None
        else:
            notes.append(f'no {final_season} receiving stats in the data')
    else:
        ys, ts, low = 0.0, 0.0, []
        for s, v in ps.items():
            row = tm[(tm.season == s) & (tm.team == v['team'])]
            if row.empty:
                continue
            if row.iloc[0].games < (5 if s == 2020 else 8):
                low.append(s)
                continue
            ys += v['yds']
            ts += row.iloc[0].team_rush
        dom = 100 * ys / ts if ts else None
        if low:
            notes.append('seasons skipped, too few games in the data (likely FCS): ' + ', '.join(map(str, low)))
        if not ps:
            notes.append('no college rushing stats in the data')
            dom = None

    # breakout age (WR only)
    bo = None
    bo_season = None
    birth = None
    if t['pos'] == 'WR':
        cand = P[(P.n == n)]
        if len(cand) > 1:
            cand = cand[cand.draft_year == t['cls']] if (cand.draft_year == t['cls']).any() else cand[cand.rookie_season == t['cls']]
        if n == 'kaden prather':
            birth = pd.Timestamp('2002-09-06')  # not in nflverse; ESPN and Wikipedia list Sept 6, 2002
        elif len(cand) == 1 and pd.notna(cand.iloc[0].birth_date):
            birth = pd.Timestamp(cand.iloc[0].birth_date)
        else:
            notes.append('no birth date found')
        seasons_ok = []
        for s in sorted(ps):
            sh, g = share(s)
            if sh is None or (g is not None and g < (5 if s == 2020 else 8)):
                continue
            seasons_ok.append(s)
            if sh >= 20 and bo_season is None:
                bo_season = s
        if birth is not None and seasons_ok:
            if bo_season is not None:
                bo = round((pd.Timestamp(f'{bo_season}-09-01') - birth).days / 365.25, 1)
            else:
                bo = 'none'
        if min(ps) > 2016 if ps else False:
            pass

    # Combine (RB 40 and weight)
    forty = wt = None
    if t['pos'] == 'RB':
        c = C[(C.n == n) & (C.draft_year.fillna(C.season) == t['cls'])]
        if c.empty:
            c = C[(C.n == n) & (C.season == t['cls'])]
        if len(c) == 1:
            forty = None if pd.isna(c.iloc[0].forty) else float(c.iloc[0].forty)
            wt = None if pd.isna(c.iloc[0].wt) else float(c.iloc[0].wt)

    results.append(dict(player=t['player'], pos=t['pos'], cls=t['cls'], college=t['college'],
                        dominator=None if dom is None else round(dom, 1), breakout_age=bo, breakout_season=bo_season,
                        forty=forty, weight=wt, seasons=sorted(ps), notes='; '.join(notes)))

R = pd.DataFrame(results)
R.to_csv('/home/claude/cfb/filled.csv', index=False)
pd.set_option('display.width', 250)
print(R.drop(columns=['seasons']).to_string())
