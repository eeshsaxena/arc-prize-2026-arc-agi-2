#!/usr/bin/env python3
"""verify-data v1 [M from V]: is "a Flash-Next asset upload is followed by a +13..+18 jump" evidence FOR Flash-Next,
or just the mid/late-October jump wave that hit teams with no Flash-Next asset as well?

Input (read-only): gold2/lb-evidence/out/trajectories_top140.json (public LB history pulled 10-27 20:06 UTC by the
lb-evidence miner; 'jumps' = [date, new best score, minutes]) and gold2/lb-evidence/out/team_stack_class.csv
(recipe classes; class C = Flash-Next asset holders, attribution [U]).
Window: 10-13 .. 10-27 (the period when every Flash-Next asset-team jump happened). A "jump" = best score rising by
>= 13 points within 5 days. Base population: teams whose best on 10-12 was 28-46 (the lb-evidence base-rate band).
Run: python -X utf8 v1_jump_wave.py"""
import csv, datetime as dt, json

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/out/'
traj = json.load(open(R + 'trajectories_top140.json', encoding='utf-8'))
cls = {}
for row in csv.DictReader(open(R + 'team_stack_class.csv', encoding='utf-8')):
    cls[row['team']] = row['recipe_class'][:1]

D = lambda s: dt.date.fromisoformat(s[:10])
W0, W1 = D('2026-10-13'), D('2026-10-27')


def best_on(jumps, day):
    b = None
    for d, sc, _ in jumps:
        if D(d) <= day:
            b = sc if b is None else max(b, sc)
    return b


rows = []
for tid, t in traj.items():
    j = t['jumps']
    b0 = best_on(j, D('2026-10-12'))
    maxj, at = 0.0, None
    for d, sc, _ in j:
        dd = D(d)
        if not (W0 <= dd <= W1):
            continue
        prev = best_on(j, dd - dt.timedelta(days=5)) or 0.0
        if prev > 0 and sc - prev > maxj:
            maxj, at = sc - prev, d
    rows.append(dict(team=t['team'], rank=t['rank'], score=t['score'], b0=b0, maxj=maxj, at=at,
                     cls=cls.get(t['team'], '-')))

band = [r for r in rows if r['b0'] is not None and 28 <= r['b0'] <= 46]
jumpers = [r for r in band if r['maxj'] >= 13]
print(f'top-140 teams: {len(rows)}; with best 28-46 on 10-12: {len(band)}; of those with a >=13 jump in 5 days '
      f'during 10-13..10-27: {len(jumpers)} ({100 * len(jumpers) / max(1, len(band)):.0f}%)')
fn = [r for r in band if r['cls'] == 'C']
fnj = [r for r in fn if r['maxj'] >= 13]
other = [r for r in band if r['cls'] != 'C']
oj = [r for r in other if r['maxj'] >= 13]
print(f'   Flash-Next asset teams (class C) in band: {len(fn)}, jumped: {len(fnj)}')
print(f'   all other teams in band: {len(other)}, jumped: {len(oj)} ({100 * len(oj) / max(1, len(other)):.0f}%)')
print(f'   of the {len(jumpers)} jumpers, {len(fnj)} hold public Flash-Next assets, {len(jumpers) - len(fnj)} do not')
print('\njumpers (best on 10-12 in 28-46, >= +13 within 5 days, 10-13..10-27), sorted by jump:')
for r in sorted(jumpers, key=lambda r: -r['maxj']):
    print(f"   #{r['rank']:>3} {r['team'][:34]:34s} class {r['cls']}  10-12 best {r['b0']:5.2f}  jump +{r['maxj']:5.2f} "
          f"to {r['at']}  now {r['score']:.2f}")
print('\nclass-C (Flash-Next asset) teams, all, with their 10-13..10-27 max 5-day jump:')
for r in sorted([r for r in rows if r['cls'] == 'C'], key=lambda r: r['rank']):
    print(f"   #{r['rank']:>3} {r['team'][:34]:34s} 10-12 best {r['b0']}  max 5-day jump +{r['maxj']:.2f} ({r['at']})  now {r['score']:.2f}")
