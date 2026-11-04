# Count submissions that finish scoring before the deadline under the rules:
# 1 per UTC day, 1 pending at a time, must FINISH by 2026-11-02 23:59 UTC (ARC 2024 host precedent).
from datetime import datetime, timedelta
DL = datetime(2026, 11, 2, 23, 59)
def run(first, T_h, react_h, label):
    t = first; used_days = set(); n = 0; log = []
    while True:
        d = t.date()
        if d in used_days:
            t = datetime(d.year, d.month, d.day) + timedelta(days=1)
        t = t + timedelta(hours=0)
        land = t + timedelta(hours=T_h)
        if land > DL: log.append("late:%s->%s" % (t.strftime("%m-%d %H:%M"), land.strftime("%m-%d %H:%M"))); break
        used_days.add(t.date()); n += 1; log.append(t.strftime("%m-%d %H:%M"))
        # next submit: after landing, at earliest next UTC day if same day used, plus human reaction delay
        nxt = land + timedelta(hours=react_h)
        t = nxt
    print("%-34s T=%4.1fh react=%3.1fh -> %2d scored | %s" % (label, T_h, react_h, n, " ".join(log)))
start = datetime(2026, 10, 23, 9, 0)
for T in (14, 15.5, 17.5):
    for react in (0, 3.5):
        run(start, T, react, "current regime (10-16..10-21)")
for T in (26, 36, 45):
    run(start, T, 0, "10-06..10-13 regime (queue 14-33h)")
run(datetime(2026, 10, 24, 3, 30), 17.5, 3.5, "skip today, 17.5h, 3.5h react")
