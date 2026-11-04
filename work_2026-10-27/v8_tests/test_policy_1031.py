"""saturday_go.py's 10-31 policy (Eesh: "do whatever helps me win the competition"): S2 / S3 go to the path-fixed build
with the best offline EV whose own G-C PASSed (ROWS8 builds also need G-R PASS, T builds X1TK GO + T SPEED PASS);
plain builds stay the fallback. In process, no CLI call (the submissions come from --subs-csv files), nothing pushed.
Run: python v8_tests/test_policy_1031.py
"""
import argparse, contextlib, io, os, sys, tempfile

os.environ["SATGO_EV_POLICY"] = "1"
os.environ["SATGO_TEST"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, W27)
os.environ["SATGO_KAGGLE"] = os.path.join(HERE, "fake_kaggle.py")
import v8_common as C  # noqa: E402
import saturday_go as SG  # noqa: E402

HDR = "ref,fileName,date,description,status,publicScore,privateScore\n"
V7 = ('57675966,submission.json,2026-10-26 18:59:30,hybrid-v4b version 7 draw 2 (34.72 config): v6,'
      'SubmissionStatus.COMPLETE,34.86,\n'
      '57592836,submission.json,2026-10-24 11:33:37,"hybrid-v4b version 7: v6",SubmissionStatus.COMPLETE,34.72,\n')
S1P = "57830641,submission.json,2026-10-31 07:13:28,hybrid-v73 version 1: v7.3,SubmissionStatus.PENDING,,\n"
S1C = "57830641,submission.json,2026-10-31 07:13:28,hybrid-v73 version 1: v7.3,SubmissionStatus.COMPLETE,35.10,\n"
S1E = "57830641,submission.json,2026-10-31 07:13:28,hybrid-v73 version 1: v7.3,SubmissionStatus.ERROR,,\n"
S1L = "57830641,submission.json,2026-10-31 07:13:28,hybrid-v73 version 1: v7.3,SubmissionStatus.COMPLETE,29.50,\n"
td = tempfile.mkdtemp()
a = argparse.Namespace(subs_csv=os.path.join(td, "s.csv"))


def S_of(**g):
    p = os.path.join(td, "st.json")
    if os.path.exists(p):
        os.remove(p)
    S = SG.State(p)
    S.d["t0"] = "2026-10-31T03:01:03Z"
    for n, v in g.items():
        k = S.k(n)
        k.update(version=1, status="RUNNING" if v == "PENDING" else "COMPLETE")
        if v != "PENDING":
            k.update(verdict=v, verdict_version=1)
        if n == "rows8" and v == "PASS":
            k["booking"] = "+0.45"
    return S


def dec(S, rows, now):
    open(a.subs_csv, "w").write(HDR + "".join(rows) + V7)
    os.environ["SATGO_NOW"] = now
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        r = SG.decide(S, a, record=False)
    return r, b.getvalue()


SUN = "2026-11-01T08:00:00Z"
# while S1 scores: the pushes the policy asks for
r, o = dec(S_of(v73="PASS", rows8="PENDING", v74="READOUT_ERROR", x1t="PENDING", v73p="PENDING"), [S1P],
           "2026-10-31T08:00:00Z")
C.check("P1 S1 scoring, rows8 rerun running, X1TK pending: push nothing (quota rule 10-31 12:00: v7.4p only after G-R PASS)",
        r["config"] is None and r["command"] is None and r["push"] == [], (r, o[-400:]))
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="GO", v73p="PASS"), [S1P], "2026-10-31T14:00:00Z")
C.check("P2 X1TK GO, G-R FAIL: push v7.3p T1.0 only (no ROWS8 build after a G-R FAIL)", r["push"] == ["v73tp"], r)
r, o = dec(S_of(v73="PASS", rows8="PENDING", x1t="GO", v73p="PASS", v74p="PENDING", v73tp="PENDING"), [S1P],
           "2026-10-31T14:00:00Z")
C.check("P3 X1TK GO, G-R pending, v7.4p running: push nothing (v7.4p T1.0 waits for G-R PASS and v7.4p's G-C PASS)",
        r["push"] == [], r)
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="PENDING", v73p="PASS"), [S1P], "2026-10-31T12:20:00Z")
C.check("P3b G-R PASS, X1TK pending: push v7.4p only", r["push"] == ["v74p"], r)
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="GO", v73p="PASS", v74p="PENDING"), [S1P], "2026-10-31T13:20:00Z")
C.check("P3c X1TK GO, v7.4p still running: push v7.3p T1.0 only (its twin v7.3p PASSed)", r["push"] == ["v73tp"], r)
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="GO", v73p="PASS", v74p="PASS", v73tp="PENDING"), [S1P],
           "2026-10-31T14:20:00Z")
C.check("P3d v7.4p G-C PASS: push v7.4p T1.0", r["push"] == ["v74tp"], r)
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="GO", v73p="FAIL", v74p="FAIL"), [S1P], "2026-10-31T14:20:00Z")
C.check("P3e both T 0.6 twins FAILed G-C: no T build is pushed", r["push"] == [], r)
# S2 choices once S1 has landed
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S1C], SUN)
C.check("P4 S1 healthy, G-R FAIL, v7.3p PASS -> S2 = v7.3p version 1 (not a plain v7.3 draw)",
        r["config"] == "v73p" and r["command"].endswith("1 30 arc-agi2-hybrid-v73p") and "10-31 policy" in o, (r, o[-500:]))
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="NO-GO", v73p="PASS", v74p="PASS"), [S1C], SUN)
C.check("P5 G-R PASS + v7.4p PASS -> S2 = v7.4p (EV +0.98 > +0.53)",
        r["config"] == "v74p" and r["command"].endswith("1 30 arc-agi2-hybrid-v74p"), (r, o[-500:]))
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="NO-GO", v73p="PASS", v74p="FAIL"), [S1C], SUN)
C.check("P6 v7.4p G-C FAIL -> S2 = v7.3p", r["config"] == "v73p", r)
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S1E], SUN)
C.check("P7 S1 ERROR (e.g. an old-layout host) -> S2 = v7.3p, no 'ask Eesh'",
        r["config"] == "v73p" and r["command"] and "ask Eesh" not in o, (r, o[-500:]))
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S1L], SUN)
C.check("P8 S1 unhealthy (29.50) -> S2 = v7.3p all the same", r["config"] == "v73p" and r["command"], r)
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="FAIL"), [S1C], SUN)
C.check("P9 no path-fixed build passed, S1 healthy -> the 10-28 rule: S2 = v7.3 draw 2",
        r["config"] == "v73" and r["command"].endswith("1 30 arc-agi2-hybrid-v73 2"), r)
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="FAIL"), [S1E], SUN)
C.check("P10 no path-fixed build passed, S1 ERROR -> ask Eesh (no command)", r["command"] is None and "ask Eesh" in o, o[-400:])
r, o = dec(S_of(v73="PASS", rows8="PASS", x1t="GO", v73p="PASS", v73tp="PASS"), [S1C], SUN)
C.check("P11 X1TK GO + v7.3p T1.0 PASS but no pulled outputs (T SPEED INVALID) -> v7.3p, not the T build",
        r["config"] == "v73p", r)
# arming: today's slot used and a better build still running -> not armed; final once nothing can change
r, o = dec(S_of(v73="PASS", rows8="PENDING", x1t="NO-GO", v73p="PASS", v74p="PENDING"),
           [S1C.replace("2026-10-31 07:13:28", "2026-11-01 02:00:00")], "2026-11-01T09:00:00Z")
C.check("P12 S1 landed but dated today (slot used) while v7.4p still runs: NOT ARMED (re-decided later)",
        r["config"] == "v73p" and r["command"] is None and "NOT ARMED" in o, (r, o[-500:]))
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"),
           [S1C.replace("2026-10-31 07:13:28", "2026-11-01 02:00:00")], "2026-11-01T09:00:00Z")
C.check("P13 slot used, nothing better can come: armed early (the poller waits for 00:00 UTC)",
        r["command"] and "today's UTC slot" in o, (r, o[-500:]))
# S3 and the cap
S2C = "57900000,submission.json,2026-11-01 09:00:00,hybrid-v73p version 1: v7.3p,SubmissionStatus.COMPLETE,35.30,\n"
S2P = S2C.replace("COMPLETE,35.30", "PENDING,")
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S2P, S1C], "2026-11-02T01:00:00Z")
C.check("P14 S3 waits while S2 (v7.3p) scores", r["command"] is None and "S3: -  <- WAIT: S2" in o, o[-400:])
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S2C, S1C], "2026-11-02T08:00:00Z")
C.check("P15 S3 after S2 = v7.3p landed: v7.3p draw 2", r["config"] == "v73p"
        and r["command"].endswith("1 30 arc-agi2-hybrid-v73p 2"), (r, o[-400:]))
S3C = "57950000,submission.json,2026-11-02 08:00:00,hybrid-v73p version 1 draw 2: v7.3p,SubmissionStatus.COMPLETE,35.0,\n"
r, o = dec(S_of(v73="PASS", rows8="FAIL", x1t="NO-GO", v73p="PASS"), [S3C, S2C, S1C], "2026-11-02T20:00:00Z")
C.check("P16 three in: no 4th", r["command"] is None and "S4" in o, o[-300:])
subs = SG.read_subs(argparse.Namespace(subs_csv=a.subs_csv))
C.check("P17 read_subs counts v7.3p submissions as ours (cfg v73p, draw 2)",
        [(s["cfg"], s["draw"]) for s in subs if s["cfg"] != "v7"] == [("v73", 1), ("v73p", 1), ("v73p", 2)], subs)
os.environ["SATGO_NOW"] = SUN
S = S_of(v73="PASS", rows8="PASS", x1t="NO-GO", v73p="PASS", v74p="PASS")
C.check("P18 offline EV: v7.3p = v7.3 (+0.53), v7.4p = v7.4 (+0.98 at +0.45)",
        [round(SG.ev(S, c), 2) for c in ("v73", "v73p", "v74", "v74p")] == [0.53, 0.53, 0.98, 0.98],
        [round(SG.ev(S, c), 2) for c in ("v73", "v73p", "v74", "v74p")])
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
