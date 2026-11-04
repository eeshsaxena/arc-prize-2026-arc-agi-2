"""Stage the X1-T rental kit in this directory, so /workspace/kit_x1t on the box is a plain copy of it.

  python make_kit_x1t.py

Copies (each source's sha256 is checked against the value pinned here, so a changed source stops the build):
  qwen_phase.py                          <- work_2026-10-27/meas1/qwen_phase.py (= v7_snapshot; the copy MEAS-1, EXP-T
                                            and G-TB1 ran; its prompt reproduces all 48 baseline prompt token counts)
  arc-agi_evaluation2_challenges.json    <- kaggle/combined/ (the copy the 10-07 G2c baseline ran: its b6f77b65_0 is
  arc-agi_evaluation2_solutions.json        the NVARC copy's b6f77b65_1, see g2c_baseline_per_output.json)
  g2c_targets.json                       <- work_2026-10-07/qwen_box/g2c_targets.json (the baseline's key order)
  g2c_baseline_per_output.json           <- gold_rental/kit/ (the 15/48 baseline rows; the prompt check and the scorer)
  setup.sh                               <- gold_rental/kit/setup.sh (vLLM 0.27.1 venv + Qwen3.8-27B-FP8 @ 017b9c7a)
The kit's own files (g2c_x1t.py, run_x1t.sh, start_x1t.sh, x1t_self_guard.py, x1t_score.py, pull_x1t.sh,
x1t_power.py, X1T_PREREG.md, this file) are written by hand. MANIFEST.sha256 covers every kit file; start_x1t.sh and run_x1t.sh
check it with sha256sum -c before anything runs.
"""
import hashlib, json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
W07, W27 = os.path.join(ROOT, "work_2026-10-07"), os.path.join(ROOT, "work_2026-10-27")
COPY = {"qwen_phase.py": (os.path.join(W27, "meas1", "qwen_phase.py"), "e9af5b5ae9bd0fcb"),
        "arc-agi_evaluation2_challenges.json": (os.path.join(ROOT, "kaggle", "combined",
                                                             "arc-agi_evaluation2_challenges.json"), "bd9a3bdd8d176764"),
        "arc-agi_evaluation2_solutions.json": (os.path.join(ROOT, "kaggle", "combined",
                                                            "arc-agi_evaluation2_solutions.json"), "e8b49629e2683adb"),
        "g2c_targets.json": (os.path.join(W07, "qwen_box", "g2c_targets.json"), "c4332820fe33dd35"),
        "g2c_baseline_per_output.json": (os.path.join(W27, "gold_rental", "kit", "g2c_baseline_per_output.json"),
                                         "d5792dd39ca330ed"),
        "setup.sh": (os.path.join(W27, "gold_rental", "kit", "setup.sh"), "22e9ece5d1493cea")}
OWN = ["X1T_PREREG.md", "g2c_x1t.py", "run_x1t.sh", "start_x1t.sh", "x1t_self_guard.py", "x1t_score.py", "pull_x1t.sh",
       "make_kit_x1t.py", "x1t_power.py"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731


def main():
    for name, (src, pin) in COPY.items():
        got = sha(src)
        assert got.startswith(pin), (name, src, got[:16], "expected", pin)
        shutil.copyfile(src, os.path.join(HERE, name))
    keys = json.load(open(os.path.join(HERE, "g2c_targets.json")))
    base = json.load(open(os.path.join(HERE, "g2c_baseline_per_output.json")))["outputs"]
    tasks = json.load(open(os.path.join(HERE, "arc-agi_evaluation2_challenges.json")))
    assert len(keys) == 48 == len(set(keys)) and set(keys) == set(base), "targets != the baseline's 48 keys"
    assert all(k.rsplit("_", 1)[0] in tasks for k in keys)
    for name in OWN:
        assert os.path.exists(os.path.join(HERE, name)), name
        txt = open(os.path.join(HERE, name), encoding="utf-8").read()
        assert chr(0x2014) not in txt and "\r\n" not in txt, (name, "em dash or CRLF")
    with open(os.path.join(HERE, "MANIFEST.sha256"), "w", newline="\n") as f:
        for name in OWN + list(COPY):
            f.write(f"{sha(os.path.join(HERE, name))}  {name}\n")
    print("kit staged:", ", ".join(OWN + list(COPY)), "+ MANIFEST.sha256")


if __name__ == "__main__":
    main()
