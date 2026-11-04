# Read-only: list all public datasets + models for given Kaggle owners (json), with retry.
import subprocess, sys, time, os, json
out = sys.argv[1]; owners = sys.argv[2:]
os.makedirs(out, exist_ok=True)
def run(cmd):
    for a in range(5):
        time.sleep(3)
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        o = p.stdout
        if '[' in o or 'No datasets found' in o or 'No models found' in o:
            return o
        sys.stderr.write('retry %s %s\n' % (cmd[1:5], p.stderr.strip()[-150:]))
    return o
for u in owners:
    open(os.path.join(out, 'ds_%s.json' % u), 'w', encoding='utf-8').write(run(['kaggle', 'datasets', 'list', '--user', u, '--sort-by', 'updated', '--page-size', '200', '--format', 'json']))
    open(os.path.join(out, 'md_%s.json' % u), 'w', encoding='utf-8').write(run(['kaggle', 'models', 'list', '--owner', u, '--sort-by', 'createTime', '--page-size', '200', '--format', 'json']))
    print('ok', u, flush=True)
