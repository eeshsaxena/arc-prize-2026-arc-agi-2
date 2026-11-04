import json, glob, os, sys, re
sys.stdout.reconfigure(encoding='utf-8')
d = sys.argv[1]
for f in sorted(glob.glob(os.path.join(d, 'getmodel_*.json'))):
    g = json.load(open(f, encoding='utf-8'))
    ref = '%s/%s' % (g['owner']['slug'], g['slug'])
    print('### %s  public=%s created=%s updated=%s votes=%s' % (ref, not g.get('isPrivate'), g.get('createTime', '')[:16], g.get('updateTime', '')[:16], g.get('voteCount')))
    if g.get('subtitle'): print('   subtitle:', g['subtitle'][:200])
    if g.get('description'): print('   desc:', g['description'][:400].replace('\n', ' '))
    for i in g.get('instances', []):
        fw = i.get('framework', '').replace('MODEL_FRAMEWORK_', '').lower()
        tag = '%s__%s__%s' % (ref.replace('/', '__'), fw.replace('_', ''), i['slug'])
        ff = glob.glob(os.path.join(d, 'mdfiles_%s*.txt' % tag.replace('pytorch', '*')))
        nfiles, tot = 0, 0
        for x in ff:
            for line in open(x, encoding='utf-8'):
                m = re.match(r'^(\S.*?)\s+(\d+)\s+\d{4}-\d\d-\d\d', line)
                if m: nfiles += 1; tot += int(m.group(2))
        print('   - %s/%s v%s  bytes=%s files=%s(sum %s)  lic=%s  canUse=%s  status=%s  created=%s  dl=%s' % (
            fw, i['slug'], i.get('versionNumber'), i.get('totalUncompressedBytes'), nfiles, tot, i.get('license', {}).get('name'),
            i.get('canUse'), i.get('status'), (i.get('creationStatus') or {}).get('creationLastUpdate', '')[:16],
            (i.get('downloadSummary') or {}).get('totalDownloads')))
        ov = (i.get('overview') or '').replace('\n', ' ')
        if ov: print('     overview:', ov[:700])
