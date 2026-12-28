#!/usr/bin/env python3
import json, os, re, subprocess, sqlite3

ops = json.load(open('/home/hadoop/rx580-sycl/clvk-recovery/ops_all.json'))
fakebin = '/home/hadoop/rx580-sycl/clvk-recovery/fakebin'
env = dict(os.environ); env['PATH'] = fakebin + ':' + env.get('PATH', '')
log = open('/home/hadoop/rx580-sycl/clvk-recovery/replay_clvk2.log', 'w')
def lm(m):
    print(m, flush=True); log.write(m + '\n'); log.flush()

con = sqlite3.connect('/home/hadoop/.local/share/opencode/opencode.db'); cur = con.cursor()
def orig_state(x):
    cur.execute("select data from session_part where message_id=? and ordinal=?", (x['mid'], x['ord']))
    r = cur.fetchone()
    if not r: return None, ''
    try: j = json.loads(r[0])
    except: return None, ''
    st = j.get('state', {})
    c = st.get('content'); out = ''
    if isinstance(c, list): out = ' '.join(p.get('text','') for p in c if isinstance(p, dict))
    return st.get('status'), out

def apply_edit(inp):
    path = inp.get('path') or inp.get('filePath')
    old = inp.get('oldString'); new = inp.get('newString'); all_ = inp.get('replaceAll', False)
    try: s = open(path).read()
    except Exception as e: return f'open fail {path}: {e}'
    if old not in s: return f'EDIT old not found in {path}: {old[:100]!r}'
    if all_: s = s.replace(old, new)
    else:
        if s.count(old) != 1: return f'EDIT count={s.count(old)} in {path}: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(path, 'w').write(s)
    return None

def apply_write(inp):
    path = inp.get('path') or inp.get('filePath')
    open(path, 'w').write(inp.get('content'))
    return None

def is_mut(x):
    if x['ts'] < '12-19 11:50:00' or x['ts'] > '12-20 14:00:00': return False
    if x['name'] in ('edit', 'write'):
        p = x['input'].get('path') or x['input'].get('filePath') or ''
        return '/tmp/opencode/clvk-src/' in p and 'external/clspv' not in p
    if x['name'] == 'patch':
        return 'clvk-src' in json.dumps(x['input'])
    s = x['input'].get('command', '')
    if not s: return False
    if 'clvk-src' not in s and 'queue_async_wip.patch' not in s: return False
    if re.search(r"p\s*=\s*['\"]?(?:/tmp/opencode/)?clvk-src/", s): return True
    if re.search(r"p\s*=\s*['\"]shim\.cpp['\"]", s) and 'clvk-src' in s: return True
    if 'cd /tmp/opencode/clvk-src/src' in s and 'python3' in s and re.search(r"open\([^)]*['\"]w", s): return True
    if re.search(r"patch\s+-p\S*[^\n]*queue_async_wip\.patch", s): return True
    if re.search(r"cd /tmp/opencode/clvk-src\s*&&[^\n]*git\s+(apply|checkout|restore)", s): return True
    if re.search(r"\bcp\s+src/\S+\s+src/", s): return True
    if re.search(r"\bcp\s+\S+\s+(?:/tmp/opencode/)?clvk-src/", s): return True
    return False

n = 0
for x in ops:
    if not is_mut(x): continue
    n += 1
    name = x['name']; ost, oout = orig_state(x)
    lm(f'\n=== #{n} {x["ts"]} seq={x["seq"]} {name} orig={ost}')
    if name == 'edit':
        err = apply_edit(x['input']); lm('EDIT ' + ('OK' if not err else err))
        if err: lm('  path=' + str(x['input'].get('path')) + ' old=' + repr(x['input'].get('oldString','')[:160]))
    elif name == 'write':
        err = apply_write(x['input']); lm('WRITE ' + ('OK' if not err else err))
    elif name == 'patch':
        lm('PATCH skipped'); continue
    else:
        s = x['input'].get('command', '')
        lm('CMD ' + s[:200].replace('\n', ' '))
        try:
            p = subprocess.run(['/bin/bash', '-c', s], cwd='/tmp/opencode', env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=25, start_new_session=True)
            out = (p.stdout or '').strip()
            lm(f'RC={p.returncode} out={out[-400:].replace(chr(10), " | ")}')
        except subprocess.TimeoutExpired as e:
            out = e.stdout or b''
            if isinstance(out, bytes): out = out.decode('utf-8', 'replace')
            lm(f'TIMEOUT out={out[-300:]}')
lm(f'\nDONE {n} ops')
