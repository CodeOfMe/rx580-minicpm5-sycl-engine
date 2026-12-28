#!/usr/bin/env python3
import json, os, re, subprocess, sys

ops = json.load(open('/home/hadoop/rx580-sycl/clvk-recovery/ops.json'))
ops = [x for x in ops if x['ts'] < '12-20 20:00']

fakebin = '/home/hadoop/rx580-sycl/clvk-recovery/fakebin'
env = dict(os.environ)
env['PATH'] = fakebin + ':' + env.get('PATH', '')
log = open('/home/hadoop/rx580-sycl/clvk-recovery/replay_clvk.log', 'w')

def lm(m):
    print(m, flush=True); log.write(m + '\n'); log.flush()

def apply_edit(inp):
    path = inp.get('path') or inp.get('filePath')
    if not ('/tmp/opencode/clvk-src/' in path):
        return 'SKIP non-clvk'
    old = inp.get('oldString'); new = inp.get('newString'); all_ = inp.get('replaceAll', False)
    try: s = open(path).read()
    except Exception as e: return f'open fail {path}: {e}'
    if old not in s: return f'EDIT old not found in {path}: {old[:100]!r}'
    if all_: s = s.replace(old, new)
    else:
        if s.count(old) != 1: return f'EDIT count={s.count(old)} in {path}: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(path, 'w').write(s)
    return None

def apply_write(inp):
    path = inp.get('path') or inp.get('filePath')
    if not ('/tmp/opencode/clvk-src/' in path): return 'SKIP non-clvk'
    open(path, 'w').write(inp.get('content'))
    return None

def is_mut(x):
    if x['ts'] < '12-19 11:50' or x['ts'] > '12-20 14:00': return False
    if x['name'] in ('edit', 'write'):
        p = x['input'].get('path') or x['input'].get('filePath') or ''
        return '/tmp/opencode/clvk-src/' in p and not p.endswith('external/clspv/lib/SimplifyPointerBitcastPass.cpp')
    if x['name'] == 'patch': return 'clvk-src' in json.dumps(x['input'])
    if x['name'] != 'shell': return False
    s = x['input'].get('command', '')
    if 'clvk-src' not in s: return False
    # python script assigning p to clvk-src or opening relative clvk source files for write
    if re.search(r"p\s*=\s*['\"]?(?:/tmp/opencode/)?clvk-src/", s): return True
    if re.search(r"p\s*=\s*['\"]shim\.cpp['\"]", s) and 'clvk-src' in s: return True
    if 'cd /tmp/opencode/clvk-src/src' in s and 'python3' in s and re.search(r"open\([^)]*['\"]w", s): return True
    if re.search(r"cd /tmp/opencode/clvk-src\s*&&[^\n]*(?:git apply|git checkout|git restore)", s): return True
    if re.search(r"\bgit\s+apply[^\n]*queue_async_wip\.patch", s): return True
    if re.search(r"cd /tmp/opencode/clvk-src\s*&&[^\n]*\bcp\s+src/", s): return True
    if re.search(r"(?:cp|mv)\s+[^\n]*clvk-src/src/[^\n]*\.(?:cpp|hpp)", s) and not re.search(r"-\>|/tmp/opencode/queue_|/tmp/opencode/clvk_worktree", s):
        return True
    return False

n = 0
for i, x in enumerate(ops):
    if not is_mut(x): continue
    n += 1
    name = x['name']
    lm(f'\n=== #{n} idx={i} {x["ts"]} {name}')
    if name == 'edit':
        err = apply_edit(x['input']); lm('EDIT ' + ('OK' if not err else err))
        if err: lm('  old=' + repr(x['input'].get('oldString','')[:200]) + ' new=' + repr(x['input'].get('newString','')[:120]))
    elif name == 'write':
        err = apply_write(x['input']); lm('WRITE ' + ('OK' if not err else err))
    elif name == 'patch':
        lm('PATCH skipped')
    else:
        s = x['input'].get('command', '')
        lm('CMD ' + s[:300].replace('\n', ' '))
        try:
            p = subprocess.run(['/bin/bash', '-c', s], cwd='/tmp/opencode', env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=25, start_new_session=True)
            out = (p.stdout or '').strip()
            lm(f'RC={p.returncode} out={out[-500:].replace(chr(10), " | ")}')
        except subprocess.TimeoutExpired as e:
            out = e.stdout or b''
            if isinstance(out, bytes): out = out.decode('utf-8', 'replace')
            lm(f'TIMEOUT out={out[-300:]}')
lm(f'\nDONE {n} ops')
