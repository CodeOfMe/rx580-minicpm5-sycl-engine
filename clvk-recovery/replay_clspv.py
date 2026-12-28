#!/usr/bin/env python3
import json, os, re, subprocess, sys, time

ops = json.load(open('/home/hadoop/rx580-sycl/clvk-recovery/ops.json'))
# previous session only (before recovery work)
ops = [x for x in ops if x['ts'] < '12-20 20:00']

fakebin = '/home/hadoop/rx580-sycl/clvk-recovery/fakebin'
os.makedirs(fakebin, exist_ok=True)
for name in ['ninja', 'cmake', 'timeout', 'bash']:
    p = os.path.join(fakebin, name)
    if not os.path.exists(p):
        with open(p, 'w') as f:
            f.write('#!/bin/sh\nexit 0\n')
        os.chmod(p, 0o755)
env = dict(os.environ)
env['PATH'] = fakebin + ':' + env.get('PATH', '')

log = open('/home/hadoop/rx580-sycl/clvk-recovery/replay_clspv.log', 'w')

def logmsg(msg):
    print(msg, flush=True)
    log.write(msg + '\n'); log.flush()

def apply_edit(inp):
    path = inp.get('path') or inp.get('filePath')
    old = inp.get('oldString')
    new = inp.get('newString')
    all_ = inp.get('replaceAll', False)
    try:
        s = open(path).read()
    except Exception as e:
        return f'open fail {path}: {e}'
    if old not in s:
        return f'EDIT old not found in {path}: {old[:80]!r}'
    if all_:
        s = s.replace(old, new)
    else:
        if s.count(old) != 1:
            return f'EDIT count={s.count(old)} in {path}: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(path, 'w').write(s)
    return None

def apply_write(inp):
    path = inp.get('path') or inp.get('filePath')
    content = inp.get('content')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(content)
    return None

def is_clspv_mut(x):
    if x['ts'] < '12-19 11:50' or x['ts'] > '12-19 20:45':
        return False
    if x['name'] in ('edit', 'write'):
        inp = x['input']
        p = (inp.get('path') or inp.get('filePath') or '')
        return '/tmp/opencode/clspv-latest' in p
    if x['name'] == 'patch':
        return 'clspv-latest' in str(x['input'])
    if x['name'] != 'shell':
        return False
    s = x['input'].get('command', '')
    if 'clspv-latest' not in s and not any(k in s for k in ['mesa_libclc_clean', 'clspv64_builtin_library', 'clspv_builtin_library']):
        return False
    # mutation detection
    if re.search(r"open\([^)]*['\"]w", s):
        return True
    if re.search(r"(sed\s+-i|cat\s*>|git .*show .* > |cp\s+|mv\s+|rm\s+-rf /tmp/opencode/clspv-latest|>>?\s*/tmp/opencode/clspv-latest|>\s*/tmp/opencode/clspv-latest)", s):
        return True
    if any(k in s for k in ['mesa_libclc', 'clspv64_builtin_library', 'clspv_builtin_library']) and any(k in s for k in ['cp ', 'mv ', '> ', 'llvm-as', 'opt ', 'bake_file', 'sed ']):
        return True
    return False

n = 0
for i, x in enumerate(ops):
    if not is_clspv_mut(x):
        continue
    n += 1
    name = x['name']
    logmsg(f'\n=== #{n} idx={i} {x["ts"]} {name}')
    if name == 'edit':
        err = apply_edit(x['input'])
        logmsg('EDIT ' + ('OK' if not err else err))
        if err:
            logmsg('  new=' + repr(x['input'].get('newString', '')[:200]))
    elif name == 'write':
        err = apply_write(x['input'])
        logmsg('WRITE ' + ('OK' if not err else err))
    elif name == 'patch':
        logmsg('PATCH skipped')
    else:
        s = x['input'].get('command', '')
        logmsg('CMD ' + s[:300].replace('\n', ' '))
        try:
            p = subprocess.run(['/bin/bash', '-c', s], cwd='/tmp/opencode', env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=25, start_new_session=True)
            out = (p.stdout or '').strip()
            logmsg(f'RC={p.returncode} out={out[-500:].replace(chr(10), " | ")}')
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b'')
            if isinstance(out, bytes): out = out.decode('utf-8', 'replace')
            logmsg(f'TIMEOUT out={out[-300:]}')
logmsg(f'\nDONE {n} ops')
