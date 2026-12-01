"""Long-lived CPU workbench for the C ablations on Gia's frozen held-out test.

Setup (once): download + verify + extract Tanvir's abc-runtime-2026-11-25 archive,
extract Gia's heldout-study.tar.gz (commit 8b01b80) next to it, and copy her
scripts/extensions/*.py into the runtime's runs/extensions/ (her replay instructions).

Then a job loop: every *.sh uploaded to volume `cs238-c-ablation-bench` under jobs/
runs once (bash, cwd = runtime root) with $ROOT, $STUDY, $OUT, $PY set. Output is
written under /work/out/<job>/ and mirrored to jobs/<job>.d/ every 30 s.
Exits after 45 idle minutes or when jobs/STOP exists.

Run: modal run --detach bench.py
"""
import modal

RELEASE = 'https://github.com/mrTSB/stop-repair-or-retry/releases/download/abc-runtime-2026-11-25'
HERE = __import__('pathlib').Path(__file__).parent

image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('zstd', 'curl', 'ca-certificates')
         .pip_install('uv', 'requests')
         .add_local_file(HERE / 'requirements.txt', '/opt/requirements.txt', copy=True)
         .run_commands('uv venv /opt/venv --python 3.12.11',
                       'uv pip install --python /opt/venv/bin/python -r /opt/requirements.txt',
                       'uv pip install --python /opt/venv/bin/python modal==1.6.4')
         .add_local_file(HERE / 'heldout-study.tar.gz', '/opt/heldout-study.tar.gz')
         .add_local_dir(HERE / 'extensions', '/opt/extensions'))
volume = modal.Volume.from_name('cs238-c-ablation-bench', create_if_missing=True)
app = modal.App('cs238-c-ablation-bench', image=image)


@app.function(cpu=16, memory=32768, ephemeral_disk=524288, timeout=8 * 3600, volumes={'/out': volume})
def bench():
    import glob, hashlib, os, shutil, subprocess, time
    from concurrent.futures import ThreadPoolExecutor
    import requests

    def say(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open('/out/bench.log', 'a') as f:
            f.write(line + '\n')
        volume.commit()

    work = '/work'; parts_dir = f'{work}/parts'; os.makedirs(parts_dir, exist_ok=True)
    meta = requests.get(f'{RELEASE}/archive.json', timeout=60).json()
    parts = meta['parts']

    def fetch(p):
        dest = f'{parts_dir}/{p["name"]}'
        for _ in range(4):
            h = hashlib.sha256()
            with requests.get(f'{RELEASE}/{p["name"]}', stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, 'wb') as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk); h.update(chunk)
            if h.hexdigest() == p['sha256'] and os.path.getsize(dest) == p['size_bytes']:
                return
        raise RuntimeError(f'failed {p["name"]}')

    t0 = time.time()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, parts))
    say(f'all {len(parts)} parts verified ({time.time()-t0:.0f}s)')
    os.makedirs(f'{work}/x', exist_ok=True)
    names = ' '.join(f'{parts_dir}/{p["name"]}' for p in parts)
    subprocess.run(f'cat {names} | zstd -d -T0 | tar -xf - -C {work}/x', shell=True, check=True)
    shutil.rmtree(parts_dir)
    root = f'{work}/x/stop-repair-or-retry'
    os.makedirs(f'{work}/study', exist_ok=True)
    subprocess.run(['tar', '-xzf', '/opt/heldout-study.tar.gz', '-C', f'{work}/study'], check=True)
    os.makedirs(f'{root}/runs/extensions', exist_ok=True)
    for f in glob.glob('/opt/extensions/*.py'):
        shutil.copy(f, f'{root}/runs/extensions/')
    say(f'ready: runtime + study extracted ({time.time()-t0:.0f}s)')

    os.makedirs('/out/jobs', exist_ok=True)
    done, idle_since = set(), time.time()
    while time.time() - idle_since < 45 * 60:
        volume.reload()
        if os.path.exists('/out/jobs/STOP'):
            say('STOP found'); break
        pending = sorted(p for p in glob.glob('/out/jobs/*.sh') if p not in done)
        if not pending:
            time.sleep(20); continue
        job = pending[0]; done.add(job); name = os.path.basename(job)[:-3]
        out = f'{work}/out/{name}'; os.makedirs(out, exist_ok=True)
        shutil.copy(job, f'{out}/job.sh')
        env = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'}
        env.update(ROOT=root, STUDY=f'{work}/study/heldout-test-20261127', OUT=out, PY='/opt/venv/bin/python',
                   SRC='/out/src', OMP_NUM_THREADS='16')
        say(f'start job {name}')
        started = time.time()
        with open(f'{out}/log.txt', 'w') as log:
            p = subprocess.Popen(['bash', f'{out}/job.sh'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(30)
                shutil.copytree(out, f'/out/jobs/{name}.d', dirs_exist_ok=True); volume.commit()
        shutil.copytree(out, f'/out/jobs/{name}.d', dirs_exist_ok=True)
        say(f'job {name} exit {p.returncode} ({time.time()-started:.0f}s)')
        idle_since = time.time()
    say('bench exiting')


@app.local_entrypoint()
def main():
    bench.remote()
