"""Сохранить, остановить и восстановить только четыре согласованных процесса синтетики."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil

DRIVER = '/home/st107742/arpt/runtime/nvidia-595.71.05'
SYNTH = Path('/home/st107742/projects/synth_finephrase')
QUEUE = Path('/home/st107742/arpt/data/synth-after-cpt-20261019-gpu467')
GUARD = Path('/home/st107742/arpt/data/synth-resume-gpu4567-20261025')
JOBS = [
    dict(gpu=4, name='wanjuan_math', pid=2851090, script=str(SYNTH/'logs/experiments/rephrasing/arabic/math-/longrun/wanjuan_upper0.01q/supervise.py'), uuid='GPU-127401e9-98bf-02fc-14ef-96d62f147d5c'),
    dict(gpu=5, name='dia2_faq', pid=3875897, script=str(SYNTH/'logs/experiments/rephrasing/arabic/faq-/longrun/dia2_upper0.01q/supervise.py'), uuid='GPU-f8d851ab-3ca7-794e-7ce2-1e9810f0c3fc'),
    dict(gpu=6, name='wanjuan_faq', pid=58342, script=str(QUEUE/'synth_queue.py'), uuid='GPU-41266cfa-afc4-97b9-27d5-ca31cfd6299f'),
    dict(gpu=7, name='wanjuan_lower_faq', pid=3263191, script=str(SYNTH/'logs/experiments/rephrasing/arabic/faq-/longrun/wanjuan_lower0.01q/supervise.py'), uuid='GPU-142e96da-8b94-5c0e-f2c9-9d4a54dca137'),
]


def write(path, obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def identity(p):
    return dict(pid=p.pid,created=p.create_time(),uid=p.uids().real,command=p.cmdline(),cwd=p.cwd())


def alive(row):
    try:
        p=psutil.Process(row['pid'])
        return p.uids().real==row['uid']==1003 and p.create_time()==row['created'] and p.status()!=psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:return False


def gpu_pids():
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    rows={}
    for line in output.splitlines():
        uuid,pid=[x.strip() for x in line.split(',')]
        rows.setdefault(uuid,[]).append(int(pid))
    return rows


def capture(root):
    assert not (root/'synth-before.json').exists()
    gpu=gpu_pids();jobs=[]
    for job in JOBS:
        p=psutil.Process(job['pid']);row=identity(p)
        assert row['uid']==1003 and job['script'] in row['command']
        if job['gpu']==6:assert '--worker' in row['command'] and 'wanjuan' in row['command']
        descendants=[identity(x) for x in p.children(recursive=True)]
        assert all(x['uid']==1003 for x in descendants)
        assert gpu.get(job['uuid']) and set(gpu[job['uuid']]) <= {x['pid'] for x in descendants}
        jobs.append(dict(**job,process=row,descendants=descendants,
                         script_sha256=hashlib.sha256(Path(job['script']).read_bytes()).hexdigest(),
                         state_file=str(QUEUE/'wanjuan-state.json') if job['gpu']==6 else str(Path(job['script']).parent/'state.json')))
    guard=psutil.Process(4116865);guard_row=identity(guard)
    assert guard_row['uid']==1003 and str(GUARD/'disk_guard.py') in guard_row['command']
    write(root/'synth-before.json',dict(time=time.time(),jobs=jobs,disk_guard=guard_row))
    print('SYNTH_CAPTURED',[j['gpu'] for j in jobs],flush=True)


def stop(root):
    saved=json.loads((root/'synth-before.json').read_text())
    if alive(saved['disk_guard']):psutil.Process(saved['disk_guard']['pid']).terminate()
    for job in saved['jobs']:
        row=job['process']
        if alive(row):
            assert psutil.Process(row['pid']).cmdline()==row['command']
            psutil.Process(row['pid']).terminate()
            print('SYNTH_STOP_REQUEST',job['gpu'],row['pid'],flush=True)
    deadline=time.monotonic()+70
    while time.monotonic()<deadline:
        remaining=[row for job in saved['jobs'] for row in [job['process'],*job['descendants']] if alive(row)]
        if not remaining:break
        time.sleep(2)
    for row in remaining:
        if alive(row):
            p=psutil.Process(row['pid']);assert p.cmdline()==row['command'];p.kill()
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        pids=gpu_pids();busy={j['gpu']:pids.get(j['uuid'],[]) for j in saved['jobs'] if pids.get(j['uuid'])}
        if not busy:break
        time.sleep(2)
    assert not busy,busy
    write(root/'synth-stopped.json',dict(time=time.time(),gpu_pids={j['gpu']:[] for j in saved['jobs']}))
    print('SYNTH_STOPPED_GPUS_4_7',flush=True)


def resume(root):
    saved=json.loads((root/'synth-before.json').read_text())
    if (root/'synth-resumed.json').exists():raise FileExistsError('Already resumed')
    pids=gpu_pids()
    assert not any(pids.get(j['uuid']) for j in saved['jobs']),pids
    env=os.environ.copy();env['LD_LIBRARY_PATH']=DRIVER+':'+env.get('LD_LIBRARY_PATH','');env['PYTHONUNBUFFERED']='1'
    launches=[]
    for job in saved['jobs']:
        assert not alive(job['process'])
        assert hashlib.sha256(Path(job['script']).read_bytes()).hexdigest()==job['script_sha256']
        command=list(job['process']['command'])
        attempt=None
        if job['gpu']==6:
            old=json.loads((QUEUE/'wanjuan-launch.json').read_text())
            attempt=max(int(command[command.index('--attempt')+1]),old['attempt'])+1
            command[command.index('--attempt')+1]=str(attempt)
            config=json.loads((QUEUE/'config.json').read_text())
            write(root/'synth-queue-config-before-resume.json',config)
            entry=next(x for x in config['jobs'] if x['name']=='wanjuan')
            entry['max_attempts']=max(entry.get('max_attempts',0),attempt)
            write(QUEUE/'config.json',config)
        log=root/f"synth-resume-gpu{job['gpu']}.log"
        with log.open('x') as stream:
            p=subprocess.Popen(command,cwd=job['process']['cwd'],env=env,stdin=subprocess.DEVNULL,
                               stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        row=identity(psutil.Process(p.pid));assert row['uid']==1003
        entry=dict(gpu=job['gpu'],name=job['name'],process=row,state_file=job['state_file'],log=str(log),time=time.time())
        launches.append(entry);write(root/'synth-resume-progress.json',launches)
        if job['gpu']==6:
            launch=dict(process=row,attempt=attempt,time=time.time())
            write(QUEUE/'wanjuan-launch.json',launch);write(GUARD/'wanjuan-launch.json',launch)
        if job['gpu']==5:write(GUARD/'dia2-launch.json',dict(process=row,time=time.time()))
        print('SYNTH_RESTARTED',job['gpu'],p.pid,flush=True)
    guard=saved['disk_guard']
    if not alive(guard):
        with (root/'synth-disk-guard.log').open('x') as stream:
            p=subprocess.Popen(guard['command'],cwd=guard['cwd'],env=env,stdin=subprocess.DEVNULL,
                               stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        guard=identity(psutil.Process(p.pid))
    write(root/'synth-resumed.json',dict(time=time.time(),jobs=launches,disk_guard=guard))


def status(root):
    path=root/'synth-resumed.json'
    jobs=json.loads(path.read_text())['jobs'] if path.exists() else json.loads((root/'synth-before.json').read_text())['jobs']
    for job in jobs:
        p=Path(job['state_file']);state=json.loads(p.read_text()) if p.exists() else {}
        print(json.dumps(dict(gpu=job['gpu'],alive=alive(job['process']),state=state),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['capture','stop','resume','status'])
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    assert (os.getuid(),os.getgid())==(1003,1004)
    subprocess.run(['id'],check=True)
    os.environ['LD_LIBRARY_PATH']=DRIVER+':'+os.environ.get('LD_LIBRARY_PATH','')
    args.root.mkdir(parents=True,exist_ok=True)
    globals()[args.action](args.root)
