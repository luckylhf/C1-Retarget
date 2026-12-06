"""Time-bounded single-file complete Frax -> independent complete V8 orchestration."""
import argparse
from collections import Counter
import contextlib
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import re
import sys
import time
from .cli import atomic_json, sha
from .contract import DEFAULT_FOOT_CONTACT, DEFAULT_REFINE_FLOW

from .dispatch import STAGES,pipeline_stages,use_unified


def manifest_cases(path, contents=None, *, allow_smplx=False):
    path = Path(path).resolve()
    manifest = json.loads(path.read_bytes() if contents is None else contents)
    cases = manifest.get('cases')
    if not isinstance(cases,list) or not cases:
        raise ValueError('Manifest needs a nonempty cases list')
    sources = ('auto', 'lafan', 'soma', 'mocap', 'smplx') if allow_smplx else ('auto', 'lafan', 'soma', 'mocap')
    seen=set();validated=[]
    for row in cases:
        name=row['id']
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name) or name in seen:
            raise ValueError('Case IDs must be unique safe directory names: '+str(name))
        seen.add(name)
        if row['source'] not in sources:
            raise ValueError('Unknown source for '+name)
        if 'ground_running' in row and not isinstance(row['ground_running'], bool):
            raise ValueError('ground_running must be true or false for '+name)
        source=(path.parent/row['input']).resolve()
        validated.append({**row,'input':str(source)})
    return validated


def verify_manifest_input(row, digest=sha):
    source = Path(row['input'])
    if not source.is_file() or digest(source) != row['input_sha256']:
        raise ValueError('Missing or changed source: '+row['id'])


def load_manifest(path, contents=None, *, allow_smplx=False):
    rows = manifest_cases(path, contents, allow_smplx=allow_smplx)
    for row in rows:
        verify_manifest_input(row)
    return rows


def _worker(connection,initialize=None):
    from .cli import convert
    from .input_errors import MotionInputError
    from .resource_events import set_sink,set_gate,phase
    set_sink(lambda event:connection.send(dict(resource_event=event)))
    def gate(event):
        connection.send(dict(memory_request=event))
        if connection.recv()!=dict(memory_grant=True):
            raise RuntimeError('Invalid stage memory grant')
    while True:
        try:job=connection.recv()
        except EOFError:break
        if job is None:break
        begin=time.perf_counter()
        try:
            set_gate(gate if job.get('stage_memory',False) else None)
            phase('loading',compile_possible=job['arguments'].get('mode','v8')!='v8' and not job['arguments'].get('require_initial_reuse',False) and not job['arguments'].get('initial_from'))
            if initialize is not None:
                initialize();initialize=None
            if sha(job['input'])!=job['input_sha256']:
                raise MotionInputError('Input changed after manifest validation')
            with Path(job['log']).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result=convert(argparse.Namespace(**job['arguments']))
            if result.get('status') == 'initial_ready':
                response=dict(status='initial_ready',result=result,elapsed_s=time.perf_counter()-begin)
            else:
                response=dict(status='complete',quality=result['quality'],flags=result['flags'],
                              result=result,elapsed_s=time.perf_counter()-begin)
        except Exception as error:
            response=dict(status='input_error' if isinstance(error,(MotionInputError,FileNotFoundError)) else 'failed',
                          error=repr(error),error_type=type(error).__name__,elapsed_s=time.perf_counter()-begin)
            # Drop compiled state after a numerical/runtime failure.
            if response['status']=='failed':
                module=sys.modules.get('C1_frax.ik')
                if module is not None:module.clear_runtime_cache()
        from .resources import release_memory
        release_memory()
        phase('idle')
        connection.send(response)
    connection.close()


class Worker:
    """Keep JAX warm between clips, but kill this owned process on timeout."""
    def __init__(self):self.process=None;self.connection=None

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate();self.process.join(2.)
                if self.process.is_alive():self.process.kill();self.process.join(2.)
            else:self.process.join()
            self.connection.close();self.process.close()
        self.process=self.connection=None

    def run(self,job,timeout):
        start=time.monotonic()
        if self.process is None or not self.process.is_alive():
            self.close();ctx=multiprocessing.get_context('spawn')
            self.connection,child=ctx.Pipe()
            self.process=ctx.Process(target=_worker,args=(child,),daemon=True)
            self.process.start();child.close()
        try:
            self.connection.send(job)
            while True:
                if math.isfinite(timeout):
                    remaining=timeout-(time.monotonic()-start)
                    if remaining<=0 or not self.connection.poll(remaining):
                        self.close()
                        return timed_out_worker_result(job, time.monotonic()-start)
                response=self.connection.recv()
                if 'resource_event' not in response:break
            response['worker_wall_s']=time.monotonic()-start
            return response
        except (EOFError,BrokenPipeError,OSError) as error:
            self.close()
            return dict(status='failed',error_type='WorkerExit',error=repr(error),elapsed_s=time.monotonic()-start)


def preview_outcome(record):
    from .acceptance import preview_outcome as choose
    return choose(record)


def accepted_artifact(folder,attempt):
    """Never select a partial or inconsistent training export."""
    from .acceptance import TRAINABLE_STATUSES, training_eligible

    status, flags = attempt.get('quality'), attempt.get('flags')
    if attempt.get('status') != 'complete' or status not in TRAINABLE_STATUSES:
        return None
    result=attempt['result']
    if result.get('acceptance_policy')!='common_pose_geometry_v1' or result.get('training_npz') != 'training.npz':
        raise ValueError('Missing common acceptance policy')
    quality=json.loads((folder/'quality.json').read_text())
    if (not training_eligible(status, flags) or quality['status'] != status or quality['flags'] != flags
            or result.get('quality') != status or result.get('flags') != flags
            or sha(folder/'quality.json') != result['files']['quality.json']):
        raise ValueError('Quality/export mismatch')
    path=folder/'training.npz';digest=sha(path)
    if digest!=result['files']['training.npz']:
        raise ValueError('Training export hash mismatch')
    return dict(training_sha256=digest,fingerprint=result['fingerprint'],pose_notes=sorted(set(flags)))


def timed_out_worker_result(job, elapsed):
    """The worker may have published its result before its reply reached the parent."""
    folder = Path(job['arguments']['output'])
    timeout = dict(status='timeout', elapsed_s=elapsed)
    try:
        result = json.loads((folder/'run.json').read_text())
        if result['status'] != 'complete':
            return timeout
        quality = json.loads((folder/'quality.json').read_text())
        if (quality['input_sha256'] != job['input_sha256']
                or quality['status'] != result['quality'] or quality['flags'] != result['flags']
                or not all(sha(folder/name) == result['files'][name]
                           for name in ('quality.json', 'motion.npz', 'motion.pkl'))):
            return timeout
        attempt = dict(status='complete', quality=result['quality'], flags=result['flags'],
                       result=result, elapsed_s=elapsed)
        if quality['status'] == 'review':
            if result.get('training_npz') is None and not (folder/'training.npz').exists():
                return attempt
        elif accepted_artifact(folder, attempt) is not None:
            return attempt
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return timeout


def record_incomplete_attempt(folder, attempt):
    folder.mkdir(exist_ok=True)
    (folder/'training.npz').unlink(missing_ok=True)
    atomic_json(folder/'run.json', {key: value for key, value in attempt.items() if key != 'result'})


def invocation_timing(args):
    started = getattr(args, 'run_started', None)
    if started is None:
        started = time.monotonic()
    deadline = getattr(args, 'deadline', None)
    if deadline is None:
        budget = getattr(args, 'budget', None)
        deadline = math.inf if budget is None else started + budget
    return started, deadline


def run(args,worker_factory=Worker):
    started, deadline = invocation_timing(args)
    from .acceptance import TRAINABLE_STATUSES

    manifest_bytes=Path(args.manifest).read_bytes()
    manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest()
    cases=load_manifest(args.manifest,manifest_bytes)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'source_manifest.json',dict(cases=cases))
    records=[dict(case=c['id'],status='pending',attempts=[],
        selected_mode=None,selected_output=None,training_npz=None) for c in cases]
    worker=None;state='running';active=None
    stages=pipeline_stages(args)
    timeouts={mode:getattr(args,mode+'_timeout',None) for mode in stages}

    def save():
        accepted=[]
        for source,record in zip(cases,records):
            if record['status'] in TRAINABLE_STATUSES and record['training_npz']:
                accepted.append(dict(case=record['case'],input=source['input'],input_sha256=source['input_sha256'],
                    mode=record['selected_mode'],output=record['selected_output'],training_npz=record['training_npz'],
                    training_sha256=record['training_sha256'],fingerprint=record['fingerprint'],
                    quality_status=record['status'],pose_notes=record['pose_notes']))
        atomic_json(out/'accepted.json',dict(schema=1,path_base='batch output directory',motions=accepted))
        atomic_json(out/'batch.json',dict(schema=1,mode='auto',status=state,stage_order=stages,pipeline=getattr(args,'pipeline','unified'),
            acceptance_policy='common_pose_geometry_v1',manifest_sha256=manifest_sha256,
            budget_s=getattr(args,'budget',None),stage_timeout_s=timeouts,elapsed_s=time.monotonic()-started,
            accepted=len(accepted),counts=dict(Counter(r['status'] for r in records)),records=records))

    save()
    try:
        for mode in stages:
            for source,record in zip(cases,records):
                if record['training_npz'] or record['status']=='input_error':continue
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    state='budget_exhausted';break
                case_dir=out if getattr(args,'single_pipeline',False) else out/source['id'];case_dir.mkdir(exist_ok=True)
                folder=case_dir/mode
                arguments=dict(bvh_units=getattr(args,'bvh_units','cm'),bvh_translations=getattr(args,'bvh_translations','absolute'),foot_contact=getattr(args,'foot_contact',DEFAULT_FOOT_CONTACT),input=source['input'],output=str(folder),source=source['source'],mode=mode,
                    ground_running=source.get('ground_running',False),
                    iterations=args.iterations,initial_iterations=args.initial_iterations,max_frames=getattr(args,'max_frames',None),
                    legacy_frax=False,reuse_initial_from=None,require_initial_reuse=False,
                    refine_flow=getattr(args,'refine_flow',DEFAULT_REFINE_FLOW),
                    pipeline=getattr(args,'pipeline','unified'),unified_repair=use_unified(args),repair_similarity=getattr(args,'repair_similarity','soft'),profile=getattr(args,'profile',None),repair_budget=getattr(args,'repair_budget',None),allow_local_slowdown=getattr(args,'allow_local_slowdown',False),scene=getattr(args,'scene',None),resume_recheck=getattr(args,'resume_recheck',False),continue_from=getattr(args,'continue_from',None))
                job=dict(input=source['input'],input_sha256=source['input_sha256'],log=str(case_dir/(mode+'.log')),arguments=arguments)
                stage_timeout = timeouts[mode]
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    state='budget_exhausted';break
                total_timeout = stage_timeout is None or remaining <= stage_timeout
                timeout = remaining if total_timeout else stage_timeout
                if worker is None:
                    worker=worker_factory()
                active=(record,folder,mode)
                response=worker.run(job,timeout)
                attempt={**response,'mode':mode,'output':str(folder.relative_to(out))}
                try:selection=accepted_artifact(folder,attempt)
                except (OSError,ValueError,KeyError) as error:
                    attempt.update(status='failed',error_type='InvalidExport',error=str(error));selection=None
                # A killed/incomplete attempt cannot leave an adoptable export.
                if attempt['status']!='complete':
                    record_incomplete_attempt(folder, attempt)
                if selection is not None:
                    record.update(status=attempt['quality'],selected_mode=mode,selected_output=str(folder.relative_to(out)),
                                  training_npz=str((folder/'training.npz').relative_to(out)),**selection)
                elif attempt['status']=='input_error':record['status']='input_error'
                else:record['status']='pending'
                # Keep reports compact; full conversion records stay in stage/run.json.
                result=attempt.pop('result',None)
                if result:
                    attempt['conversion_wall_s']=result['total_wall_s']
                    attempt['initial_reuse']=(result.get('frax') or {}).get('initial_reuse')
                    attempt['runtime_cache']=(result.get('frax') or {}).get('runtime_cache')
                record['attempts'].append(attempt)
                active=None
                atomic_json(case_dir/'selection.json',record);save()
                print(source['id'],mode,attempt['status'],attempt.get('quality'),flush=True)
                if attempt['status']=='timeout' and total_timeout:
                    state='budget_exhausted';break
            if state=='budget_exhausted':break
        for record in records:
            if record['status']=='pending':
                record['status']='budget_exhausted' if state=='budget_exhausted' else (
                    preview_outcome(record))
        if state=='running':state='complete'
    except BaseException:
        state='interrupted'
        for record in records:
            if record['status']=='pending':record['status']='interrupted'
        raise
    finally:
        if worker is not None:
            worker.close()
        if active is not None:
            current,folder,mode=active
            interrupted=dict(status='interrupted',mode=mode,output=str(folder.relative_to(out)))
            current['attempts'].append(interrupted)
            record_incomplete_attempt(folder, interrupted)
        for record in records:
            case_dir=out if getattr(args,'single_pipeline',False) else out/record['case'];case_dir.mkdir(exist_ok=True)
            atomic_json(case_dir/'selection.json',record)
        save()
    return records
