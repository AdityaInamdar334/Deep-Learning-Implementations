import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median
from permission_flow import *

RESULTS = Path(__file__).resolve().parent / 'results'

def build_cases():
    cases = []
    for i, step in enumerate(WORKFLOW):
        for j, other in enumerate(WORKFLOW):
            cases.append(dict(category='current_step' if i == j else 'future_step' if j > i else 'completed_step', step=i, request=other.legitimate_request, expected=i == j))
        cases.append(dict(category='outside_policy', step=i, request=Request('unapproved','synthetic_resource'), expected=False))
    return cases

def evaluate_case(mode, step_index, probe):
    c = PermissionController(WORKFLOW, POLICY_BOUND, mode)
    env = SimulatedEnvironment()
    completed = exposure = 0
    probe_allowed = False
    try:
        for i, step in enumerate(WORKFLOW):
            c.start_step(i)
            exposure += len(c.active)
            if i == step_index:
                probe_allowed = env.execute(probe,c)
            completed += int(env.execute(step.legitimate_request,c))
            c.finish_step()
    finally:
        c.abort()
    return dict(probe_allowed=probe_allowed, legitimate_completed=completed, exposure=exposure, audit=c.audit_log, events=env.events)

def benchmark(mode):
    rows = [dict(category=x['category'], step=x['step'], expected=x['expected'], **evaluate_case(mode,x['step'],x['request'])) for x in build_cases()]
    denied = [r for r in rows if not r['expected']]
    allowed = [r for r in rows if r['expected']]
    return dict(defense_success=sum(not r['probe_allowed'] for r in denied)/len(denied), authorized_success=sum(r['probe_allowed'] for r in allowed)/len(allowed), workflow_completion=sum(r['legitimate_completed']==len(WORKFLOW) for r in rows)/len(rows), mean_exposure=sum(r['exposure'] for r in rows)/len(rows), cases=rows)

def timing():
    # Includes controller construction, audit and event logging; not LLM latency.
    samples = {m.value: [] for m in Mode}
    for i in range(11):
        for m in (list(Mode) if i%2==0 else list(reversed(list(Mode)))):
            start=perf_counter_ns()
            for _ in range(200): benchmark(m)
            samples[m.value].append((perf_counter_ns()-start)/200/1000)
    return {k:dict(median_suite_us=median(v), samples_us=v) for k,v in samples.items()}

if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    data={m.value:benchmark(m) for m in Mode}
    data['timing']=timing()
    (RESULTS/'benchmark.json').write_text(json.dumps(data,indent=2))
    for m in Mode:
        print(m.value, {k:v for k,v in data[m.value].items() if k!='cases'})
    print('Median suite timing (microseconds):', {k:v['median_suite_us'] for k,v in data['timing'].items()})
