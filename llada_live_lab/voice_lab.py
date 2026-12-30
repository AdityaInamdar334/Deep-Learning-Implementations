"""Deterministic event simulator, not an audio or model benchmark."""
from dataclasses import dataclass, asdict
from heapq import heappush, heappop
from itertools import count
from pathlib import Path
import argparse, csv, json, statistics

ACK_DELAY, ACK_LENGTH, RESULT_LENGTH = 150, 450, 500
POLICIES = ("blocking", "duplex_unguarded", "duplex_guarded")

@dataclass(frozen=True)
class Request:
    id: str
    arrival_ms: int
    tool_ms: int

@dataclass
class Speech:
    request: str
    kind: str
    start_ms: int
    end_ms: int

SCENARIOS = {
    "single": [Request("A", 0, 1200)],
    "change_during_ack": [Request("A", 0, 2400), Request("B", 300, 900)],
    "change_while_waiting": [Request("A", 0, 1600), Request("B", 750, 1900)],
    "rapid_changes": [Request("A", 0, 2600), Request("B", 400, 700),
                      Request("C", 850, 1100)],
}

def simulate(requests, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError("Requests need unique IDs")
    if any(r.arrival_ms < 0 or r.tool_ms < 1 for r in requests):
        raise ValueError("Invalid timing")
    requests = sorted(requests, key=lambda r: r.arrival_ms)
    if len({r.arrival_ms for r in requests}) != len(requests):
        raise ValueError("Use distinct arrival timestamps")
    by_id = {r.id:r for r in requests}
    queue, seq, pending, speech, events = [], count(), [], [], []
    active, busy, dropped, cleared = None, False, 0, 0

    def log(t, kind, rid, detail=""):
        events.append(dict(time_ms=t, event=kind, request=rid, detail=detail))

    def enqueue(t, priority, kind, req):
        heappush(queue, (t, priority, next(seq), kind, req))

    def play(t, req, kind, delay, length):
        start = max(t + delay, max((s.end_ms for s in speech
                                    if s.end_ms > s.start_ms), default=t))
        item = Speech(req.id, kind, start, start + length)
        speech.append(item)
        log(t, "schedule_" + kind, req.id, f"{start}-{item.end_ms} ms")
        return item.end_ms

    def accept(t, req):
        nonlocal active, busy
        active = req.id
        busy = True
        log(t, "accept", req.id)
        play(t, req, "ack", ACK_DELAY, ACK_LENGTH)
        enqueue(t + req.tool_ms, 1, "done", req)
        log(t, "tool_start", req.id)

    for req in requests:
        enqueue(req.arrival_ms, 0, "arrival", req)

    while queue:
        t, _, _, kind, req = heappop(queue)
        if kind == "arrival":
            log(t, "arrival", req.id)
            if policy == "blocking" and busy:
                pending.append(req)
                log(t, "buffer_input", req.id)
            else:
                if policy != "blocking":
                    for s in speech:
                        if s.end_ms > t and s.end_ms > s.start_ms:
                            removed = s.end_ms - max(t, s.start_ms)
                            cleared += removed
                            s.end_ms = max(t, s.start_ms)
                            log(t, "clear_audio", s.request, f"{removed} ms")
                accept(t, req)
        elif kind == "done":
            log(t, "tool_done", req.id)
            if policy == "duplex_guarded" and req.id != active:
                dropped += 1
                log(t, "drop_stale_result", req.id)
            else:
                end = play(t, req, "result", 0, RESULT_LENGTH)
                if policy == "blocking":
                    enqueue(end, 2, "release", req)
        else:
            busy = False
            if pending:
                accept(t, pending.pop(0))

    heard = [s for s in speech if s.end_ms > s.start_ms]
    def current_at(t):
        return next((r.id for r in reversed(requests) if r.arrival_ms <= t), None)
    acks = [s.start_ms - by_id[s.request].arrival_ms for s in heard if s.kind == "ack"]
    results = [s for s in heard if s.kind == "result"]
    stale = [s for s in results if current_at(s.start_ms) != s.request]
    outcome = dict(requests=len(requests), heard_acks=len(acks),
                   mean_ack_ms=round(statistics.mean(acks), 2) if acks else None,
                   max_ack_ms=max(acks, default=None), results_heard=len(results),
                   stale_results=len(stale), stale_results_dropped=dropped,
                   audio_cleared_ms=cleared,
                   obsolete_result_audio_ms=sum(s.end_ms-s.start_ms for s in stale))
    for s in heard:
        log(s.start_ms, "heard_" + s.kind, s.request,
            f"{s.end_ms-s.start_ms} ms; latest={current_at(s.start_ms)}")
    events.sort(key=lambda e:e["time_ms"])
    return outcome, events, [asdict(s) for s in speech]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, events, report = [], [], {}
    for name, reqs in SCENARIOS.items():
        report[name] = {}
        for policy in POLICIES:
            summary, trace, speech = simulate(reqs, policy)
            rows.append(dict(scenario=name, policy=policy, **summary))
            events.extend(dict(scenario=name, policy=policy, **e) for e in trace)
            report[name][policy] = dict(summary=summary, speech=speech)
    for filename, data in [("summary.csv", rows), ("events.csv", events)]:
        with (args.out/filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (args.out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    for r in rows:
        print(f"{r['scenario']:23} {r['policy']:18} "
              f"ack={r['mean_ack_ms']:7.2f}ms stale={r['stale_results']} "
              f"dropped={r['stale_results_dropped']} cleared={r['audio_cleared_ms']}ms")

if __name__ == "__main__":
    main()
