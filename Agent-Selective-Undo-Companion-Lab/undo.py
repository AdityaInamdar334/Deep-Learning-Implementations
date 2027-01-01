"""A small deterministic selective-undo simulator. None is failed execution."""
from dataclasses import dataclass
from collections import Counter
from typing import Optional

State = tuple[tuple[str, int], ...]
Outcome = Optional[State]

def state(**values: int) -> State:
    return tuple(sorted(values.items()))

@dataclass(frozen=True)
class Op:
    kind: str
    cell: str = ""
    value: int | str = 0

    def apply(self, s: Outcome) -> Outcome:
        if s is None:
            return None
        d = dict(s)
        if self.kind == "identity":
            return s
        if self.kind == "set":
            d[self.cell] = int(self.value)
        elif self.kind == "copy":
            if self.value not in d:
                return None
            d[self.cell] = d[str(self.value)]
        elif self.kind in ("add", "cap", "floor"):
            if self.cell not in d:
                return None
            v = int(self.value)
            old = d[self.cell]
            d[self.cell] = {"add": old + v, "cap": min(old, v),
                            "floor": max(old, v)}[self.kind]
        else:
            raise ValueError(self.kind)
        return state(**d)

@dataclass(frozen=True)
class Edit:
    candidates: tuple[Op, ...]
    allowed: tuple[Op, ...]  # ground truth used only by evaluator and simulated user

def replay(initial: Outcome, menus: list[tuple[Op, ...]],
           limit: int = 2048, require_step_agreement: bool = False):
    """Reachable states; outer None signals empty menus or budget/conflict."""
    frontier = {initial}
    for menu in menus:
        if not menu:
            return None
        following = set()
        for s in frontier:
            for op in menu:
                following.add(op.apply(s))
                if len(following) > limit:
                    return None
        if require_step_agreement and (len(following) != 1 or None in following):
            return None
        frontier = following
    return frontier

def unique(result: set[Outcome] | None) -> Outcome:
    if result is not None and len(result) == 1 and None not in result:
        return next(iter(result))
    return None

def consistent(menu, before, after):
    return tuple(op for op in menu if op.apply(before) == after)

def probes(before):
    d = dict(before)
    for cell in sorted(d):
        for delta in (-7, -1, 1, 7):
            yield state(**(d | {cell: d[cell] + delta}))

def best_probe(menu, before):
    best, best_score = None, 0
    for z in probes(before):
        counts = Counter(op.apply(z) for op in menu)
        score = len(menu)**2 - sum(n*n for n in counts.values())
        if score > best_score:
            best, best_score = z, score
    return best

def record(edits, initial, clarify=True, omit=()):
    """Candidates filtered by confirmed writes and at most one worked example/edit."""
    s = initial
    observations, menus, questions = [s], [], 0
    evidence = []
    for edit in edits:
        after = edit.allowed[0].apply(s)
        assert after is not None
        assert all(op.apply(s) == after for op in edit.allowed)
        candidates = consistent(tuple(op for op in edit.candidates if op.kind not in omit), s, after)
        z = best_probe(candidates, s) if clarify else None
        if z is not None:
            questions += 1
            replies = {op.apply(z) for op in edit.allowed}
            if len(replies) == 1:
                reply = next(iter(replies))
                candidates = consistent(candidates, z, reply)
                evidence.append((z, reply))
            else:
                evidence.append((z, "unspecified"))
        else:
            evidence.append(None)
        menus.append(candidates)
        s = after
        observations.append(s)
    return observations, menus, questions, evidence

def literal_replay(states, undo_index):
    d = dict(states[undo_index])
    for before, after in zip(states[undo_index+1:], states[undo_index+2:]):
        b, a = dict(before), dict(after)
        for k in b.keys() - a.keys():
            d.pop(k, None)
        for k, value in a.items():
            if k not in b or b[k] != value:
                d[k] = value
    return state(**d)

def decide(states, menus, undo_index, policy):
    rest = menus[undo_index+1:]
    start = states[undo_index]
    if policy == "literal":
        return literal_replay(states, undo_index)
    if policy == "first":
        rest = [m[:1] for m in rest]
    if policy == "unique_operation" and any(len(m)!=1 for m in rest):
        return None
    return unique(replay(start, rest, require_step_agreement=policy=="each_step"))

def target(states, edits, undo_index):
    return unique(replay(states[undo_index],
                         [e.allowed for e in edits[undo_index+1:]]))
