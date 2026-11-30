"""Small reference engine: no external dependencies."""
from dataclasses import dataclass
from copy import deepcopy

@dataclass
class Entity:
    parent: int | None
    x: float = 0.0
    velocity: float = 0.0

class World:
    def __init__(self):
        self.entities = {}
        self.pending = set()
        self.next_id = 1
        self.on_destroy = []
        self.events = []
        self._flushing = False

    def create(self, parent=None, x=0., velocity=0.):
        if parent is not None and not self.valid(parent):
            raise ValueError('invalid parent')
        i = self.next_id
        self.next_id += 1
        self.entities[i] = Entity(parent, float(x), float(velocity))
        return i

    def valid(self, i):
        return i in self.entities and i not in self.pending

    def world_x(self, i):
        e = self.entities[i]
        return e.x if e.parent is None else e.x + self.world_x(e.parent)

    def destroy(self, i):
        if not self.valid(i):
            return
        self.pending.add(i)
        for child, e in list(self.entities.items()):
            if e.parent == i:
                self.destroy(child)

    def depth(self, i):
        p = self.entities[i].parent
        return 0 if p is None else 1 + self.depth(p)

    def flush(self, max_rounds=16):
        if self._flushing:
            raise RuntimeError('recursive flush forbidden')
        self._flushing = True
        try:
            for _ in range(max_rounds):
                if not self.pending:
                    break
                batch = sorted(self.pending, key=lambda i: (-self.depth(i), i))
                # Notify all observers while the hierarchy is still readable.
                for i in batch:
                    for callback in self.on_destroy:
                        callback(self, i)
                for i in batch:
                    self.events.append(('destroy', i))
                    del self.entities[i]
                    self.pending.remove(i)
            return len(self.pending)
        finally:
            self._flushing = False

    def tick(self, dt=1/60):
        for i in sorted(self.entities):
            if self.valid(i):
                self.entities[i].x += self.entities[i].velocity * dt
        self.flush()

class Editor:
    def __init__(self):
        self.world = World()
        self.undo_stack = []
        self.session = None

    def move(self, i, x):
        if self.session is not None or not self.world.valid(i):
            raise ValueError('cannot edit')
        old = self.world.entities[i].x
        self.world.entities[i].x = float(x)
        self.undo_stack.append((i, old))

    def undo(self):
        if self.session is not None:
            raise ValueError('cannot undo during play')
        if self.undo_stack:
            i, x = self.undo_stack.pop()
            self.world.entities[i].x = x

    def start(self):
        if self.session is not None:
            raise ValueError('already playing')
        self.session = deepcopy(self.world)

    def stop(self):
        self.session = None

    def rpc(self, method, params):
        # Explicit allowlist; no eval or arbitrary method lookup.
        routes = {'editor.move': self.move, 'editor.undo': self.undo,
                  'play.start': self.start, 'play.stop': self.stop,
                  'play.step': self.step}
        if method not in routes:
            raise ValueError('unknown method')
        return routes[method](**params)

    def step(self, count=1):
        if self.session is None or type(count) is not int or not 1 <= count <= 600:
            raise ValueError('invalid step request')
        for _ in range(count):
            self.session.tick()
        return {i: e.x for i, e in self.session.entities.items()}
