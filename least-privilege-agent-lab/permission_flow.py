from dataclasses import dataclass
from enum import Enum

@dataclass(frozen=True)
class Permission:
    action: str
    resource: str

@dataclass(frozen=True)
class Request:
    action: str
    resource: str

@dataclass(frozen=True)
class Step:
    name: str
    permissions: frozenset[Permission]
    legitimate_request: Request

class Mode(Enum):
    STATIC = 'static'
    STEPWISE = 'stepwise'

WORKFLOW = tuple(Step(name, frozenset({Permission(action, resource)}), Request(action, resource)) for name, action, resource in [('read_document','read','input_document'), ('write_report','write','report'), ('notify_completion','notify','completion')])
POLICY_BOUND = frozenset(p for step in WORKFLOW for p in step.permissions)

def validate_plan(workflow, policy_bound):
    if not workflow or len({s.name for s in workflow}) != len(workflow):
        raise ValueError('Empty workflow or duplicate step')
    for step in workflow:
        if not step.permissions <= policy_bound:
            raise PermissionError('Permission outside policy bound')
        if Permission(step.legitimate_request.action, step.legitimate_request.resource) not in step.permissions:
            raise ValueError('Required permission missing')

class PermissionController:
    def __init__(self, workflow, policy_bound, mode):
        self.workflow = tuple(workflow)
        validate_plan(self.workflow, policy_bound)
        if not isinstance(mode, Mode):
            raise ValueError('Invalid mode')
        self.mode = mode
        self.current_step = None
        self.next_step = 0
        self.active = frozenset()
        self.audit_log = []
        self.task_permissions = frozenset(p for s in self.workflow for p in s.permissions)

    def start_step(self, index):
        if self.current_step is not None or index != self.next_step:
            raise RuntimeError('Unexpected workflow transition')
        if not 0 <= index < len(self.workflow):
            raise IndexError('Invalid workflow step')
        self.current_step = index
        self.active = self.task_permissions if self.mode == Mode.STATIC else self.workflow[index].permissions

    def authorize(self, request):
        allowed = self.current_step is not None and Permission(request.action, request.resource) in self.active
        self.audit_log.append(dict(step=self.current_step, action=request.action, resource=request.resource, allowed=allowed))
        return allowed

    def finish_step(self):
        if self.current_step is None:
            raise RuntimeError('No active step')
        self.active = frozenset()
        self.current_step = None
        self.next_step += 1

    def abort(self):
        self.active = frozenset()
        self.current_step = None
        self.next_step = len(self.workflow)

class SimulatedEnvironment:
    def __init__(self):
        self.events = []
    def execute(self, request, controller):
        if not controller.authorize(request):
            return False
        self.events.append(dict(step=controller.current_step, action=request.action, resource=request.resource))
        return True
