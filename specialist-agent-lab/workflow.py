"""Bounded offline workflow; narrow tools, validated receipts, no arbitrary code."""
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

CORPUS={'alpha':{'units':120,'unit_price':'2.50'},'beta':{'units':80,'unit_price':'3.25'}}
@dataclass(frozen=True)
class Evidence:
    source: str
    units: int
    unit_price: str
@dataclass(frozen=True)
class Analysis:
    evidence: Evidence
    total: str

def research(key):
    item=CORPUS[key]
    return Evidence(key,item['units'],item['unit_price'])

def validate(e):
    if type(e.units) is not int or e.units<0 or e.source not in CORPUS or e != research(e.source):
        raise ValueError('Evidence does not match trusted source')

def analyze(e):
    validate(e)
    return Analysis(e,str(Decimal(e.unit_price)*e.units))

def write(a):
    validate(a.evidence)
    if a != analyze(a.evidence): raise ValueError('Invalid arithmetic receipt')
    return f'Project {a.evidence.source}: total ${a.total}. Source: {a.evidence.source}.'

def run(intent: Literal['lookup','report'], key: str):
    if intent not in ('lookup','report'): raise ValueError('Unknown route')
    e=research(key)
    validate(e)
    return e if intent=='lookup' else write(analyze(e))

if __name__=='__main__':
    print(run('report','alpha'))
