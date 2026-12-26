"""CPU-only mathematical illustrations, not a benchmark of Model 7."""
import csv
import math
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def cycles(*sizes):
    graph = []
    start = 0
    for size in sizes:
        if size < 3:
            raise ValueError("simple cycles need >= 3 vertices")
        graph.extend((start + (i-1)%size, start+(i+1)%size)
                     for i in range(size))
        start += size
    return tuple(graph)

def expected_cover(graph):
    n = len(graph)
    full = (1 << n) - 1
    @lru_cache(None)
    def E(mask):
        if mask == full:
            return Fraction(0)
        transitions = [Fraction(0) for _ in range(n)]
        for neighbors in graph:
            uncovered = [v for v in neighbors if not mask & (1 << v)]
            for v in uncovered:
                transitions[v] += Fraction(1, n * len(uncovered))
        progress = sum(transitions)
        assert progress > 0
        return (1 + sum(p * E(mask | 1 << v)
                        for v,p in enumerate(transitions) if p))/progress
    return E(0)

def volume_proxy(n):
    """Log-space evaluation of the figure-eight Kashaev invariant."""
    if n < 2:
        raise ValueError("n must exceed one")
    log_terms = [0.]
    for j in range(1,n):
        log_terms.append(log_terms[-1] + 2 * math.log(2 * math.sin(math.pi*j/n)))
    m = max(log_terms)
    return 2 * math.pi/n * (m + math.log(sum(math.exp(t-m) for t in log_terms)))

def main():
    assert expected_cover(cycles(3)) == Fraction(7,2)
    with (ROOT/'coupon.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['components','exact_expectation','expected_steps'])
        for sizes in [(3,3),(6,), (3,3,3,3),(4,4,4),(6,6),(12,)]:
            e=expected_cover(cycles(*sizes))
            print(sizes,e,float(e))
            writer.writerow(['+'.join(map(str,sizes)),str(e),f'{float(e):.12f}'])
    with (ROOT/'figure_eight.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['N','normalized_log_growth'])
        for n in [10,30,100,300,1000,3000,10000]:
            result=volume_proxy(n)
            print(n,result)
            writer.writerow([n,f'{result:.12f}'])
    assert abs(volume_proxy(10000)-2.0298832128)<0.012

if __name__ == '__main__':
    main()
