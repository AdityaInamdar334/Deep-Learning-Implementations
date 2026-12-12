import multiprocessing as mp
from multiprocessing import shared_memory
from time import perf_counter
import numpy as np

PARAMETERS = 10_000_000
DTYPE = np.float32
SHAPE = (PARAMETERS,)

def cold_worker(connection):
    start = perf_counter()
    rng = np.random.default_rng(42)
    weights = rng.standard_normal(
        SHAPE,
        dtype=DTYPE
    )
    checksum = float(
        weights[:1024].sum()
    )
    elapsed = perf_counter() - start
    connection.send(
        (elapsed, checksum)
    )
    connection.close()

class PersistentWeights:
    def __init__(self):
        nbytes = (
            PARAMETERS
            * np.dtype(DTYPE).itemsize
        )
        self.shm = shared_memory.SharedMemory(
            create=True,
            size=nbytes
        )
        self.weights = np.ndarray(
            SHAPE,
            dtype=DTYPE,
            buffer=self.shm.buf
        )
        rng = np.random.default_rng(42)
        rng.standard_normal(
            SHAPE,
            dtype=DTYPE,
            out=self.weights
        )
    @property
    def name(self):
        return self.shm.name
    def close(self):
        del self.weights
        self.shm.close()
        self.shm.unlink()

def warm_worker(shm_name, connection):
    start = perf_counter()
    shm = shared_memory.SharedMemory(
        name=shm_name
    )
    weights = np.ndarray(
        SHAPE,
        dtype=DTYPE,
        buffer=shm.buf
    )
    checksum = float(
        weights[:1024].sum()
    )
    elapsed = perf_counter() - start
    connection.send(
        (elapsed, checksum)
    )
    del weights
    shm.close()
    connection.close()

def run_worker(target, args=()):
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(
        duplex=False
    )
    process = ctx.Process(
        target=target,
        args=(*args, sender)
    )
    start = perf_counter()
    process.start()
    sender.close()
    try:
        if not receiver.poll(60):
            raise TimeoutError(
                "Worker did not respond"
            )
        initialization, checksum = (
            receiver.recv()
        )
        total = perf_counter() - start
        process.join(timeout=5)
        return {
            "initialization": initialization,
            "total": total,
            "checksum": checksum
        }
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
        process.join()

def benchmark(repetitions=5):
    owner_start = perf_counter()
    owner = PersistentWeights()
    owner_setup = (
        perf_counter() - owner_start
    )
    cold_results = []
    warm_results = []
    try:
        for _ in range(repetitions):
            cold = run_worker(
                cold_worker
            )
            warm = run_worker(
                warm_worker,
                (owner.name,)
            )
            assert np.isclose(
                cold["checksum"],
                warm["checksum"]
            )
            cold_results.append(cold)
            warm_results.append(warm)
    finally:
        owner.close()
    print(
        "Persistent owner setup:",
        owner_setup
    )
    for metric in [
        "initialization",
        "total"
    ]:
        cold_median = np.median([
            item[metric]
            for item in cold_results
        ])
        warm_median = np.median([
            item[metric]
            for item in warm_results
        ])
        print(
            f"\nMetric: {metric}"
        )
        print(
            f"Cold: {cold_median:.6f}s"
        )
        print(
            f"Warm: {warm_median:.6f}s"
        )
        print(
            f"Speedup: "
            f"{cold_median / warm_median:.2f}x"
        )
    cold_total = sum(
        item["total"]
        for item in cold_results
    )
    warm_total = owner_setup + sum(
        item["total"]
        for item in warm_results
    )
    print(
        "\nTotal cold cost:",
        cold_total
    )
    print(
        "Total persistent cost:",
        warm_total
    )
    import json
    from pathlib import Path
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "restart.json").write_text(json.dumps({"owner_setup": owner_setup, "cold": cold_results, "warm": warm_results}, indent=2))

if __name__ == "__main__":
    benchmark()
