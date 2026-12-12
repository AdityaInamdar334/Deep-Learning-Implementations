from dataclasses import dataclass
from time import sleep

@dataclass(frozen=True)
class ResourceSpec:
    name: str
    attributes: tuple
    dependencies: tuple
    build_cost: float

SPECS = [
    ResourceSpec(
        name="weights",
        attributes=("model", "dtype"),
        dependencies=(),
        build_cost=4.0
    ),
    ResourceSpec(
        name="kv_cache",
        attributes=(
            "cache_capacity",
            "dtype"
        ),
        dependencies=("weights",),
        build_cost=1.0
    ),
    ResourceSpec(
        name="kernels",
        attributes=(
            "attention_backend",
            "dtype"
        ),
        dependencies=(),
        build_cost=2.0
    ),
    ResourceSpec(
        name="graphs",
        attributes=("max_batch_size",),
        dependencies=(
            "weights",
            "kv_cache",
            "kernels"
        ),
        build_cost=3.0
    )
]

@dataclass
class ResidentResource:
    signature: tuple
    generation: int

class ResourceManager:
    def __init__(self):
        self.resources = {}
        self.generation = 0
    def signature(self, spec, config):
        attributes = tuple(
            (key, config[key])
            for key in spec.attributes
        )
        dependencies = tuple(
            (
                name,
                self.resources[name].generation
            )
            for name in spec.dependencies
        )
        return attributes, dependencies
    def initialize(self, config):
        rebuilt = []
        reused = []
        simulated_cost = 0.0
        for spec in SPECS:
            signature = self.signature(
                spec,
                config
            )
            existing = self.resources.get(
                spec.name
            )
            if (
                existing is not None
                and existing.signature
                == signature
            ):
                reused.append(spec.name)
                continue
            self.generation += 1
            # Simulate construction work.
            sleep(spec.build_cost)
            self.resources[spec.name] = (
                ResidentResource(
                    signature=signature,
                    generation=self.generation
                )
            )
            rebuilt.append(spec.name)
            simulated_cost += (
                spec.build_cost
            )
        return {
            "reused": reused,
            "rebuilt": rebuilt,
            "simulated_cost": simulated_cost
        }

def main():
    import json
    from pathlib import Path
    config = {"model":"model-v1", "dtype":"float16", "cache_capacity":4096, "attention_backend":"backend-a", "max_batch_size":16}
    manager = ResourceManager()
    cases = [("Cold start", {}), ("Identical restart", {}), ("Backend change", {"attention_backend":"backend-b"}), ("Cache change", {"cache_capacity":8192}), ("Model change", {"model":"model-v2"})]
    results = []
    for (label, changes), expected in zip(cases, [10,0,5,4,8]):
        config.update(changes)
        result = manager.initialize(config)
        assert result["simulated_cost"] == expected
        results.append({"case":label, **result})
        print(label, result)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "resources.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
