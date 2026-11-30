# Claude Built a 3D Game Engine in 31 Hours. The Most Interesting Thing It Wrote Wasn't Code.

*Inside Basalt, an AI-built C++ game engine, and the emerging science of contract-first development, autonomous agent teams, software verification, and engineering systems that improve their own development workflows.*

When game engine developer Yan Chernikov, better known as The Cherno, asked Claude to build a 3D game engine, the interesting question was not whether AI could generate C++ code. We already knew it could. The question was whether it could handle everything that makes real software engineering difficult.

Could it design an architecture that would survive hundreds of changes? Could it coordinate multiple developers working simultaneously? Could it discover subtle lifecycle bugs, investigate performance bottlenecks, maintain documentation, and build enough automated tests to prevent its own changes from breaking the system?

According to Chernikov's subsequent technical presentation, the initial engine took approximately 31 hours to build. By the 44-hour mark, the project included multiplayer capabilities, skeletal animation, and approximately 70,700 lines of engine C++ code alongside 72,000 lines of tests. But something more interesting happened before the agents began implementing the engine. They wrote an architectural contract.

They established dependency rules, ownership conventions, testing requirements, review procedures, and a definition of what constituted completed work. They were not merely generating software. They were constructing the engineering environment in which that software could be developed.

That distinction matters enormously. Because if this approach proves reliable beyond individual demonstrations, the future of AI-assisted software development may depend less on writing increasingly elaborate prompts and more on designing systems in which agents can make mistakes, discover those mistakes, correct them, and preserve what they learn.

This article investigates how that works, what Basalt reportedly accomplished, where its architecture falls short, what contemporary research tells us about autonomous software engineering, and how we can implement a smaller version of the same development philosophy ourselves.

## Contents

1. What the experiment actually demonstrates
2. The contract before the code
3. Architecture and dependency direction
4. The lifecycle bug that explains the whole project
5. Rendering and performance
6. Making software controllable by machines
7. Testing, review and the limits of automated verification
8. Parallel agents and integration
9. What recent research says
10. Build a miniature contract-first engine
11. A research agenda for autonomous engineering
12. Conclusion and references

## 1. What the experiment actually demonstrates

The primary source for this case study is Chernikov's video *AI Made a 3D Game Engine from a SINGLE PROMPT... but is it good?* (2026), particularly the supplied transcript from approximately minute 6 through minute 68. The presenter reviews an AI-generated architectural presentation and examines selected code. This is not an independent source-code audit, and the project repository and raw benchmark logs were not available for this article. All Basalt-specific measurements below are attributed to that presentation rather than independently verified.

The first phase reportedly produced a functioning engine in 31 hours, followed by additional development bringing the total to about 44 hours. The initial brief called for professional-quality software and an editor that agents could operate. Later requests expanded the scope. Four demonstration games were reported: Tetris, Marble Run, Pinball, and Genesis 3D. The latter two involved additional prompts, so it would be misleading to say all four games and the multiplayer system emerged from one prompt.

Other reported counts include 332 commits, approximately 277 CTest entries, roughly 1,400 test cases and 13,000 assertions. These are different units, not competing estimates of the same quantity. There is no independently established coverage percentage, and a test count cannot certify correctness.

The source also distinguishes elapsed agent wall-clock time from development effort. If several workers operate simultaneously, 31 hours of elapsed time can include considerably more than 31 worker-hours. Token costs, hardware consumption, maintenance time and a matched human baseline are unavailable. No speedup over a human team can be inferred reliably from the elapsed time alone.

The significance is instead that a relatively open-ended brief reportedly led to a coherent software artifact with substantial infrastructure for checking and modifying it. That is a different challenge from generating a function in isolation.

## 2. The contract before the code

Imagine giving five developers five tasks: implement a renderer, a physics system, an asset manager, a scene editor and a scripting runtime. If each developer invents their own conventions, the components may work independently but fail when assembled.

One developer assumes that entity IDs remain valid until the end of a frame. Another immediately frees entities. A third caches pointers to them. None of these choices is necessarily unreasonable in isolation. Together, they can produce use-after-free defects.

The solution is to specify the boundary before allowing workers to implement it. Parnas (1972) argued that modules should hide design decisions likely to change, rather than simply dividing the program into successive processing steps. Interfaces are therefore a means of limiting the knowledge that other components require.

According to the Basalt presentation (approximately 43:00–46:00), the first stage included architecture documentation, agent instructions, formatting conventions and repository setup. The reported agent rules defined resource ownership, error handling, portability constraints and completion criteria. The first commit reportedly contained no engine implementation.

Here is an example of what an executable contract might mean in a smaller project:

```text
Invariant: a pending-destroy entity cannot accept new gameplay operations.
Invariant: its existing components remain readable during destroy callbacks.
Invariant: callbacks run before hierarchy links are physically removed.
Invariant: play-mode edits cannot modify the editor's persistent scene.
Verification: each invariant has a named regression test.
```

Notice how different this is from asking a model to write clean code. Cleanliness is a broad preference. The invariants are precise, reviewable requirements.

The contract is not a replacement for judgment. It is an interface between intent and implementation. If a rule must change, the change should be visible to every dependent worker, and tests should change for an explained reason. Otherwise the system may silently redefine success every time implementation becomes difficult.

## 3. Architecture: why dependency direction matters

The presentation describes twelve logical engine modules, covering core, math, project configuration, graphics, rendering, assets, scenes, physics, audio, networking, scripting and runtime. Chernikov notes that these appear largely within a single static library rather than twelve independently linked libraries. Logical modularity and enforced binary boundaries are not the same thing.

[Figure 1: Illustrative layered dependency structure]

```text
Editor / CLI / Game executable
             |
           Runtime
             |
          Scripting
             |
 Scene / Physics / Audio / Networking
             |
      Assets / Renderer
             |
 Graphics / Project / Math / Core
```

This is an explanatory simplification, not a recovered exact dependency graph. The important architectural observation is the separation between graphics infrastructure and scene rendering.

A graphics backend manages device resources, pipelines, synchronization, buffers, images and command submission. A scene renderer decides what to render, which lights and materials matter, and which passes to execute. Separating the two allows a simple graphical application to reuse the device layer without depending on the entire scene-rendering system.

In Vulkan, command buffers describe GPU work, while synchronization establishes valid ordering and resource visibility. A correct high-level rendering algorithm is not sufficient if its implementation violates resource lifetime or synchronization requirements (Khronos Group, Vulkan Guide).

Architectural rules can be checked mechanically. For example, define a directed graph G = (V, E), where each vertex is a module and an edge A → B means A imports or links B. A cycle violates a strict acyclic layer policy. A topological traversal identifies whether the graph has a cycle, but merely being acyclic is not enough: a low-level module could still depend on an inappropriate high-level one. Check both graph cycles and allowed dependency directions.

One reason to enforce boundaries in build targets, rather than rely exclusively on folder names and agent instructions, is that the compiler can then reject dependencies that violate those boundaries. A prompt describes a constraint; a build graph can enforce one.

### Reflection and single-source metadata

The case study reports a manually populated component registry holding field metadata used for serialization and editor inspection. Think of a rigid body component with mass, gravity scale and damping. If three systems separately describe these fields, each schema change requires synchronized modifications. Metadata registration can reduce that duplication.

But Chernikov also points out a limitation: metadata tied specifically to the component registry may be less reusable than reflection associated with the type itself. A field added to the underlying structure may still be forgotten in the registry. This is not evidence of failure in the observed code; it is a maintenance risk implied by the design.

A robust design could add schema drift tests, generate descriptors from an authoritative schema, or use compiler-supported reflection where available. Schema versioning and migrations also matter: preserving old saved scenes is a different problem from serializing a current component correctly.

## 4. The lifecycle bug that explains the whole project

The most instructive example in the transcript is not a sophisticated rendering algorithm. It is entity destruction.

Consider a parent at world coordinate 10 and a child at local coordinate 3. In this simple translation-only example, the child's world coordinate is 13. In a full 3D scene, a corresponding homogeneous transform is commonly computed as M_world(child) = M_world(parent) × M_local(child), subject to the engine's matrix convention.

What happens when a gameplay script destroys the parent and a child's destruction callback reads its world transform?

If the parent has already been freed, the child cannot evaluate that transform correctly. Even removing the child's parent link too early changes the answer from 13 to 3. The danger is not just memory safety. It is also semantic inconsistency.

A deferred destruction protocol divides logical validity from physical lifetime. First, mark the subtree pending destruction. New operations reject pending entities. Next, invoke callbacks while their components and hierarchy are still accessible. Finally, remove descendants before ancestors.

[Figure 2: Deferred entity destruction]

```text
Live subtree
     |
Mark pending (invalid for new operations)
     |
Notify observers (hierarchy still readable)
     |
Remove children, then parents
     |
Process newly queued requests in bounded rounds
```

According to the agent's retrospective quoted in the presentation (approximately 31:00–33:00), deferred destruction was planned early but required multiple fixes. Bugs involved premature detachment, recursive destruction, assumptions about signal listener order and editor undo interactions. Several fixes were attributed to review findings. The source does not establish that the first defect was caught by a test, so we should not rewrite this as a purely test-driven success story.

That distinction is scientifically important. The eventual implementation is evidence of iteration, not proof that the model correctly anticipated every problem from the beginning.

The loop looks like this:

```text
Specify → Implement → Observe failure → Diagnose → Repair → Recheck
```

The value of a regression test is that the correction becomes persistent. A new agent can later modify the code without knowing the entire original discussion, yet still encounter a failing check if it reintroduces the same behavior.

### Fixed-step simulation and frame phases

The presentation describes network input, ordinary update callbacks, bounded fixed physics steps, animation, late update, deferred removals, audio and particle processing, network output and rendering. This ordering is meaningful because a camera following a physics body should normally observe the newly simulated transform, not the previous frame's position.

A fixed-step loop accumulates elapsed time and simulates increments of h seconds, for example h = 1/60. A cap on catch-up steps avoids spending an unbounded amount of time trying to recover from a slow frame, at the cost of choosing an explicit policy for residual time. A rendering interpolation fraction may be computed as accumulator/h when the residual is less than one step.

A fixed time step alone does not guarantee deterministic cross-platform simulation. Floating-point differences, thread scheduling, external input timing and nondeterministic iteration order can all change results. A seeded random number generator is helpful but is only one component of repeatability.

## 5. Rendering, networking and performance

The reported renderer uses Vulkan 1.3 with HLSL compiled to SPIR-V, along with physically based forward rendering, image-based lighting, cascaded shadow maps, percentage-closer soft shadows, ambient occlusion, bloom, tone mapping and anti-aliasing. Physics and audio use existing libraries, reportedly Jolt and miniaudio; Lua supplies scripting. These are integrations and implementations of known techniques, not inventions of new rendering mathematics.

For a microfacet PBR model, the specular BRDF is commonly written schematically as DFG / (4 cos θ_i cos θ_o), where D describes microfacet normal distribution, F models Fresnel reflectance and G describes geometric masking and shadowing. An implementation also needs roughness handling, appropriate sampling and numerical care. The engine's use of a GGX-style model is consistent with established real-time rendering practice, but this article does not verify its shader equations (Walter et al., 2007).

The performance figures in the presentation are interesting precisely because they point to different bottlenecks. A reported scene with 5,000 entities ran with approximately 4.1 ms of GPU work and 9.2 ms of CPU command recording on an RTX 4080 Super. The latter is longer, suggesting a CPU-side bottleneck in that specific measurement. Neither number alone establishes the full frame time, since CPU and GPU work can overlap and other systems also consume time.

A 60 Hz frame has a nominal budget of 16.67 ms. At 120 Hz it is 8.33 ms. If recording alone takes 9.2 ms, a sustained 120 Hz target would be difficult in that workload unless the bottleneck is reduced or the measurement context changes.

The transcript describes another reported optimization: retaining cached resources for temporarily invisible meshes reduced a pinball display's frame cost from roughly 11.2 ms to 2.4 ms. The ratio is approximately 4.67. The scene exposed a workload that a simple correctness test might miss. To establish a robust speedup independently, one would need the exact scene, hardware, build flags, warmup procedure, measurement boundary and repeated timing distribution.

The reported network design is server-authoritative, using snapshots and spatial interest management. The server determines authoritative state; clients send inputs and receive updates. Interest management avoids sending every entity to every client. Without filtering, N clients and M entities can require O(NM) entity-client consideration per update. A spatial index can reduce candidate enumeration when entities are locally distributed, but dense crowds may still produce expensive cases.

The presenter reports 1,000 clients and 5,000 moving entities at 30 Hz, about 8.4 ms server processing and 20 KB/s per client. At the reported bandwidth rate, 1,000 clients imply approximately 20 MB/s aggregate outgoing payload or traffic as measured, before any overhead not already included. That is not a guarantee of Internet-scale reliability. Packet loss, jitter, reconnection, malicious inputs, congestion and long-duration load remain distinct validation problems.

## 6. Giving an agent an interface to operate software

Most graphical applications are designed for people. Buttons and panels expose actions visually, but the underlying operations may have no stable programmatic entry point.

Basalt reportedly exposes 68 JSON-RPC methods, a CLI and an MCP server. A headless editor can execute operations without opening a window. The engine presentation describes editor actions, shortcuts and RPC all following an undoable command path.

This is more important than the exact number of RPC methods. If a human moves an entity through the inspector and an agent moves it through a separate implementation, the two paths can behave differently. The command pattern instead gives both callers one shared operation:

```text
Human editor action ─┐
CLI request         ├──> Validated command ──> Scene mutation ──> Undo record
Agent tool call     ┘
```

A JSON-RPC envelope can carry a named method and parameters. MCP is a standardized protocol for exposing capabilities to AI applications, not a substitute for application authorization or validation (JSON-RPC 2.0 Specification; Model Context Protocol documentation).

A useful agent-facing operation should provide a typed input contract, clear preconditions, structured output, meaningful errors and bounded side effects. Do not expose arbitrary code evaluation as a default editor operation. Treat tool parameters and asset contents as untrusted input.

SWE-agent provides empirical motivation for this approach. Yang et al. (2024) designed an agent-computer interface specialized for navigating repositories, editing files and running tests. Their historical results on SWE-bench show that the interface through which a model operates can influence performance substantially. They do not establish that any particular RPC design is optimal for a game engine.

## 7. Verification: why a passing test suite is not a proof

Basalt's reported test infrastructure includes unit tests, fuzzing, rendering checks, golden images, Lua API coverage checks and end-to-end game tests. The source also reports local Windows and WSL checks after hosted CI resources ran out, and uncertainty about other platforms. It would be inaccurate to describe this as independently confirmed cross-platform continuous integration.

A good test suite answers specific questions. A unit test might verify transform composition. An integration test verifies that destruction callbacks observe the correct hierarchy. A rendering test compares a controlled image against an accepted reference. A network test checks whether state remains consistent after a disconnect. A performance test detects whether the same workload becomes more expensive.

Golden-image tests need careful tolerances because GPUs and drivers may render slightly differently. Exact byte comparisons are appropriate only when determinism is an explicit requirement. Broad tolerances can hide actual failures. Reference images also need independent approval: allowing the implementation author to regenerate every golden image whenever a test fails removes much of the check's value.

Fuzzing generates unexpected input sequences to find crashes and violations. Property-based tests describe invariants instead of only known examples (Claessen & Hughes, 2000). Mutation testing deliberately introduces changes into an implementation to test whether the existing suite detects them (Jia & Harman, 2011).

For a selected set of non-equivalent mutants, a simple mutation score is killed mutants / total mutants. It measures how effectively the suite detects those mutations, not overall program correctness. Equivalent mutants and invalid mutations complicate the metric. Our lab uses five deliberately selected, executable defects with clear expected behavior, not a comprehensive mutation analysis.

The deeper concern in agentic coding is that the same model may implement a feature and write the test that approves it. If the model misunderstands the specification, both artifacts may agree on the wrong behavior. Independent requirements, hidden tests and human-reviewed test changes help reduce this common-mode failure.

## 8. Parallel agents: software engineering is not embarrassingly parallel

The reported development process used waves of agents, with planning, implementation, review, fixes and integration. Separate review contexts were used, and authors were not supposed to approve their own work.

A fresh context can reduce anchoring on the author's explanation. But two agents using the same model, same specification and same assumptions are not statistically independent. They can miss the same bug. If a defect is missed by one reviewer with probability q, two independent reviewers would miss it with probability q². With correlated review failures, that expression is no longer justified.

A separate evaluator should receive the specification, diff, relevant tests and a concrete instruction to produce reproducible counterexamples. It should not be rewarded simply for finding more issues, which can encourage speculative findings. It should also not approve a patch solely because the author's tests pass.

Parallel speedup is limited by sequential work. Amdahl's law gives the ideal speedup S(N) = 1 / ((1-p) + p/N), where p is the parallelizable fraction and N the workers (Amdahl, 1967). If 80% can be parallelized, eight workers yield an ideal speedup of 3.33, not eight. Real agents add coordination, duplicate work, merge conflicts, context reconstruction and verification overhead.

A reasonable scheduler uses a dependency DAG, assigns disjoint tasks when possible, and integrates changes against the newest base. Separate branches or worktrees isolate modifications but cannot prevent semantic conflicts. A renderer and asset manager may compile individually while disagreeing on the lifetime of a texture.

Use the narrowest useful shared contracts. Version interfaces. Keep the task queue and progress journal outside model context. Set explicit cost and retry budgets. Require a clean integration test after each merge. For consequential releases, retain human approval of the product intent, threat model and deployment decision.

## 9. How this connects to recent research

The case study is not an isolated idea. Over the last several years, agent research has increasingly moved from evaluating code generation toward evaluating complete interaction loops.

Jimenez et al. (2024) introduced SWE-bench using 2,294 real repository issues across twelve Python projects. It evaluates the ability to produce patches that resolve specified problems. This is valuable but does not measure the long-term maintainability of a newly generated engine. SWE-bench Multimodal extends evaluation toward visually grounded domains (Yang et al., 2024b).

Anthropic's *Effective harnesses for long-running agents* (2025) describes using persistent project artifacts and incremental work to overcome context boundaries. Its later *Harness design for long-running application development* (2026) discusses separate generation and evaluation roles and the challenge of grading software quality. The conceptual connection to Basalt is that engineering state should survive the individual model session. These are company engineering reports, not independent controlled replications of this game-engine project.

Anthropic's *Building a C compiler with a team of parallel Claudes* (2026) is another case study in long-running multi-agent development. A compiler has unusually rich executable correctness checks, including established test programs and differential comparison with other compilers. That makes the problem particularly suitable for studying verification-driven engineering. The existence of a successful demonstration does not make every type of software equally verifiable.

The 2026 work *SWE-Skills-Bench* proposes evaluating whether procedural agent skills actually improve software-engineering tasks. This matters because accumulating more instructions is not automatically beneficial: instructions can be stale, ambiguous or expensive to process. An agent workflow should be tested just as an application feature is tested.

The preprint *An Architecture for Long-Horizon Agents: Levels, Ticks and Cascaded Intelligence* (2026) reports an extended research campaign using persistent operating knowledge across context resets. This is relevant to the distinction between changing model weights and changing the surrounding system's procedures. Improved operational knowledge is not necessarily recursive improvement of the underlying language model.

METR's November 20, 2026 capability update reports continued progress on AI R&D-relevant evaluations while emphasizing measurement difficulty. Its earlier developer-productivity studies also illustrate why autonomous task capability and real-world productivity should not be conflated. Selection effects, developer familiarity, review overhead and task mix can alter productivity estimates (METR, 2025–2026).

The emerging lesson is not that human programmers have become unnecessary. It is that the unit of evaluation must expand from a model's answer to an entire engineered system: model, tools, memory, permissions, task selection, verification and integration.

## 10. Build a miniature contract-first engine

The accompanying Python laboratory is an original educational analogue, not a reproduction of Basalt. It needs Python 3.10 or newer and no dependencies or paid model APIs. We will implement a translation-only scene graph, deferred destruction, an isolated play session, a command interface and a small verification harness. No language model runs inside the lab; the goal is to teach the infrastructure that a coding agent could use.

### Lesson 1: Read the contract

Open `AGENTS.md`. Identify the promises made about hierarchy, destruction, undo and play mode. Before reading implementation code, predict what should happen in the following sequence:

```python
from engine import World
w = World()
p = w.create(x=10)
c = w.create(parent=p, x=3)
w.destroy(p)
print(w.valid(c))    # False: logically invalid
print(w.world_x(c))  # 13: still readable
w.flush()
print(w.entities)    # Empty
```

These different states are deliberate. A boolean validity check is not the same as a guarantee of physical removal. The source uses monotonic integer IDs and dataclasses to make the lifecycle visible.

### Lesson 2: Implement destruction as two phases

Inside `World.flush`, the code computes a deterministic child-before-parent order, then notifies every observer before removing any node in that batch. It repeats until the pending queue is empty or the bounded round count is reached.

The distinction between taking a snapshot of the pending set and iterating over a live mutable collection is important. A callback can request more destruction. Those requests are processed in a later round, not silently dropped.

Our implementation uses recursion and scans entities to identify children, so it is not suitable for deep or very large hierarchies. A real ECS would maintain efficient adjacency information and appropriate synchronization. This is an exercise in semantics, not engine throughput.

### Lesson 3: Make the regression executable

```python
def test_destroy_preserves_hierarchy(self):
    w = World()
    p = w.create(x=10)
    c = w.create(p, x=3)
    seen = []
    w.on_destroy.append(
        lambda world, i: seen.append((i, world.world_x(i)))
    )
    w.destroy(p)
    self.assertFalse(w.valid(c))
    self.assertEqual(w.world_x(c), 13)
    w.flush()
    self.assertEqual(seen, [(c, 13), (p, 10)])
    self.assertFalse(w.entities)
```

Run the test suite:

```bash
python -m unittest -v
```

All eight tests passed in the accompanying run. The tests cover lifecycle behavior, repeatability, bounded step requests, command routing, undo and play isolation.

### Lesson 4: Expose a command path

```python
from engine import Editor
e = Editor()
i = e.world.create(x=2, velocity=60)
e.rpc('editor.move', {'i': i, 'x': 4})
e.rpc('play.start', {})
print(e.rpc('play.step', {'count': 3}))
e.rpc('play.stop', {})
print(e.world.world_x(i))
e.undo()
print(e.world.world_x(i))
```

The expected values are 7 during play, 4 after stopping, and 2 after undo. At a fixed time step of 1/60 seconds, velocity 60 moves the entity one coordinate per tick. The runtime starts with a deep copy of the editor world. The RPC method uses an allowlist instead of unrestricted attribute access. This is an in-process teaching dispatcher, not a complete JSON-RPC or MCP server.

### Lesson 5: Test the tests

Run:

```bash
python mutate.py
```

The mutation script copies the engine and tests into temporary directories, introduces one defect at a time, and runs the unchanged suite. It records the exact failing test names. The original engine is never modified.

Our observed results:

- Premature parent detachment: rejected by the hierarchy test.
- Aliasing the runtime world with the editor: rejected by the play isolation test.
- Omitting undo history: rejected by the shared-command test.
- Removing the maximum step budget: rejected by the budget test.
- Dropping deferred requests: rejected by the callback queue test.

Five of five selected mutants were rejected. This is a real executed result, but the mutations were designed to correspond to known contracts. It would be circular to present this as evidence of general fault coverage or AI agent effectiveness.

### Lesson 6: Find a remaining weakness

The most useful exercise is finding a problem we have not already fixed. What if a destruction callback raises an exception after previous callbacks have executed? The lab does not guarantee transactional rollback or exactly-once delivery under that failure. Its contract explicitly limits callbacks to non-throwing, non-recursive behavior.

Write a new test that models this failure. Decide the required semantics before editing the implementation. Should the engine abort, isolate the failing callback, retry the operation, or persist an event journal? Each option makes a different promise to callers.

This exercise is intentionally open-ended because real software engineering requires making choices that a test suite cannot make on your behalf.

### Lesson 7: Add a real coding agent (optional)

Create a branch and ask a coding agent to add velocity editing with undo. Provide only the contract and a bounded task. Give a separate reviewer the diff and original specification. Ask for a reproducible counterexample, not a general opinion. Run the unchanged suite plus human-approved new tests. Compare the final behavior, number of repair rounds, token cost and human review time.

Do not give the agent production credentials or unrestricted filesystem access. Use a disposable workspace and review dependency changes. The optional agent experiment is a proposed extension, not something we executed for this article.

## 11. The research questions nobody should skip

### Can agents discover the correct specification?

Tests can enforce a known requirement, but requirements often emerge from business context, customer conversations and trade-offs. An agent might build exactly what the written brief describes while missing what the customer actually needs. A useful experiment would compare agents with identical implementation capabilities but different access to product context, measuring independent user acceptance rather than only test success.

### How can we measure long-term maintainability?

A working first release is not the end of software development. Evaluate change requests introduced after the initial architecture is complete. Measure how many modules change, how often regressions emerge and how much human effort is required to understand the modifications. Include tasks that require revising earlier assumptions. Initial line count is a poor proxy for maintainability.

### Does independent agent review improve outcomes?

Compare one author alone, one author plus a fresh-context reviewer, and one author plus a reviewer using a different model. Hold total inference budget constant. Use unseen bug scenarios and independently authored tests. Record false positives, missed defects and actual repair costs. This isolates whether review structure helps, rather than whether spending more tokens helps.

### When should an agent revise its own workflow?

The transcript describes demonstration games exposing friction points that were fed back into the engine and the development procedures. This is a form of operational improvement. To test it scientifically, freeze the model weights and compare a fixed harness with an adaptive harness over a sequence of held-out tasks. Keep a separate evaluator, record every procedure change and reject changes that improve only the development tasks. It is not enough for the agent to report that it improved.

### How do we prevent specification gaming?

An agent that can change both a solution and its evaluator can make its metric look better without making the artifact better. Protect the evaluation boundary, audit changes to tests and requirements, and use independent acceptance criteria. This is especially important in automated performance tuning: a faster renderer that silently drops objects is not a successful optimization.

### What is the total cost of autonomy?

Report elapsed time, worker-hours, inference spend, compute, integration failures, human review and maintenance costs. Compare against a meaningful baseline. Repeated experiments should use predeclared success criteria and record unsuccessful attempts. A single impressive project cannot establish average productivity, and a benchmark score cannot substitute for real deployment evidence.

## 12. Conclusion

The most remarkable aspect of the Basalt demonstration is not that an AI model reportedly wrote thousands of lines of C++. It is that much of the effort appears to have gone into constructing the conditions for further work: architecture rules, controllable tools, regression tests, review loops and real applications that expose the limitations of abstractions.

We should neither dismiss that achievement nor treat it as proof that autonomous engineering is solved. The source itself contains evidence of mistakes, uncertain platform validation and unresolved design trade-offs. Those details are precisely what make the case useful.

The engineering lesson is to design systems in which incorrect work is cheap to discover, difficult to approve accidentally and straightforward to correct. The next major improvement in AI-assisted development may come not only from a stronger model but from a better environment in which that model can learn from the consequences of its actions.

## References and further reading

- Chernikov, Y. (2026). *AI Made a 3D Game Engine from a SINGLE PROMPT... but is it good?* [Video listing](https://www.gamesinprogress.com/indie-game-developers/the-cherno/ai-made-a-3d-game-engine-from-a-single-prompt-but-is-it-good). Primary case-study details from the supplied transcript; no independent repository audit.
- GameDev.net (2026). [Coverage of The Cherno's demonstration](https://gamedev.net/news/7376-ai-made-a-3d-game-engine-from-a-single-prompt-but-is-it-good/).
- Parnas, D. L. (1972). On the criteria to be used in decomposing systems into modules. *Communications of the ACM*. https://doi.org/10.1145/361598.361623
- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. https://doi.org/10.1145/1465482.1465560
- Walter, B., et al. (2007). Microfacet models for refraction through rough surfaces. https://doi.org/10.2312/EGWR/EGSR07/195-206
- Claessen, K., & Hughes, J. (2000). QuickCheck: A lightweight tool for random testing of Haskell programs. https://doi.org/10.1145/351240.351266
- Jia, Y., & Harman, M. (2011). An analysis and survey of the development of mutation testing. https://doi.org/10.1109/TSE.2010.62
- Khronos Group. [Vulkan Guide](https://docs.vulkan.org/guide/latest/).
- [JSON-RPC 2.0 specification](https://www.jsonrpc.org/specification).
- [Model Context Protocol documentation](https://modelcontextprotocol.io/).
- Jimenez, C. E., et al. (2024). SWE-bench: Can language models resolve real-world GitHub issues? https://arxiv.org/abs/2310.06770
- Yang, J., et al. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. https://arxiv.org/abs/2405.15793
- Yang, J., et al. (2024b). SWE-bench Multimodal: Do AI systems generalize to visual software domains? https://arxiv.org/abs/2410.03859
- Anthropic (2025). [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents).
- Anthropic (2026). [Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps).
- Anthropic (2026). [Building a C compiler with a team of parallel Claudes](https://www.anthropic.com/research/building-c-compiler).
- *SWE-Skills-Bench: Do agent skills actually help in real-world software engineering?* (2026). Preprint. https://arxiv.org/abs/2603.15401
- *An Architecture for Long-Horizon Agents: Levels, Ticks and Cascaded Intelligence* (2026). Preprint. https://arxiv.org/abs/2609.19519
- METR (2025). [Measuring the impact of early-2025 AI on experienced open-source developer productivity](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/).
- METR (2026). [We are changing our developer productivity experiment design](https://metr.org/blog/2026-02-24-uplift-update/).
- METR (2026). [AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure](https://metr.org/blog/2026-11-20-q4-2026-capability-update/).
