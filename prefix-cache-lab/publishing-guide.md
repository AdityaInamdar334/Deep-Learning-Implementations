# Publishing guide

## Recommended headline

One Token Can Break Your LLM's Prompt Cache

## Subtitle

How automatic prefix caching works, why repeated documents are not necessarily reusable, and how moving one synthetic token changed cache reuse from 0.76% to 97.48%. Reproduce the experiment in Python, then try Qwen2.5-0.5B on vLLM.

## Alternatives

- I Moved One Token. My Simulated LLM Prefix Cache Went From 0.76% to 97.48% Reuse.
- Your RAG App Keeps Recomputing the Same Document. Here's Why.
- Your LLM Has Already Read That Document. Why Is It Reading It Again?
- The First 64 Tokens Can Determine Whether Your LLM Reuses Its Cache.
- Same Prompt Tokens. 39 Times More Prefill Positions.

## One hero GIF

File: Prefix-Cache-One-Token-Hero.gif

Place immediately after the opening paragraph ending "the cache identifies a token by the history that precedes it, not just by the token itself." Remove the insertion marker when uploading to Medium.

Caption: In a sequential simulation of 100 prompts, moving a personalized token from before the shared documentation to after it changed the exact-prefix reuse rate from 0.76% to 97.48%. Token multisets are identical per request. The 39.33× reduction in fresh prefill positions is a deterministic simulation result, not a measured inference latency speedup.

Alt text: Two schematic prompt sequences contain 64 common system tokens, 8,128 shared document tokens, one personalized token, and 127 unique question tokens. Moving the personalized token behind the shared document increases aggregate prefix reuse from 0.76% to 97.48%.

## Tags

Artificial Intelligence, Large Language Models, Machine Learning, Software Engineering, RAG

## SEO

Title: LLM Prefix Caching Explained: Why One Token Can Break It

Description: Learn how exact-prefix caching works in vLLM, why token ordering affects cache hits, and reproduce a controlled Python experiment using synthetic prompts.

Estimated reading time: 17–20 minutes.

Publication fit: AI Advances, Towards AI, or GoPenAI. These are editorial suggestions rather than verified submission status or acceptance.

## Publishing

Open the HTML in a browser, click Copy article and paste into Medium. Insert the hero GIF manually. Check all code blocks, links and headings. The Markdown file is a fallback. Medium itself was not used to verify rich text import.

## Research integrity

CPU simulation and numerical toy-model tests actually executed; Qwen2.5-0.5B storage calculation analytical; CUDA model run optional and not executed. No model-answer quality, GPU latency, actual VRAM, service cost or throughput claim is made from the simulation.
