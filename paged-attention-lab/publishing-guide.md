# Publishing guide

## Recommended title

Your LLM Server Has Free Memory. So Why Can't It Fit Another Request?

## Subtitle

How PagedAttention solves KV-cache fragmentation, why one simulated allocator rejected an 18 MiB request with 24 MiB free, and what 20,000 synthetic requests reveal about serving long contexts. Reproduce the experiments on any laptop.

## Alternative headlines

- 24 MiB Free. An 18 MiB Request Failed. Here's What PagedAttention Changes.
- Why Your LLM Can't Use All Its Free KV Cache
- Your GPU Memory Isn't Full. Your Allocator Can't Find the Space.
- PagedAttention Eliminated Fragmentation, but Admission Barely Increased. Why?
- The Memory Management Problem Hiding Inside LLM Serving

The numerical memory sizes are analytical Qwen2.5-0.5B payload equivalents for the crafted simulation, not observed VRAM.

## Hero GIF

File: PagedAttention-Fragmentation-Hero.gif

Placement: immediately after the opening paragraph ending "The difference explains why the organization of memory can matter as much as its size." Remove the placeholder when inserting the GIF manually.

Caption: In a fixed-block simulation, two separated 1,024-position holes provide enough total space for a 1,536-position request, but no large enough contiguous region. Paged allocation uses both holes. Expressed as uncompressed 16-bit Qwen2.5-0.5B KV payload, the requested amount is 18 MiB and the aggregate free capacity is 24 MiB. Across 20,000 synthetic arrivals, paging eliminated external-fragmentation rejections and admitted 42.32% of offered long requests compared with 26.16% for first-fit. These are simulation results, not GPU benchmarks.

Alt text: Two segmented KV-cache pools show a contiguous allocator rejecting a new sequence, then a paged allocator placing its logical blocks in two separate holes around another active sequence.

## Tags

Artificial Intelligence, Large Language Models, Machine Learning, Software Engineering, MLOps

## SEO

Title: PagedAttention Explained: KV Cache Fragmentation and LLM Serving

Description: Learn why LLM cache allocations can fail despite enough aggregate free memory, how PagedAttention maps blocks, and reproduce a 20,000-request simulator.

Estimated reading time: 18–21 minutes.

Suggested publications: AI Advances, Towards AI or GoPenAI; editorial fit, not guaranteed acceptance.

## Medium formatting

Open the supplied HTML in a browser, click Copy article, and paste into Medium. Upload the hero GIF manually. Check code blocks and reference links. The Markdown file is a fallback. Medium import was not tested.

## Research integrity

The allocator simulation, two-region example, numerical attention equality, and eight tests ran. The Qwen memory sizes are analytical. No GPU model or serving benchmark was executed; the optional server observation script is syntax-checked only.
