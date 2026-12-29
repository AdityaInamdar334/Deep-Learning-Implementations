# Publishing guide

## Recommended title

Your LLM Can Keep Only 128 Tokens. Which Ones Should It Forget?

## Subtitle

Why an LLM sometimes needs to remember the beginning of a conversation, even when those tokens contain no useful information, and what a reproducible 2,048-to-128-token attention experiment teaches us about StreamingLLM, H₂O and SnapKV. With memory calculations for Qwen2.5-7B.

## Alternative headlines

- When an LLM Forgets the Wrong Four Tokens
- Your LLM Has to Forget Something. How Does It Decide?
- 16× Less KV Cache. Two Very Different Ways to Forget.
- Long Context Is Not the Same as Long Memory.

The 128-position constraint comes from a synthetic experiment, not a limit imposed by Qwen2.5 or any particular model.

## Hero GIF

File: KV-Eviction-Which-Tokens-Hero.gif

Placement: after the paragraph ending "which future computations your model will still be able to perform." Remove the placeholder after uploading the GIF in Medium.

Caption: Two synthetic single-head attention experiments compress 2,048 positions to a budget of 128. Retaining four deliberately constructed initial sinks reduces mean relative output L2 error from 541.26% to 0.091%, while static observation-based retention achieves 100% top-1 lookup on previously observed historical targets and 0.21% on unseen historical targets. Ten seeds. Token illustrations are schematic, not to scale. Not a pretrained-model accuracy or runtime benchmark.

Alt text: Animated two-panel comparison of attention sinks and historical lookup under equal 128-position cache budgets, with measured synthetic error and retrieval rates.

## Tags and SEO

Artificial Intelligence, Large Language Models, Machine Learning, Transformers, LLM Engineering

SEO title: KV Cache Eviction Explained: StreamingLLM, H₂O and SnapKV

Description: Learn why deleting historical keys changes attention normalization and compare recent-only, attention-sink and observation-based retention using a reproducible NumPy lab.

Estimated reading time: 22–25 minutes.

Recommended publications: AI Advances or Towards AI (editorial fit suggestion, not acceptance guarantee).

## Medium formatting

Open the HTML in a browser, click Copy article and paste into Medium. Insert the GIF manually. Confirm code, links and headers after pasting. Markdown is the fallback. No Medium import or publication was performed. 

## Integrity

Ten seeded synthetic runs and seven unit tests were executed. Qwen2.5-7B memory numbers are analytical, not measured GPU allocations. The optional Qwen2.5-0.5B attention inspection script was syntax-checked but not run. No real-model accuracy, runtime memory reduction or throughput result is claimed.
