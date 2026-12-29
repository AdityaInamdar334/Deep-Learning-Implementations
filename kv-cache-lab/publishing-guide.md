# Publishing guide: KV cache

## Recommended title

Your LLM Remembers the Conversation. So Why Does It Keep Getting Slower?

## Recommended subtitle

A deep dive into the KV cache, using Qwen2.5-0.5B to calculate memory costs and a reproducible NumPy experiment to investigate long-context decoding. Run it on your laptop, then test the actual model on CUDA or Apple Silicon.

## Other headlines

- Your LLM Has a Memory. Every New Token Makes It More Expensive.
- Your LLM Isn't Recomputing the Past. It's Reading It Again.
- A 0.5B LLM Can Store 384 MiB of KV Cache for One Conversation
- Why Faster GPUs Still Struggle With Long Conversations
- The Hidden Memory Cost of Every Token Your LLM Generates

## One hero image only

File: KV-Cache-Reading-Memory-Hero.gif

Placement: immediately after the opening paragraph ending "The difference lies in how much of the model's memory must be accessed each time it produces a new token." In Medium, insert this GIF manually and remove the placeholder marker.

Caption: For Qwen2.5-0.5B, one sequence's logical uncompressed 16-bit KV cache grows from 3 MiB at 256 tokens to 384 MiB at 32,768 tokens. The animation is a schematic of full-context attention reading cache state, not an inference benchmark or memory allocator measurement.

Alt text: Animated comparison showing a new token's query accessing a short and long key-value cache, with analytical payloads of 3 MiB and 384 MiB.

## Medium tags

Artificial Intelligence, Machine Learning, Large Language Models, Software Engineering, Deep Learning

## SEO

Title: Why LLM Inference Slows at Long Contexts: KV Cache and GQA

Description: Derive the KV-cache cost of Qwen2.5-0.5B, understand GQA and Flash-Decoding, and reproduce a controlled attention experiment on your own laptop.

Estimated reading time: 17–20 minutes, depending on how closely readers follow the code.

Publication fit: AI Advances or Towards AI (editorial fit suggestion, not an acceptance guarantee or a verified current submission status).

## Paste into Medium

Open the standalone HTML file in a browser, click Copy article, and paste into Medium's editor. The source Markdown is provided as a fallback. Insert the hero GIF manually; check code block formatting and links before publishing. No import to Medium was attempted.

## Integrity statement

The CPU NumPy experiment and four unit tests were executed. Qwen memory sizes are analytical calculations from the official configuration. The optional pretrained-model inference script was syntax-checked only and not executed. No GPU or end-to-end LLM speed improvement is claimed.
