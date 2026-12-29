# Publishing guide

## Recommended title

Same 4 Bits. Same Memory. Almost 4× Less Attention Error.

## Subtitle

Why quantizing the KV cache is not the same as quantizing model weights, what KIVI discovered about keys and values, and a reproducible NumPy experiment showing how quantization layout changes attention accuracy. With memory calculations for Qwen2.5-7B and an optional Qwen2.5-0.5B CUDA experiment.

## Alternative headlines

- Your 4-Bit LLM Still Has a 16-Bit Memory Problem.
- I Quantized Both Keys and Values. The Grouping Was the Mistake.
- Why LLM KV Cache Quantization Is About More Than Bit Width.
- 48 KiB Either Way. One Layout Produced Almost Four Times Less Attention Error.
- What KIVI Teaches Us About Compressing an LLM's Memory.

The first experiment is synthetic. Preserve that qualification in the subtitle and opening; do not present the numbers as model quality measurements.

## Hero GIF

File: KV-Quantization-Same-Four-Bits-Hero.gif

Placement: After the opening sentence ending "the distribution of the numbers determines whether spending the same bits preserves the information that matters." Remove the placeholder after manually inserting the GIF in Medium.

Caption: A structured synthetic attention experiment compares identical four-bit packed buffers with different key and value grouping. Per-token grouping for both matrices produces 52.60% mean relative output L2 error, versus 13.48% with channel-grouped keys and token-grouped values. Each representation uses 48 KiB of code and metadata buffers over 10 seeds. Schematic matrix illustrations are not actual tensor plots. This is not a trained-model accuracy or GPU performance result.

Alt text: Two animated matrix diagrams compare row-oriented grouping of both keys and values with column-oriented key grouping and row-oriented value grouping, alongside measured synthetic numerical error at equal storage.

## Tags

Artificial Intelligence, Large Language Models, Machine Learning, Deep Learning, Quantization

## SEO

Title: KV Cache Quantization Explained: Why KIVI Treats Keys and Values Differently

Description: Understand how low-bit KV cache storage differs from weight quantization, calculate Qwen2.5-7B memory needs, and reproduce a packed NumPy attention experiment.

Estimated reading time: 19–22 minutes.

Recommended publication: AI Advances or Towards AI. Editorial fit suggestion, not an acceptance guarantee.

## Medium formatting

Open the HTML in a browser, click Copy article and paste into Medium. Insert the GIF manually and verify formatting. Markdown is the fallback. No Medium import was performed.

## Integrity

The synthetic attention experiment, real NumPy payload accounting and seven tests were executed. Qwen7B sizes are analytical, not device allocations. The optional Qwen0.5B CUDA test is syntax-checked but unexecuted. No trained-model quality or inference speedup is claimed.
