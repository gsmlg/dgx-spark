# Inkling 2 Mini

Both Inkling profiles serve the Thinking Machines Lab checkpoint under
`local-assistant`. They pin the model and tokenizer to revision
`7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`. The checkpoint uses mixed NVFP4
and MXFP8 weights. Its 12 middle layers run three passes with shared weights
and retain separate KV state per pass. [Official model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

Both profiles pin the same Linux ARM64 vLLM image and use TP1, FP8 KV cache,
the `inkling` reasoning and tool parsers, up to four scheduled requests, and a
0.70 GPU memory fraction. They enable text and image inputs and use the
checkpoint's sampling settings. DSpark is disabled.

| Profile | Combined input and output limit per request |
|---|---:|
| `inkling-2-mini` (Inkling default) | 1,048,576 tokens |
| `inkling-2-mini-500k` | 500,000 tokens |

Both limits exceed the upstream single-Spark recipe's 262,144 tokens and
require separate startup and context qualification. [vLLM DGX Spark recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini?hardware=dgx_spark_gb10&features=reasoning%2Ctool_calling)

The four full-attention layers are visited eight times after accounting for the
loop. Those visits use an estimated 16 KiB of FP8 KV per token, or about 7.6 GiB
for one 500K request and 16 GiB for one 1M request. Sliding-window KV,
convolution state, allocator overhead and execution use additional memory.
The four scheduler slots share the runtime's KV pool. [Pinned checkpoint config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6/config.json)

The chat template defaults to high reasoning effort (0.9). Set
`reasoning_effort` on Chat Completions to adjust it. The minimum effort
(`none`) can still produce reasoning. Set `max_tokens` to bound output.

```sh
inkling_profile=inkling-2-mini
# Set inkling_profile=inkling-2-mini-500k to select 500K.
bin/spark-llm validate --profile "$inkling_profile"
bin/spark-llm prepare --profile "$inkling_profile"
bin/spark-llm start --profile "$inkling_profile"
bin/spark-llm test --mode api
bin/spark-llm test --mode context --disruptive
```

The two profiles share the checkpoint and image cache. Each has its own
prepared release. To change context length, select the other profile and
run `prepare`, then `upgrade` with that profile. Check the selected
release's smoke, API, and context reports for the measured capacity.
