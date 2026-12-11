# Responses custom tool grammar on Inkling 2 Mini

This is a backport of the request validation and tool description changes
from [vLLM PR #67924](https://github.com/vllm-project/vllm/pull/67924).
The base is the ARM64 Inkling image at
`sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648`
with vLLM `0.1.dev25855+g7cb5dae22.cu130` and xgrammar `0.2.9`.

The request validator checks Lark and regex grammar definitions with xgrammar.
A valid definition goes into the existing tool shim description. The shim
keeps the base image's single-string input schema and strictness settings
for automatic tool selection. An invalid definition returns HTTP 400 with
`param: "tools"`. The model continues to generate the input as free text.

Build from the repository root.

```sh
docker build --pull=false --network=none \
  -t spark-vllm-inkling:responses-grammar-pr67924-r1 \
  patches/vllm-responses-grammar
```

The test release `555971af669e8ed881006742` uses the local image ID
`sha256:5412beb41def0526efad21d6590e4af529b0ad5de949903e6467544a2546b785`
and the original Inkling 1M serving configuration. Restore the verified
base release explicitly.

```sh
bin/spark-llm start --profile inkling-2-mini --release bccc4ad67619f95b2983c292
```

The runtime declarations used in verification come from
`codex/code_mode.ex` and `codex/tools.ex` in the published
`backplane_agent_runtime` 1.10.100 package.
[Hex release](https://hex.pm/packages/backplane_agent_runtime/1.10.100)
