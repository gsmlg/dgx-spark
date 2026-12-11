FROM vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648

LABEL org.opencontainers.image.base.digest="sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648"

RUN --mount=type=bind,source=vllm.patch,target=/tmp/vllm.patch \
    patch --batch --forward --fuzz=0 -p1 \
      -d /usr/local/lib/python3.14/dist-packages < /tmp/vllm.patch
