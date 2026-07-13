# broker-retrieval-bench

Generates a synthetic brokerage information-system workspace for retrieval
benchmarks (V1: generation only).

## Install (dev)

    pip install -e ".[dev]"

## Generate the canonical workspace

    export OPENROUTER_API_KEY=...
    export BROKER_SEED_TEXT_MODEL=...
    broker-retrieval-bench seed         # refuses if a workspace exists
    broker-retrieval-bench seed --force # regenerates

Output lands in `synthetic_workspace/` and `manifests/`.
