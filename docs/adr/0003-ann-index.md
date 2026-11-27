# ADR-0003: Approximate nearest-neighbour index for serving

**Status:** Accepted
**Date:** 2026-11-27
**Deciders:** project owner

## Context

Serving requires maximum-inner-product search (MIPS) over N ad embeddings per request,
with p99 under a few milliseconds and the index rebuilt roughly hourly as ads launch and
pause. Because the towers output unit vectors, MIPS equals cosine search and all
standard indices apply without the MIPS→NN transforms.

## Decision

Use **FAISS** with `IndexFlatIP` as the exact reference and `IndexHNSWFlat` as the
production-shaped approximate index. Evaluate ANN recall against exact search and report
per-query latency so the accuracy cost of approximation is a number, not an assumption.

## Options considered

### Option A: Brute-force (`IndexFlatIP`)

| Dimension | Assessment |
|-----------|------------|
| Recall | 1.0 by definition |
| Latency | O(N·d); ~1 ms at N=10^4, tens of ms at N=10^6 |
| Build time | none |
| Memory | N·d·4 bytes |

### Option B: HNSW (`IndexHNSWFlat`, M=32, efSearch tuned)

| Dimension | Assessment |
|-----------|------------|
| Recall | 0.95–0.99 at K=100 with efSearch≈128 |
| Latency | sub-ms to ~2 ms up to N=10^7 |
| Build time | minutes at 10^6; parallel |
| Memory | ~1.5–2× flat (graph links) |

### Option C: IVF-PQ

| Dimension | Assessment |
|-----------|------------|
| Recall | 0.85–0.95; sensitive to nprobe and code size |
| Latency | very low |
| Build time | needs training on a sample |
| Memory | 8–32× smaller than flat |

### Option D: ScaNN / external vector DB

Rejected for this repo: adds a service dependency; same algorithms under the hood.

## Trade-off analysis

HNSW dominates on recall/latency until memory becomes the constraint, which at 10^7
ads × 64 dims × 4 bytes ≈ 2.5 GB does not happen on a serving node. IVF-PQ becomes
relevant at 10^8+ or on memory-constrained edge deployments. The flat index is kept in
the harness so ANN error is always measured against ground truth.

## Consequences

- `index.build_index(embeddings, kind="flat"|"hnsw")` and `index.ann_recall(approx, exact, k)` live in the library.
- The index file is versioned with the model hash; `Retriever.load` checks it.
- At demo scale (5k ads) every index is sub-millisecond; the measurement is for the pipeline, not the number.

## Action items

1. [x] Build flat and HNSW indices from exported ad embeddings
2. [x] Report recall@K vs exact and mean/p99 latency in the evaluation JSON
