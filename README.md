<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tusKANNy/tuskanny/main/imgs/tuskanny_logo_dark.svg" />
    <img width="480px" alt="tusKANNy" src="https://raw.githubusercontent.com/tusKANNy/tuskanny/main/imgs/tuskanny_logo.svg" />
  </picture>
</p>

<p align="center">
    <a href="https://pypi.org/project/tuskanny/"><img src="https://badgen.net/pypi/v/tuskanny" /></a>
    <a href="https://pepy.tech/projects/tuskanny"><img src="https://static.pepy.tech/badge/tuskanny" /></a>
    <a href="https://pepy.tech/projects/tuskanny"><img src="https://static.pepy.tech/badge/tuskanny/month" /></a>
    <a href="https://github.com/tusKANNy/tuskanny/stargazers"><img src="https://badgen.net/github/stars/tusKANNy/tuskanny" /></a>
    <a href="LICENSE"><img src="https://badgen.net/static/license/MIT/blue" /></a>
</p>

**State-of-the-art dense, sparse, and multi-vector retrieval in one place, from the tusKANNy team.**

Combine our indexes to build the best retrieval pipeline for your data, compare indexes and vector
representations, and explore their trade-offs. `tuskanny` brings together three Rust 🦀 libraries,
each with its own Python module and the same conventions:

| Module | Library | For |
|---|---|---|
| `tuskanny.kannolo` | [kANNolo](https://github.com/TusKANNy/kannolo) | dense, sparse and multi-vector data: HNSW, IVF and exact indexes, over `f32`, `f16`, Product Quantization, RaBitQ and compressed sparse vectors, with rescoring stages |
| `tuskanny.seismic` | [Seismic](https://github.com/tusKANNy/seismic) | state-of-the-art inverted indexes for learned sparse embeddings (e.g. SPLADE) |
| `tuskanny.tachiom` | [TACHIOM](https://github.com/TusKANNy/tachiom) | multi-vector, late-interaction embeddings (e.g. ColBERT), scored with MaxSim |

```bash
pip install tuskanny
```

## Quick Start

```python
from tuskanny import kannolo, seismic, tachiom

# Dense vectors: a kANNolo HNSW graph over f16 values.
index = kannolo.build(vectors, encoder=kannolo.Plain("f16"), index=kannolo.HNSW(m=32))
distances, ids = index.search(queries, k=10, ef_search=100)

# Learned sparse embeddings: Seismic, from a file or from memory.
index = seismic.build("documents.jsonl")
distances, ids = index.search(sparse_queries, k=10, query_cut=10, heap_factor=0.7)

# Multi-vector embeddings: TACHIOM, from one (n_tokens, dim) array per document.
index = tachiom.build(token_vectors)
distances, ids = index.search(query_tokens, k=10, k_centroids=20)

index.save("my.index")
index = tachiom.load("my.index")
```

The three libraries follow the same conventions:
- `build(data, ...)` takes the data in memory or as a path to a file (table below).
- `search(queries, k, ...)` takes one query or a batch, and returns `(distances, ids)` NumPy
  arrays of shape `(k,)` or `(n_queries, k)`. `ids` are the positions of the results in `data`,
  padded with `-1` (and distance `inf`) when fewer than `k` are found.
- `num_threads` sets the threads of a batch search: `0` (default) uses every core, `1` runs
  serially.
- `index.save(path)` writes an index, and `load(path)` reads it back.
- Each library's own options are keyword arguments of `build` and `search`.

| Data | In memory | From files |
|---|---|---|
| dense | `(n, dim)` array | `.npy` |
| sparse | scipy.sparse matrix, `(components, values, offsets)`, `{token: weight}` dicts (Seismic) | `.bin`; `.jsonl` / `.json` / `.tar.gz` (Seismic) |
| multi-vector | list of `(n_tokens, dim)` arrays, `(tokens, lengths)` | a directory with `vectors.npy` and `doclens.npy` |

## Combine indexes into a pipeline

The three libraries are compiled together, so any of their indexes can be the first stage of a
kANNolo index. kANNolo then rescores the first stage's candidates with any of its encoders, in any
representation.

```python
# A kANNolo two-stage index in one call: a 1-bit RaBitQ graph, rescored on f16 vectors.
index = kannolo.build(vectors, encoder=kannolo.RaBitQ(1), index=kannolo.HNSW(),
                      rerank=kannolo.Rerank(kannolo.Plain("f16")))
distances, ids = index.search(queries, k=10, k_candidates=100)

# Seismic's candidates, rescored on the exact sparse vectors.
first = seismic.build(documents)
index = kannolo.compose(first, kannolo.Rerank(kannolo.Plain("f16"), data=documents))
distances, ids = index.search(sparse_queries, k=10, k_candidates=100,
                              first_stage_params={"query_cut": 10, "heap_factor": 0.7})

# A sparse first stage, rescored with multi-vector MaxSim.
index = kannolo.compose(first, kannolo.Rerank(kannolo.Plain("f16"), data=token_vectors))
distances, ids = index.search(sparse_queries, k=10, rerank_queries=query_tokens, k_candidates=100)

# TACHIOM's candidates, rescored with exact MaxSim on f16 token vectors.
first = tachiom.build(token_vectors)
index = kannolo.compose(first, kannolo.Rerank(kannolo.Plain("f16"), data=token_vectors))

index.save("pipeline.index")       # kannolo.load reads it back, first stage included
```

The composed index shares the first stage with `first` and does not copy it. `first_stage_params`
takes the keyword arguments of the first stage's own `search`, with the same defaults. For Seismic
these are `query_cut`, `heap_factor`, `n_knn` and `first_sorted`; for TACHIOM they are
`k_centroids`, `k_docs_to_score`, `ef_search`, `alpha`, `beta` and `lambda_`.

## Compare indexes

Every index takes the same data and returns its results in the same form, so a comparison takes a
few lines. For example, Seismic and a kANNolo HNSW graph on the same sparse collection, against the
exact results of a kANNolo flat index:

```python
import time
import numpy as np

exact = kannolo.build(documents, encoder=kannolo.Plain("f32"), index=kannolo.Flat())
_, truth = exact.search(sparse_queries, k=10)

candidates = {
    "Seismic": (seismic.build(documents), {"query_cut": 10}),
    "kANNolo HNSW": (kannolo.build(documents, index=kannolo.HNSW()), {"ef_search": 100}),
}
for name, (index, params) in candidates.items():
    start = time.perf_counter()
    _, ids = index.search(sparse_queries, k=10, **params)
    qps = len(ids) / (time.perf_counter() - start)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])
    print(f"{name}: recall@10 {recall:.3f}, {qps:.0f} queries/s")
```

## Installing

```bash
pip install tuskanny
```

Prebuilt wheels exist for Python 3.10 to 3.14 on Linux (x86_64 and ARM64, glibc 2.28 or later) and
macOS (Intel and Apple silicon). The x86_64 wheels need a CPU with AVX2, FMA and F16C (Intel
Haswell, AMD Zen and later). On other platforms `pip` builds from source, which needs a nightly
Rust toolchain.

## Building from source

A build from source compiles for the CPU of the machine that builds it, which can be faster than
the wheels:

```bash
git clone https://github.com/tusKANNy/tuskanny.git && cd tuskanny
pip install maturin
maturin develop --release
pytest tests
```

`.cargo/config.toml` sets `-C target-cpu=native` for every build in this directory, including
`pip install` from the source distribution. The result runs only on CPUs with the same extensions.
To build for other machines, set `RUSTFLAGS`, which replaces it. A build for the oldest x86_64 CPUs
(no AVX2, FMA or F16C) is much slower than one with these extensions: on a Broadwell Xeon it
searched about 30 times slower on f16 vectors and 4-bit RaBitQ codes, and 4 times slower with
Seismic (single thread).

### How the package is built

`Cargo.toml` pins each library to a release tag; all the tags use the same Vectorium, the storage
and distance library the three share. The libraries' Python layers are copied into
`python/tuskanny` and committed. `scripts/sync_python.sh` copies them from the pinned tags (or from
local checkouts given by `path`); run it after changing a dependency. CI checks that the copies are
up to date.

## Bibliography

If you use tuskanny, please cite the papers of the libraries you use. Their BibTeX entries are in
the READMEs of [kANNolo](https://github.com/TusKANNy/kannolo#bibliography),
[Seismic](https://github.com/tusKANNy/seismic#bibliography) and
[TACHIOM](https://github.com/TusKANNy/tachiom#bibliography).

kANNolo and Vectorium:

1. Leonardo Delfino, Domenico Erriquez, Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*kANNolo: Sweet and Smooth Approximate k-Nearest Neighbors Search*." ECIR. 2025. [ArXiv](https://arxiv.org/abs/2501.06121).
2. Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Multivector Reranking in the Era of Strong First-Stage Retrievers*." ECIR. 2026. [ArXiv](https://arxiv.org/abs/2601.05200).
3. Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Two Indexes, One Foundation: kANNolo and Seismic for Efficient Learned Sparse Retrieval at SISAP 2026*." SISAP. 2026. [PDF](https://tuskanny.com/papers/kANNolo-Seismic-SISAP2026.pdf).
4. Francesco Benocci, Leonard Dahlmann, Francesco Gargiulo, Tobias Heuer, Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Lossless Compression of Proximity Graph Indexes for Efficient Approximate Nearest Neighbors Search*." ACM CIKM. 2026. [ArXiv](https://arxiv.org/abs/2610.37176).
5. Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Modular and Efficient Approximate Nearest Neighbors Search with Vectorium and kANNolo*." Submitted to Elsevier Information Systems. 2026. [ArXiv](https://arxiv.org/abs/2611.03927).

Seismic:

6. Sebastian Bruch, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations*." ACM SIGIR. 2024. [ArXiv](https://arxiv.org/abs/2404.18812).
7. Sebastian Bruch, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Pairing Clustered Inverted Indexes with κ-NN Graphs for Fast Approximate Retrieval over Learned Sparse Representations*." ACM CIKM. 2024. [ArXiv](https://arxiv.org/abs/2408.04443).
8. Sebastian Bruch, Franco Maria Nardini, Cosimo Rulli, Rossano Venturini, and Leonardo Venuta. "*Investigating the Scalability of Approximate Sparse Retrieval Algorithms to Massive Datasets*." ECIR. 2025. [ArXiv](https://arxiv.org/abs/2501.11628).
9. Sebastian Bruch, Martino Fontana, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Forward Index Compression for Learned Sparse Retrieval*." ECIR. 2026. [ArXiv](https://arxiv.org/abs/2602.05445).
10. Sebastian Bruch, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Efficient Sketching and Nearest Neighbor Search Algorithms for Sparse Vector Sets*." IEEE TPAMI. 2026. (To Appear). [ArXiv](https://arxiv.org/abs/2509.24815).
11. Franco Maria Nardini, Luca Rizzo, Cosimo Rulli, and Rossano Venturini. "*Compact and Efficient Indexes for Learned Sparse Retrieval*." IEEE ICDE. 2027. (To Appear). [ArXiv](https://arxiv.org/abs/2610.12300).

TACHIOM:

12. Silvio Martinico, Franco Maria Nardini, Cosimo Rulli, and Rossano Venturini. "*Efficient Multivector Retrieval with Token-Aware Clustering and Hierarchical Indexing*." ACM SIGIR. 2026. [ArXiv](https://arxiv.org/abs/2604.28142).

## Citation License

The source code in this repository is subject to the following citation license: **By downloading and using this software, you agree to cite the papers listed in the Bibliography section above in any kind of material you produce where it was used to conduct a search or experimentation, whether it be a research paper, dissertation, article, poster, presentation, or documentation. By using this software, you have agreed to the citation license**.

## License

MIT, see [LICENSE](LICENSE).
