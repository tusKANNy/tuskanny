"""Seismic and TACHIOM indexes as first stages of kANNolo indexes (`kannolo.compose`)."""

import gc
import os
import struct
import tempfile

import numpy as np
import pytest

from tuskanny import kannolo, seismic, tachiom

# --------------------------------------------------------------------------- data


def random_sparse(n, dim, nnz, seed):
    """CSR `(components, values, offsets)` with sorted components, and the dense matrix."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n, dim), dtype=np.float32)
    comps, vals, offs = [], [], [0]
    for i in range(n):
        c = np.sort(rng.choice(dim, size=nnz, replace=False))
        v = rng.random(nnz, dtype=np.float32) + 0.05
        dense[i, c] = v
        comps.append(c)
        vals.append(v)
        offs.append(offs[-1] + nnz)
    csr = (np.concatenate(comps).astype(np.int64), np.concatenate(vals), np.array(offs, dtype=np.int64))
    return csr, dense


def write_seismic(path, csr):
    comps, vals, offs = csr
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(offs) - 1))
        for s, e in zip(offs[:-1], offs[1:]):
            f.write(struct.pack("<I", e - s))
            f.write(comps[s:e].astype("<u4").tobytes())
            f.write(vals[s:e].astype("<f4").tobytes())


DIM = 1000
DOCS, DOCS_DENSE = random_sparse(2000, DIM, 30, seed=0)
QUERIES, QUERIES_DENSE = random_sparse(50, DIM, 20, seed=1)
SEISMIC_PARAMS = {"query_cut": 20, "heap_factor": 0.9}


def exact_topk(scores, k):
    return np.argsort(-scores, axis=1)[:, :k]


def recall(ids, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(ids, truth)])


def assert_exact_rerank_scores(dist, ids, exact_scores):
    """A Plain("f32") rescoring stage scores each returned id exactly."""
    for q in range(ids.shape[0]):
        found = ids[q] >= 0
        np.testing.assert_allclose(dist[q, found], exact_scores[q, ids[q, found]], rtol=1e-5)


# --------------------------------------------------------------------------- Seismic


@pytest.fixture(scope="module")
def seismic_raw():
    """Built from a .bin file: a seismic.Index wrapping SeismicIndexRaw."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "docs.bin")
        write_seismic(path, DOCS)
        return seismic.build(path, n_postings=400)


@pytest.fixture(scope="module")
def seismic_index():
    """Built in memory: a seismic.Index wrapping SeismicIndex."""
    return seismic.build(DOCS, n_postings=400)


@pytest.mark.parametrize("which", ["file", "memory", "native class"])
def test_seismic_first_stage_reranked_by_kannolo(which, seismic_raw, seismic_index):
    first = {"file": seismic_raw, "memory": seismic_index, "native class": seismic_raw.native}[which]
    index = kannolo.compose(first, kannolo.Rerank(kannolo.Plain("f32"), data=DOCS))
    assert isinstance(index.spec.index, kannolo.External)
    assert index.spec.index.name == "seismic"
    assert len(index) == len(DOCS[2]) - 1

    dist, ids = index.search(QUERIES, k=10, first_stage_params=SEISMIC_PARAMS, k_candidates=100)
    exact = QUERIES_DENSE @ DOCS_DENSE.T
    assert_exact_rerank_scores(dist, ids, exact)
    assert recall(ids, exact_topk(exact, 10)) > 0.9


def test_seismic_first_stage_matches_seismic_search(seismic_raw):
    """As a single-stage kANNolo index, Seismic returns what its own search returns."""
    from tuskanny import _tuskanny

    single = kannolo.Index(_tuskanny._first_stage(seismic_raw.native))
    dist, ids = single.search(QUERIES, k=10, first_stage_params=SEISMIC_PARAMS, num_threads=1)
    own_dist, own_ids = seismic_raw.search(QUERIES, k=10, num_threads=1, **SEISMIC_PARAMS)
    np.testing.assert_array_equal(ids, own_ids)
    np.testing.assert_array_equal(dist, own_dist)


def test_seismic_composed_index_save_load(seismic_raw):
    index = kannolo.compose(seismic_raw, kannolo.Rerank(kannolo.Plain("f16"), data=DOCS))
    before = index.search(QUERIES, k=10, first_stage_params=SEISMIC_PARAMS)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "composed.index")
        index.save(path)
        loaded = kannolo.load(path)
    assert loaded.spec == index.spec
    after = loaded.search(QUERIES, k=10, first_stage_params=SEISMIC_PARAMS)
    np.testing.assert_array_equal(before[1], after[1])
    np.testing.assert_array_equal(before[0], after[0])


def test_seismic_first_stage_is_shared_not_copied():
    raw = seismic.build(DOCS, n_postings=400)
    index = kannolo.compose(raw, kannolo.Rerank(kannolo.Plain("f32"), data=DOCS))
    with pytest.raises(RuntimeError, match="shared"):
        raw.build_knn(5)
    del index
    gc.collect()
    raw.build_knn(5)  # no longer shared
    assert raw.knn_len == 5


def test_seismic_first_stage_arguments(seismic_raw):
    index = kannolo.compose(seismic_raw, kannolo.Rerank(kannolo.Plain("f32"), data=DOCS))
    with pytest.raises(ValueError, match="ef_search applies to kANNolo first stages"):
        index.search(QUERIES, k=10, ef_search=50)
    with pytest.raises(ValueError, match="no search parameter .nprobe."):
        index.search(QUERIES, k=10, first_stage_params={"nprobe": 4})
    # Defaults apply when first_stage_params is omitted.
    index.search(QUERIES, k=10)
    # A kANNolo first stage rejects first_stage_params.
    own = kannolo.build(DOCS, encoder=kannolo.Plain("f32"), index=kannolo.Flat())
    with pytest.raises(ValueError, match="first_stage_params applies to external first stages"):
        own.search(QUERIES, k=10, first_stage_params={"query_cut": 5})


def test_external_first_stage_rejects_residual_and_build(seismic_raw):
    with pytest.raises(ValueError, match="residual rescoring needs a kANNolo first stage"):
        kannolo.compose(seismic_raw, kannolo.Rerank(kannolo.Plain("f32"), data=DOCS, residual=True))
    with pytest.raises(TypeError, match="kannolo.build builds kANNolo first stages"):
        kannolo.build(DOCS, index=kannolo.External("seismic"))
    with pytest.raises(TypeError, match="registered external first stage"):
        kannolo.compose(object(), kannolo.Rerank(kannolo.Plain("f32"), data=DOCS))


# --------------------------------------------------------------------------- TACHIOM

TOKEN_DIM = 64
TOKENS_PER_DOC = 8


def random_multivec(n, tokens, dim, seed):
    rng = np.random.default_rng(seed)
    docs = rng.standard_normal((n, tokens, dim)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=2, keepdims=True)
    return docs


MV_DOCS = random_multivec(600, TOKENS_PER_DOC, TOKEN_DIM, seed=2)
MV_QUERIES = random_multivec(20, 4, TOKEN_DIM, seed=3)


def maxsim(queries, docs):
    """Exact MaxSim of every query against every document: (n_queries, n_docs)."""
    sims = np.einsum("qtd,nsd->qnts", queries, docs)
    return sims.max(axis=3).sum(axis=2)


@pytest.fixture(scope="module")
def tachiom_index():
    return tachiom.build(list(MV_DOCS), total_centroids=64, kmeans_seed=7, pq_seed=7)


TACHIOM_PARAMS = {"k_centroids": 16, "k_docs_to_score": 200, "alpha": None}


def test_tachiom_first_stage_reranked_by_kannolo(tachiom_index):
    index = kannolo.compose(tachiom_index, kannolo.Rerank(kannolo.Plain("f32"), data=list(MV_DOCS)))
    assert index.spec.index.name == "tachiom"
    assert len(index) == len(MV_DOCS)

    # Random tokens have no cluster structure, so probe every centroid and score every document.
    # The first stage then ranks by its PQ estimate alone. Exact rescoring must recover the true
    # top 10 from its top 100.
    exhaustive = {"k_centroids": 64, "k_docs_to_score": len(MV_DOCS), "alpha": None}
    dist, ids = index.search(list(MV_QUERIES), k=10, first_stage_params=exhaustive, k_candidates=100)
    exact = maxsim(MV_QUERIES, MV_DOCS)
    assert_exact_rerank_scores(dist, ids, exact)
    assert recall(ids, exact_topk(exact, 10)) > 0.9


def test_tachiom_first_stage_matches_tachiom_search(tachiom_index):
    from tuskanny import _tuskanny

    single = kannolo.Index(_tuskanny._first_stage(tachiom_index.native))
    dist, ids = single.search(list(MV_QUERIES), k=10, first_stage_params=TACHIOM_PARAMS, num_threads=1)
    own_dist, own_ids = tachiom_index.search(list(MV_QUERIES), k=10, num_threads=1, **TACHIOM_PARAMS)
    np.testing.assert_array_equal(ids, own_ids)
    np.testing.assert_array_equal(dist, own_dist)


def test_tachiom_composed_index_save_load(tachiom_index):
    index = kannolo.compose(tachiom_index, kannolo.Rerank(kannolo.Plain("f16"), data=list(MV_DOCS)))
    before = index.search(list(MV_QUERIES), k=10, first_stage_params=TACHIOM_PARAMS)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "composed.index")
        index.save(path)
        loaded = kannolo.load(path)
    assert loaded.spec == index.spec
    after = loaded.search(list(MV_QUERIES), k=10, first_stage_params=TACHIOM_PARAMS)
    np.testing.assert_array_equal(before[1], after[1])
    np.testing.assert_array_equal(before[0], after[0])


def test_tachiom_first_stage_arguments(tachiom_index):
    index = kannolo.compose(tachiom_index, kannolo.Rerank(kannolo.Plain("f32"), data=list(MV_DOCS)))
    with pytest.raises(ValueError, match="unknown field .query_cut."):
        index.search(list(MV_QUERIES), k=10, first_stage_params={"query_cut": 4})
    index.search(list(MV_QUERIES), k=10)  # TACHIOM's own defaults


# --------------------------------------------------------------------------- shared conventions


def test_the_three_libraries_share_conventions(seismic_index, tachiom_index):
    """build/search/save/load, single and batch queries, and the shape, dtype and padding of
    results are the same in the three libraries."""
    kannolo_index = kannolo.build(DOCS, encoder=kannolo.Plain("f32"), index=kannolo.Flat())
    comps, vals, offs = QUERIES
    cases = [
        (kannolo, kannolo_index, QUERIES, (comps[: offs[1]], vals[: offs[1]]), {}),
        (seismic, seismic_index, QUERIES, (comps[: offs[1]], vals[: offs[1]]), {}),
        (tachiom, tachiom_index, list(MV_QUERIES), MV_QUERIES[0], {"alpha": None}),
    ]
    for lib, index, batch, one, params in cases:
        n = len(index)
        dist, ids = index.search(batch, k=n + 3, **params)
        assert dist.dtype == np.float32 and ids.dtype == np.int64, lib.__name__
        assert dist.ndim == ids.ndim == 2 and dist.shape[1] == n + 3, lib.__name__
        # Fewer than k results: padded with id -1 and distance inf.
        assert np.all(ids[:, -3:] == -1) and np.all(np.isinf(dist[:, -3:])), lib.__name__
        d1, i1 = index.search(one, k=5, **params)
        assert d1.shape == i1.shape == (5,), lib.__name__
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index")
            index.save(path)
            loaded = lib.load(path)
        np.testing.assert_array_equal(loaded.search(one, k=5, **params)[1], i1, err_msg=lib.__name__)
        assert len(loaded) == n and loaded.dim == index.dim, lib.__name__


def test_serial_and_parallel_search_agree(seismic_index, tachiom_index):
    """num_threads=1 (serial), 0 (every core) and n (a pool of n threads) return the same results,
    for each library and for a composed index, whose two stages both run on num_threads."""
    kannolo_index = kannolo.build(DOCS, encoder=kannolo.Plain("f32"), index=kannolo.HNSW(m=16))
    composed = kannolo.compose(seismic_index, kannolo.Rerank(kannolo.Plain("f32"), data=DOCS))
    cases = [
        ("kannolo", kannolo_index, QUERIES, {}),
        ("seismic", seismic_index, QUERIES, {}),
        ("tachiom", tachiom_index, list(MV_QUERIES), {"alpha": None}),
        ("composed", composed, QUERIES, {"first_stage_params": SEISMIC_PARAMS, "k_candidates": 50}),
    ]
    for name, index, queries, params in cases:
        serial = index.search(queries, k=10, num_threads=1, **params)
        for threads in (0, 3):
            parallel = index.search(queries, k=10, num_threads=threads, **params)
            np.testing.assert_array_equal(parallel[1], serial[1], err_msg=f"{name}, num_threads={threads}")
            np.testing.assert_array_equal(parallel[0], serial[0], err_msg=f"{name}, num_threads={threads}")
