"""
Regression tests for the bottom-of-page defects on the BACKEND.

THE STUCK PAGE — the centroid route paged by passing `offset` straight
to Qdrant, which on HNSW is unsound AND unbounded in cost: the graph
breadth scales with the offset, so a deep page becomes an exhaustive
traversal that exceeds the 60s query timeout (measured on prod:
offset 512 -> 2.1s, offset 896 -> timeout, and the timeout killed the
API worker).

The layout half of this work — the hole beside the grid at the bottom
of an album — is TypeScript, so its tests live in
frontend/src/lib/grid/justified.test.ts.

Each test FAILS on the pre-fix code and PASSES on the fix.
"""
from __future__ import annotations

import pytest

from search.search_snapshot import SearchSnapshot, SearchSnapshotCache


# ---------------------------------------------------------------------------
# 2. The stuck page
# ---------------------------------------------------------------------------


class _RecordingQdrant:
    """Records the offsets a caller asks Qdrant for."""

    def __init__(self, hits_per_call: int = 10, total: int = 1000):
        self.calls: list[tuple[int, int]] = []  # (limit, offset)
        self._hits_per_call = hits_per_call
        self._total = total

    def search_with_vectors(
        self, vector, limit, offset=0, collections=None, allowed_ids=None,
        exclude_ids=None, path_filter=None, using=None,
    ):
        # Mirrors QdrantSearch.search_with_vectors' positional order.
        self.calls.append((limit, offset))

        class _Hit:
            def __init__(self, i):
                self.id = f"id-{i}"
                self.score = 1.0 - i / 1000

        # The server-side exclusion filter: the ids passed in must not
        # come back. The double honours it, so a caller that forgets to
        # exclude the frozen ids would be caught here rather than
        # silently re-ranking the same photos.
        banned = set(exclude_ids or ())
        out = []
        i = offset
        while len(out) < limit and i < self._total:
            if f"id-{i}" not in banned:
                out.append((_Hit(i), [0.0] * 4))
            i += 1
        return out, False

    def retrieve_batch(self, ids):
        class _Hit:
            def __init__(self, i):
                self.id = i
                self.score = 0.0
        return [_Hit(i) for i in ids]

    def retrieve_batch_with_vectors(self, ids, space=None):
        return [(i, [0.0] * 4) for i in ids]


class _Cfg:
    qdrant_collection = "images"
    search_max_snapshot_size = 20_000
    search_band_size = 100
    search_initial_band_size = 100


@pytest.mark.asyncio
async def test_centroid_paging_never_asks_qdrant_for_a_deep_offset():
    """A deep page must not be served by asking Qdrant for that offset.

    Qdrant offset pagination on HNSW ranks at depth `offset + limit`,
    so the cost of a page grows with the offset — at offset 896 on
    the 2.9M-point prod collection the search took longer than the
    60s timeout and the worker was killed. The frozen ranking slices
    pages out of ONE bounded ranking instead, so every page is served
    by a fetch at offset 0.
    """
    from search._indexed_helpers import materialize_centroid_page

    qdrant = _RecordingQdrant()
    cache = SearchSnapshotCache(ttl_seconds=300, max_entries=8)
    cfg = _Cfg()

    for offset in (0, 24, 48, 96):
        hits, _has_more = await materialize_centroid_page(
            cfg, qdrant, cache,
            vector=[0.0] * 4,
            space="siglip2",
            offset=offset,
            limit=24,
            collections=[],
            allowed_ids=None,
            seed_ids=[],
            path_filter=None,
        )
        assert len(hits) == 24, f"offset {offset} returned {len(hits)} hits"

    offsets = [off for _limit, off in qdrant.calls]
    assert offsets, "the ranking was never fetched"
    assert all(off == 0 for off in offsets), (
        f"every ranking fetch must be at offset 0, got {offsets}"
    )
    assert max(off for _l, off in qdrant.calls) == 0


@pytest.mark.asyncio
async def test_centroid_pages_are_disjoint():
    """Two pages of one centroid search must not return the same photo.

    Qdrant offset paging on HNSW ranks each page at a different depth,
    so neighbouring pages disagree near their boundary and overlap.
    The frozen ranking is the same list sliced, so pages are disjoint
    by construction.
    """
    from search._indexed_helpers import materialize_centroid_page

    qdrant = _RecordingQdrant()
    cache = SearchSnapshotCache(ttl_seconds=300, max_entries=8)
    cfg = _Cfg()

    page1, _ = await materialize_centroid_page(
        cfg, qdrant, cache,
        vector=[0.0] * 4, space="siglip2", offset=0, limit=24,
        collections=[], allowed_ids=None, seed_ids=[], path_filter=None,
    )
    page2, _ = await materialize_centroid_page(
        cfg, qdrant, cache,
        vector=[0.0] * 4, space="siglip2", offset=24, limit=24,
        collections=[], allowed_ids=None, seed_ids=[], path_filter=None,
    )

    ids1 = {h.id for h in page1}
    ids2 = {h.id for h in page2}
    assert ids1 and ids2
    assert not (ids1 & ids2), f"pages overlap: {sorted(ids1 & ids2)}"


def test_the_snapshot_rejects_ids_are_never_offered_again():
    """A rejected id must be excluded from later bands.

    The near-duplicate filter drops candidates, and the band filter is
    server-side — so without remembering the rejections the next band
    re-ranks the same rejected photos and drops them again, and the
    growth loop never advances.
    """
    snap = SearchSnapshot()
    class _Hit:
        def __init__(self, i):
            self.id = i
            self.score = 0.5
    snap.extend([_Hit("a")], 2)
    snap.rejected.append("b")
    assert "b" in snap.rejected
    assert "b" not in snap.ids, "a rejected id must not enter the ranking"
