"""
Regression tests for the orphan DETECTION's liveness rules.

THE BUG THIS GUARDS
-------------------
The orphan purge deletes user-state rows whose photo is gone from
disk: favourites, dislikes and album memberships. It decides liveness
by asking the FILESYSTEM whether the file is still there.

That is the right question — but the answer has to be interpreted
carefully. A photo deleted from the NAS is one missing file. A root
where EVERY photo is missing at once is not a deleted corpus; it is a
root the app cannot read.

The failure that actually happened: the host rebooted, Docker started
the container in the same second, before the NFS mount was up, and the
container's bind resolved to an empty LOCAL directory instead of the
NAS. Every photo under the root looked deleted at once, and the purge
removed the user's entire curation — 517 memberships, all the
favourites — with no error anywhere.

THE STOP
--------
A root whose recorded photos are ALL gone from disk is only believed
when the COLLECTION agrees the corpus under that root is gone too.
Qdrant holds the points the indexer wrote from real files, so a
non-zero count for that root means the photos exist and the disk is
the thing that cannot see them. The rows under that root are kept.

Note the direction of the fix: this is the DETECTION half. The
periodic tick detects and reports; it never deletes. The delete half
is the operator-confirmed POST /api/admin/orphans/purge.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from search.index_db import IndexDB


class FakeQdrant:
    """A Qdrant stand-in.

    `count_filtered` is what the purge's collection cross-check uses:
    it asks how many points the collection holds for a root. The
    tests set `points_under_root` to model the collection's view —
    a non-zero value is what proves the disk is lying.
    """

    def __init__(self) -> None:
        self.collection = "images"
        self.collection_size = 1000
        # How many points the collection holds for the root being
        # checked. 0 means "the collection agrees the corpus is gone".
        self.points_under_root = 0

    def count_points(self, exact: bool = True) -> int:
        return self.collection_size

    def count_filtered(self, path_filter) -> int:
        return self.points_under_root

    def retrieve_batch(self, point_ids: list[str]):
        return []

    def retrieve(self, point_id: str):
        return None


@pytest.fixture
def photos_root(tmp_path) -> Path:
    root = tmp_path / "photos"
    root.mkdir()
    return root


@pytest.fixture
def db(tmp_path, photos_root) -> IndexDB:
    return IndexDB(
        db_path=str(tmp_path / "index.db"),
        qdrant_client=FakeQdrant(),
        photos_root=str(photos_root),
    )


def _favorite(db: IndexDB, point_id: str, path: str) -> None:
    """Add a favourite the way the app does: record the path, then the
    row. The path is what the purge checks for liveness."""
    db.record_photo_path(point_id, path)
    db._conn.execute(
        "INSERT INTO favorites (id, favorited_at) VALUES (?, ?)",
        (point_id, "2026-01-01T00:00:00Z"),
    )
    db._conn.commit()


def _count(db: IndexDB, table: str, column: str = "id") -> int:
    return db._conn.execute(
        f"SELECT COUNT(*) AS c FROM {table} WHERE {column} != ''",  # noqa: S608
    ).fetchone()["c"]


def _make_photo(photos_root: Path, name: str) -> str:
    p = photos_root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return str(p)


# ---------------------------------------------------------------------------
# 1. The empty-root stop
# ---------------------------------------------------------------------------


def test_an_empty_root_does_not_report_the_rows_under_it_as_orphans(
    tmp_path, db, photos_root
):
    """A root with no entries at all is unreadable, not emptied.

    This is the stale-bind case exactly: the container's bind resolved
    to an empty local directory, so the root is a perfectly valid
    directory that contains nothing — while the collection still holds
    the photos.
    """
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    db.photos_root = str(empty_root)
    db.photos_roots = (str(empty_root),)
    db.qdrant_client.points_under_root = 500

    _favorite(db, "fav-1", str(empty_root / "gone.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert orphans == [], (
        "an empty root must not be treated as a deleted corpus"
    )


def test_a_non_empty_root_still_purges_a_genuinely_deleted_photo(
    db, photos_root
):
    """The normal case still works: one missing file under a healthy root
    is a deleted photo, and its favourite goes with it."""
    alive = _make_photo(photos_root, "alive.jpg")
    db.qdrant_client.points_under_root = 0  # the collection agrees
    _favorite(db, "fav-alive", alive)
    _favorite(db, "fav-gone", str(photos_root / "gone.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert orphans == ["fav-gone"]
    assert sorted(db.list_favorite_ids()) == ["fav-alive", "fav-gone"]


# ---------------------------------------------------------------------------
# 2. The unreadable-root stop
# ---------------------------------------------------------------------------


def test_a_root_that_lost_every_photo_is_unreadable_not_emptied(
    db, photos_root
):
    """Every recorded photo under a root missing at once = broken mount.

    The root here is NON-empty (so the empty-root check does not fire)
    but holds none of the photos the DB knows about — which is what a
    bind that resolves to the wrong filesystem looks like.

    The collection still holds points for the root, which is what
    proves the disk is the thing that cannot see them.
    """
    (photos_root / "decoy.txt").write_bytes(b"x")
    db.qdrant_client.points_under_root = 900
    _favorite(db, "fav-1", str(photos_root / "a.jpg"))
    _favorite(db, "fav-2", str(photos_root / "b.jpg"))
    _favorite(db, "fav-3", str(photos_root / "c.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert orphans == [], (
        "losing every photo under a root at once is a broken mount, "
        "not a deleted corpus"
    )


def test_a_genuinely_emptied_root_is_still_reported_as_orphaned(
    db, photos_root
):
    """The cross-check must not disable the detection.

    The user deleted every photo under the root AND the indexer
    pruned the points, so the collection holds nothing for it. That is
    a real deletion, so the rows ARE orphans — and the operator
    decides what to do with them.
    """
    (photos_root / "decoy.txt").write_bytes(b"x")
    db.qdrant_client.points_under_root = 0  # the collection agrees
    _favorite(db, "fav-1", str(photos_root / "a.jpg"))
    _favorite(db, "fav-2", str(photos_root / "b.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert sorted(orphans) == ["fav-1", "fav-2"]


def test_a_root_that_lost_SOME_photos_still_purges_those(db, photos_root):
    """The stop is per-root AND requires ALL of the root to be gone.

    One deleted photo under a healthy root is a deletion. Two of three
    is still a deletion — the root is demonstrably readable.
    """
    alive = _make_photo(photos_root, "alive.jpg")
    db.qdrant_client.points_under_root = 0  # the collection agrees
    _favorite(db, "fav-alive", alive)
    _favorite(db, "fav-gone-1", str(photos_root / "gone1.jpg"))
    _favorite(db, "fav-gone-2", str(photos_root / "gone2.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert sorted(orphans) == ["fav-gone-1", "fav-gone-2"]
    assert db.list_favorite_ids() == ["fav-alive", "fav-gone-1", "fav-gone-2"]


def test_album_memberships_survive_an_unreadable_root(db, photos_root):
    """The membership table is what lost the user's curation, so it is
    the case that matters most."""
    (photos_root / "decoy.txt").write_bytes(b"x")
    db.qdrant_client.points_under_root = 900
    album_id = db.create_album("Gorgeous")
    db.add_album_member(album_id, "fav-1")
    db.add_album_member(album_id, "fav-2")
    _favorite(db, "fav-1", str(photos_root / "a.jpg"))
    _favorite(db, "fav-2", str(photos_root / "b.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert orphans == []
    assert len(db.list_album_member_ids(album_id)) == 2


def test_a_healthy_root_purges_the_memberships_it_should(db, photos_root):
    """And the normal case still deletes a membership whose photo is
    gone, so the stop does not disable the feature."""
    alive = _make_photo(photos_root, "alive.jpg")
    db.qdrant_client.points_under_root = 0  # the collection agrees
    album_id = db.create_album("Gorgeous")
    db.add_album_member(album_id, "fav-alive")
    db.add_album_member(album_id, "fav-gone")
    _favorite(db, "fav-alive", alive)
    _favorite(db, "fav-gone", str(photos_root / "gone.jpg"))

    orphans = db.find_orphaned_user_ids()

    assert orphans == ["fav-gone"]
    assert sorted(db.list_album_member_ids(album_id)) == ["fav-alive", "fav-gone"]


# ---------------------------------------------------------------------------
# 3. The periodic tick DETECTS; it never DELETES
# ---------------------------------------------------------------------------


def test_the_periodic_tick_does_not_delete_user_state(db, photos_root):
    """The automatic path must never delete the user's curation.

    This is the fix for what actually happened: the 6-hourly tick ran
    the full purge, the container's NAS bind was stale, so every photo
    looked deleted, and 517 album memberships plus every favourite and
    dislike were wiped in one transaction — with no operator involved
    and nothing in the review panel to show for it.

    The tick now DETECTS and records. The delete half is the
    operator-confirmed POST /api/admin/orphans/purge.
    """
    alive = _make_photo(photos_root, "alive.jpg")
    _favorite(db, "fav-alive", alive)
    _favorite(db, "fav-gone", str(photos_root / "gone.jpg"))
    db.qdrant_client.points_under_root = 0

    # Force the tick to be due.
    db._last_refresh = 0.0
    ran = db.maybe_refresh()

    assert ran is True, "the tick should have run"
    # The detection found it ...
    assert db.last_detected_orphans() == ["fav-gone"]
    # ... but the row is still there.
    assert _count(db, "favorites") == 2
    assert sorted(db.list_favorite_ids()) == ["fav-alive", "fav-gone"]


def test_the_periodic_tick_does_not_delete_when_the_mount_is_broken(
    db, photos_root
):
    """The broken-mount case: the tick must not delete anything.

    The disk says every photo under the root is gone; the collection
    says the corpus is still there. That is a filesystem the app
    cannot read, and the tick's job is to REPORT it, not to act on it.
    """
    (photos_root / "decoy.txt").write_bytes(b"x")
    db.qdrant_client.points_under_root = 900
    _favorite(db, "fav-1", str(photos_root / "a.jpg"))
    _favorite(db, "fav-2", str(photos_root / "b.jpg"))

    db._last_refresh = 0.0
    db.maybe_refresh()

    assert _count(db, "favorites") == 2, (
        "the periodic tick must never delete user state"
    )


def test_the_confirmed_purge_still_deletes(db, photos_root):
    """The operator-confirmed delete half still works.

    The detection is only half the change: the confirmed purge must
    still remove the rows the operator asked it to remove.
    """
    alive = _make_photo(photos_root, "alive.jpg")
    _favorite(db, "fav-alive", alive)
    _favorite(db, "fav-gone", str(photos_root / "gone.jpg"))
    db.qdrant_client.points_under_root = 0

    purged = db.purge_orphaned_user_data()

    assert purged["favorites"] == 1
    assert db.list_favorite_ids() == ["fav-alive"]
