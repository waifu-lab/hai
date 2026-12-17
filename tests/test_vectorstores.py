import asyncio

import pytest


@pytest.fixture(params=["qdrant", "sqlitevec"])
def store(request):
    if request.param == "qdrant":
        pytest.importorskip("qdrant_client")
        from hai.vectorstores.qdrant import QdrantStore

        instance = QdrantStore(location=":memory:")
    else:
        pytest.importorskip("sqlite_vec")
        from hai.vectorstores.sqlitevec import SqliteVecStore

        instance = SqliteVecStore(path=":memory:")

    asyncio.run(
        instance.write(
            [
                {"id": "a", "embedding": [1.0, 0.0], "scope": "personal", "group": 1},
                {"id": "b", "embedding": [0.9, 0.1], "scope": "personal", "group": 1},
                {"id": "c", "embedding": [0.8, 0.2], "scope": "personal", "group": 2},
                {"id": "d", "embedding": [0.6, 0.4], "scope": "shared", "group": 1},
            ]
        )
    )
    yield instance
    asyncio.run(instance.close())


def test_query_where_filters_before_top_k(store):
    vector = [1.0, 0.0]
    results = asyncio.run(store.query(vector, top_k=1, where={"scope": "shared"}))
    assert [row["id"] for row in results] == ["d"]
    results = asyncio.run(store.query(vector, where={"scope": "personal", "group": 1}))
    assert [row["id"] for row in results] == ["a", "b"]
    assert asyncio.run(store.query(vector, where={"scope": "missing"})) == []


def test_delete_where_removes_only_matching_records_and_vectors(store):
    asyncio.run(store.delete_where({"scope": "personal", "group": 1}))
    assert asyncio.run(store.get("a")) is None
    assert asyncio.run(store.get("b")) is None
    results = asyncio.run(store.query([1.0, 0.0], top_k=2))
    assert [row["id"] for row in results] == ["c", "d"]


def test_empty_where_matches_all_records(store):
    assert len(asyncio.run(store.query([1.0, 0.0], where={}))) == 4
    asyncio.run(store.delete_where({}))
    assert asyncio.run(store.get_collection_info())["points_count"] == 0
