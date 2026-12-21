import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app


pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest_asyncio.fixture(loop_scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client


async def test_create_document(client):
    response = await client.post(
        "/documents/",
        json={
            "title": "RAG Architecture",
            "description": "Introduction to RAG",
            "author_id": 42,
        },
    )

    assert response.status_code == 201

    data = response.json()
    assert data["title"] == "RAG Architecture"
    assert data["description"] == "Introduction to RAG"
    assert "id" in data


async def test_patch_updates_title_and_preserves_description(client):
    create_response = await client.post(
        "/documents/",
        json={
            "title": "RAG Architecture",
            "description": "Initial description",
            "author_id": 42,
        },
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    response = await client.patch(
        f"/documents/{document_id}",
        json={"title": "Updated RAG Architecture"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "Updated RAG Architecture"
    assert data["description"] == "Initial description"


async def test_patch_can_clear_description(client):
    create_response = await client.post(
        "/documents/",
        json={
            "title": "RAG Architecture",
            "description": "Initial description",
        },
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    response = await client.patch(
        f"/documents/{document_id}",
        json={"description": None},
    )

    assert response.status_code == 200
    assert response.json()["description"] is None


async def test_patch_rejects_null_title(client):
    create_response = await client.post(
        "/documents/",
        json={"title": "RAG Architecture"},
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    response = await client.patch(
        f"/documents/{document_id}",
        json={"title": None},
    )

    assert response.status_code == 422


async def test_patch_rejects_empty_body(client):
    create_response = await client.post(
        "/documents/",
        json={"title": "RAG Architecture"},
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    response = await client.patch(
        f"/documents/{document_id}",
        json={},
    )

    assert response.status_code == 422


async def test_get_nonexistent_document_returns_404(client):
    response = await client.get(
        "/documents/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


async def test_patch_nonexistent_document_returns_404(client):
    response = await client.patch(
        "/documents/00000000-0000-0000-0000-000000000000",
        json={"title": "Updated title"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


async def test_delete_document(client):
    create_response = await client.post(
        "/documents/",
        json={"title": "Document to delete"},
    )
    assert create_response.status_code == 201
    document_id = create_response.json()["id"]

    delete_response = await client.delete(
        f"/documents/{document_id}"
    )
    assert delete_response.status_code == 204

    get_response = await client.get(
        f"/documents/{document_id}"
    )
    assert get_response.status_code == 404
