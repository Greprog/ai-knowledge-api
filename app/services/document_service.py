from app.models.document import Document
from app.repositories.document_repository import DocumentRepository


class DocumentService:
    def __init__(self, repository: DocumentRepository) -> None:
        self._repository = repository

    async def create_document(
        self,
        document_data: dict,
    ) -> Document:
        return await self._repository.create(document_data)

    async def get_document(
        self,
        document_id: str,
    ) -> Document | None:
        return await self._repository.get_by_id(document_id)

    async def list_documents(
        self,
        limit: int | None = None,
    ) -> list[Document]:
        return await self._repository.list_all(limit)

    async def update_document(
        self,
        document_id: str,
        update_data: dict,
    ) -> Document | None:
        return await self._repository.update(document_id, update_data)

    async def delete_document(
            self,
            document_id:str,
    ) -> bool:
        return await self._repository.delete(document_id)
    