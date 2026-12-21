from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, document_data: dict) -> Document:
        document = Document(id=str(uuid4()), **document_data)
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def get_by_id(self, document_id: str) -> Document | None:
        return await self._session.get(Document, document_id)

    async def list_all(self, limit: int | None = None) -> list[Document]:
        statement = select(Document).order_by(Document.id)

        if limit is not None:
            statement = statement.limit(limit)

        result = await self._session.scalars(statement)
        return list(result.all())

    async def update(
        self,
        document_id: str,
        update_data: dict,
    ) -> Document | None:
        document = await self._session.get(Document, document_id)

        if document is None:
            return None

        for field, value in update_data.items():
            setattr(document, field, value)

        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def delete(self, document_id: str) -> bool:
        document = await self._session.get(Document, document_id)

        if document is None:
            return False
        
        await self._session.delete(document)
        await self._session.commit()

        return True
