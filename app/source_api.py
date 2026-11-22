from uuid import UUID

from fastapi import APIRouter, Query, Request, Response

from app.source_schemas import SourceCreate, SourceList, SourceView
from app.sources import SourceService

router = APIRouter(prefix="/api/sources", tags=["Sources"])


def service(request: Request) -> SourceService:
    return request.app.state.sources


@router.post("", status_code=201, response_model=SourceView)
async def create_source(payload: SourceCreate, request: Request):
    return service(request).create(payload)


@router.get("", response_model=SourceList)
async def list_sources(request: Request):
    sources = service(request)
    return SourceList(items=[sources.view(record) for record in sources.sources.values()])


@router.get("/{source_id}", response_model=SourceView)
async def get_source(source_id: UUID, request: Request):
    sources = service(request)
    return sources.view(sources.get(source_id))


@router.post("/{source_id}/start", status_code=202, response_model=SourceView)
async def start_source(source_id: UUID, request: Request):
    return await service(request).start(source_id)


@router.post("/{source_id}/stop", status_code=202, response_model=SourceView)
async def stop_source(source_id: UUID, request: Request):
    return await service(request).stop(source_id)


@router.delete("/{source_id}", status_code=204)
async def delete_source(source_id: UUID, request: Request):
    await service(request).delete(source_id)
    return Response(status_code=204)


@router.get("/{source_id}/preview", response_class=Response,
            responses={200: {"content": {"image/jpeg": {}}}})
async def source_preview(source_id: UUID, request: Request, run_id: UUID, sequence: int = Query(ge=0)):
    return Response(service(request).preview(source_id, run_id, sequence), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})
