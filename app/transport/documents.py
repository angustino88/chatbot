"""``/knowledge/documents``: lab administrators list, upload and delete the documents the assistant answers from.

The caller sends their LabMango access token, as in the chat; LabMango says who they are and what they may do.
Answers use LabMango's envelopes: ``{"data": ...}`` and ``{"error": {"code", "message"}}``.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from app.assistant.documents import MAX_FILE_BYTES, READERS, DocumentError
from app.assistant.knowledge_base import (
    DocumentExists,
    KnowledgeBase,
    SourceFile,
    UploadsOff,
)
from app.labmango.client import ApiError, BackendUnavailable
from app.labmango.models import CurrentUser

logger = logging.getLogger(__name__)

# Held by lab administrators only (core/users/permissions.py in lab-mango). The web app checks the same code.
ADMIN_PERMISSION = "workbook.import"

router = APIRouter(prefix="/knowledge/documents")


class Refused(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


async def refused(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, Refused)
    return JSONResponse(
        {"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status
    )


async def lab_administrator(request: Request) -> CurrentUser:
    """Checked before the body is read, so nobody else can make the server store a byte."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise Refused(401, "not_authenticated", "Sign in to continue.")
    client = request.app.state.services.client_factory(token.strip())
    try:
        user = await client.me()
    except BackendUnavailable as exc:
        raise Refused(
            503, "upstream_unavailable", "LabMango is not reachable right now."
        ) from exc
    except ApiError as exc:
        if exc.status in (401, 403):
            raise Refused(
                401, "not_authenticated", "Your sign-in has expired."
            ) from exc
        raise Refused(502, "upstream_error", "Could not verify your sign-in.") from exc
    finally:
        await client.aclose()
    if ADMIN_PERMISSION not in (user.lab_permissions or ()):
        raise Refused(
            403,
            "permission_denied",
            "Only lab administrators can manage the assistant's documents.",
        )
    return user


Administrator = Annotated[CurrentUser, Depends(lab_administrator)]


def _knowledge(request: Request) -> KnowledgeBase:
    return request.app.state.services.knowledge


Knowledge = Annotated[KnowledgeBase, Depends(_knowledge)]
UPLOADS_OFF = Refused(
    409, "uploads_disabled", "Uploading is not set up on the assistant's server."
)


def _view(file: SourceFile) -> dict[str, Any]:
    document = file.document
    return {
        "name": file.name,
        "title": document.title if document else None,
        "source": file.source,
        "size_bytes": file.size,
        "modified_at": file.modified_at.isoformat(timespec="seconds"),
        "page_count": document.pages if document else None,
        "is_used": document is not None,
        # Why it is not used, or what is missing from it
        "problem": document.warning if document else file.problem,
    }


@router.get("")
async def list_documents(_: Administrator, knowledge: Knowledge) -> dict[str, Any]:
    library = await knowledge.library()
    return {
        "data": {
            "documents": [_view(f) for f in library.files],
            "can_upload": knowledge.uploads is not None,
            "max_file_bytes": MAX_FILE_BYTES,
            "accepted_extensions": list(READERS),
        }
    }


@router.put("/{name}")
async def upload_document(
    name: str,
    request: Request,
    user: Administrator,
    knowledge: Knowledge,
    replace: bool = False,
) -> dict[str, Any]:
    """The request body is the file itself. An existing document is replaced only with ``replace=true``."""
    try:
        file = await knowledge.save(name, request.stream(), replace=replace)
    except UploadsOff:
        raise UPLOADS_OFF from None
    except DocumentExists:
        raise Refused(
            409, "document_exists", "A document with this name already exists."
        ) from None
    except DocumentError as exc:
        reason = str(exc)
        raise Refused(
            422, "document_unusable", f"The file was not added: {reason}."
        ) from exc
    logger.info("User %s uploaded lab document %r", user.id, file.name)
    return {"data": _view(file)}


@router.delete("/{name}", status_code=204)
async def delete_document(
    name: str, user: Administrator, knowledge: Knowledge
) -> Response:
    try:
        deleted = await knowledge.delete(name)
    except UploadsOff:
        raise UPLOADS_OFF from None
    if not deleted:
        raise Refused(404, "not_found", "There is no uploaded document with this name.")
    logger.info("User %s deleted lab document %r", user.id, name)
    return Response(status_code=204)
