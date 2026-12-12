"""The x-api-key check (TB-59 phase 1: the key resolves to a principal).

The service key lives server-side only: the future web panel and the MCP layer
both hold it in their environment and never forward it to a browser/agent.
``GET /health`` is the one endpoint without the key.

The check now returns the authenticated :class:`rag.acl.Principal` so the
services can enforce the key's scope (kb/source/repo). Env keys resolve to
legacy unscoped principals (full access, backward compatible); keys from the
ACL file (``RAG_ACL_FILE``) resolve to their configured scopes.
"""
from fastapi import HTTPException, Request

from rag.api import deps
from rag.acl import Principal


def check_key(request: Request) -> Principal:
    """Authenticate the request key; the principal carries its scope.

    An invalid or missing key is a 401 (unchanged). The secret itself is
    never returned or logged -- only the principal (name + scope lists).
    """
    key = request.headers.get("x-api-key", "")
    # get_acl_store() (TB-62 phase 3): hot-reloads the store when the ACL
    # file changes, so panel key edits take effect without a restart
    principal = deps.get_acl_store().authenticate(key)
    if principal is None:
        raise HTTPException(status_code=401, detail="invalid or missing x-api-key")
    return principal