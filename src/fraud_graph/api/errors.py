from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from neo4j.exceptions import GqlError

from fraud_graph.schema import TransactionSchemaError

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:

    @app.exception_handler(TransactionSchemaError)
    async def _schema_error(request: Request, exc: TransactionSchemaError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(KeyError)
    async def _not_found(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc).strip("'\"")})

    @app.exception_handler(ValueError)
    async def _bad_request(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # GqlError is the common base of both Neo4jError (server-side) and
    # DriverError (connectivity failures like ServiceUnavailable) -- catching
    # only Neo4jError would miss the exact exception a down Neo4j raises.
    @app.exception_handler(GqlError)
    async def _neo4j_unavailable(request: Request, exc: GqlError) -> JSONResponse:
        logger.error("Neo4j error: %s", type(exc).__name__)
        return JSONResponse(status_code=503, content={"detail": "graph database unavailable"})

    @app.exception_handler(OSError)
    async def _infra_unavailable(request: Request, exc: OSError) -> JSONResponse:
        logger.error("infrastructure error: %s", type(exc).__name__)
        return JSONResponse(status_code=503, content={"detail": "a required backing service is unavailable"})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "internal server error"})
