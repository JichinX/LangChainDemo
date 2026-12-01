from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool

from agent_platform.config import Settings
from agent_platform.domain import (
    PlatformError,
    RunConflictError,
    RunNotFoundError,
    ScenarioNotFoundError,
)
from agent_platform.runtime.service import AgentPlatform


class StartRunRequest(BaseModel):
    scenario: str = Field(min_length=1)
    task: str = Field(min_length=1)
    inputs: dict[str, Any] = Field(default_factory=dict)
    max_steps: int | None = Field(default=None, ge=2, le=50)


class ApprovalDecisionRequest(BaseModel):
    approved: StrictBool
    actor: str = "human"
    approved_roles: list[str] = Field(default_factory=list)
    comment: str = ""
    edits: dict[str, Any] = Field(default_factory=dict)


class RunSummary(BaseModel):
    run_id: str
    scenario: str
    task: str
    status: str
    created_at: str
    updated_at: str
    max_steps: int
    pending_approval: dict[str, Any] | None = None
    result: str = ""
    error: str | None = None
    progress: float = 0.0
    revision: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunDetail(RunSummary):
    state: dict[str, Any]
    next: list[str]
    checkpoint_id: str | None = None


class ScenarioInfo(BaseModel):
    name: str
    title: str
    description: str
    supports_human_edits: bool


class RuntimeInfo(BaseModel):
    model: str
    base_url: str | None
    llm_enabled: bool
    strict_model: bool
    default_max_steps: int


def create_app(platform: AgentPlatform | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_platform = platform or AgentPlatform(Settings.from_env())
        await active_platform.start()
        app.state.platform = active_platform
        try:
            yield
        finally:
            await active_platform.stop()

    app = FastAPI(
        title="LangGraph Agent Practice Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    web_root = Path(__file__).parent / "web"
    app.mount("/static", StaticFiles(directory=web_root), name="static")

    @app.exception_handler(RunNotFoundError)
    async def handle_not_found(_: Request, exc: RunNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ScenarioNotFoundError)
    async def handle_unknown_scenario(
        _: Request,
        exc: ScenarioNotFoundError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @app.exception_handler(RunConflictError)
    async def handle_conflict(_: Request, exc: PlatformError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ValueError)
    async def handle_invalid_request(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/ui")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/runtime", response_model=RuntimeInfo)
    async def runtime(request: Request) -> dict[str, Any]:
        return request.app.state.platform.runtime_info()

    @app.get("/ui", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(web_root / "index.html")

    @app.get("/scenarios", response_model=list[ScenarioInfo])
    async def scenarios(request: Request) -> list[dict[str, Any]]:
        return request.app.state.platform.list_scenarios()

    @app.post(
        "/runs",
        response_model=RunSummary,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def start_run(request: Request, body: StartRunRequest) -> dict[str, Any]:
        return await request.app.state.platform.start_run(
            scenario=body.scenario,
            task=body.task,
            inputs=body.inputs,
            max_steps=body.max_steps,
        )

    @app.get("/runs", response_model=list[RunSummary])
    async def list_runs(request: Request, limit: int = 100) -> list[dict[str, Any]]:
        return await request.app.state.platform.list_runs(min(max(limit, 1), 500))

    @app.get("/runs/{run_id}", response_model=RunDetail)
    async def get_run(request: Request, run_id: str) -> dict[str, Any]:
        return await request.app.state.platform.get_run(run_id)

    @app.post(
        "/runs/{run_id}/resume",
        response_model=RunSummary,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def resume_run(
        request: Request,
        run_id: str,
        body: ApprovalDecisionRequest | None = None,
    ) -> dict[str, Any]:
        decision = body.model_dump() if body else None
        return await request.app.state.platform.resume_run(run_id, decision=decision)

    @app.post(
        "/runs/{run_id}/cancel",
        response_model=RunSummary,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def cancel_run(request: Request, run_id: str) -> dict[str, Any]:
        return await request.app.state.platform.cancel_run(run_id)

    @app.get("/runs/{run_id}/history")
    async def run_history(
        request: Request,
        run_id: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        return await request.app.state.platform.history(
            run_id,
            limit=min(max(limit, 1), 100),
        )

    return app
