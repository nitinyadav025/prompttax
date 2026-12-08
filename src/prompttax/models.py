from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ItemKind(str, Enum):
    RULE = "rule"
    SKILL = "skill"
    MCP_SERVER = "mcp_server"


class LoadMode(str, Enum):
    EAGER = "eager"
    LAZY = "lazy"
    DEFERRED_CAPABLE = "deferred_capable"


class Scope(str, Enum):
    GLOBAL = "global"
    PROJECT = "project"


class Transport(str, Enum):
    STDIO = "stdio"
    HTTP = "http"
    NONE = "none"


class ToolDetail(BaseModel):
    name: str
    description_tokens: int
    schema_tokens: int
    total_tokens: int


class ContextItem(BaseModel):
    id: str
    name: str
    kind: ItemKind
    scope: Scope
    source_app: str
    source_path: Path
    load_mode: LoadMode
    eager_tokens: int
    lazy_tokens: int
    enabled: bool = True
    description: str | None = None
    transport: Transport = Transport.NONE
    latency_ms: float | None = None
    tools: list[ToolDetail] = Field(default_factory=list)
    bundled_files: list[str] = Field(default_factory=list)
    bundled_file_tokens: dict[str, int] = Field(default_factory=dict)
    imports: list[str] = Field(default_factory=list)
    status: Literal["ok", "timeout", "error", "auth_required", "skipped_no_exec"] = "ok"
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)


class DuplicateWarning(BaseModel):
    kind: ItemKind
    name: str
    scopes: list[Scope]
    paths: list[Path]


class AuditReport(BaseModel):
    project_dir: Path
    encoding: str
    budget: int
    items: list[ContextItem]
    total_eager_tokens: int
    total_lazy_tokens: int
    warnings: list[str] = Field(default_factory=list)
    duplicates: list[DuplicateWarning] = Field(default_factory=list)


class McpServerSpec(BaseModel):
    """Everything needed to probe one MCP server. Internal handoff, not part of the report."""

    id: str
    name: str
    scope: Scope
    source_app: str
    source_path: Path
    transport: Transport
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    needs_input: bool = False
    warnings: list[str] = Field(default_factory=list)