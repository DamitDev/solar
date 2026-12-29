"""SQLAlchemy declarative table models for all PostgreSQL tables."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ApiEndpointRow(Base):
    __tablename__ = "api_endpoints"

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    name: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Model scoping (0008): an endpoint serves either every alias in the
    # registry (serve_all_models) or only those matching its glob patterns.
    serve_all_models: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    model_patterns: Mapped[list] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ApiKeyRow(Base):
    """A credential belonging to exactly one API endpoint."""

    __tablename__ = "api_keys"
    __table_args__ = (
        Index("ix_api_keys_endpoint_id", "endpoint_id"),
        Index("ix_api_keys_key", "key", unique=True),
        Index("uq_api_keys_endpoint_name", "endpoint_id", "name", unique=True),
        Index("ix_api_keys_concurrency_group_id", "concurrency_group_id"),
    )

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    endpoint_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False),
        ForeignKey("api_endpoints.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    key: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    concurrency_group_id: Mapped[str | None] = mapped_column(
        PG_UUID(as_uuid=False),
        ForeignKey("concurrency_groups.id", ondelete="SET NULL"),
        nullable=True,
    )
    concurrency_overrides: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ConcurrencyGroupRow(Base):
    """A named concurrency policy: per-model concurrent request limits."""

    __tablename__ = "concurrency_groups"

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    name: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    limits: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ConcurrencyIdealRow(Base):
    """Per-alias ideal concurrency consumed by the admission check."""

    __tablename__ = "concurrency_ideals"
    __table_args__ = (
        CheckConstraint("ideal > 0", name="ck_concurrency_ideals_ideal_positive"),
    )

    alias: Mapped[str] = mapped_column(Text, primary_key=True)
    ideal: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class HostRow(Base):
    __tablename__ = "hosts"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    api_key: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="offline")
    last_seen: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    memory: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    gpu_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    roles: Mapped[list | None] = mapped_column(JSONB, nullable=True, default=list)
    # Backend types the host reports it can run. NULL/empty means the host
    # predates backend advertisement, which placement reads as "no opinion".
    supported_backends: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    disk_total_gb: Mapped[float | None] = mapped_column(Double, nullable=True)
    disk_used_gb: Mapped[float | None] = mapped_column(Double, nullable=True)
    disk_available_gb: Mapped[float | None] = mapped_column(Double, nullable=True)
    memory_available_gb: Mapped[float | None] = mapped_column(Double, nullable=True)
    version: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Drain lifecycle (S-043): NULL = not draining. Orthogonal to `status`,
    # which reports reachability — a draining host is still online.
    drain_state: Mapped[str | None] = mapped_column(Text, nullable=True)
    drain_requested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class GatewayEventRow(Base):
    __tablename__ = "gateway_events"
    __table_args__ = (
        Index("idx_events_timestamp", "timestamp"),
        Index("idx_events_type", "event_type"),
        Index("idx_events_request_id", "request_id"),
        Index("idx_events_endpoint", "endpoint_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    request_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    endpoint_id: Mapped[str | None] = mapped_column(
        PG_UUID(as_uuid=False),
        ForeignKey("api_endpoints.id", ondelete="SET NULL"),
        nullable=True,
    )
    data: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class GatewayRequestRow(Base):
    __tablename__ = "gateway_requests"
    __table_args__ = (
        Index("idx_requests_end_ts", "end_timestamp"),
        Index("idx_requests_status", "status"),
        Index("idx_requests_model", "model"),
        Index("idx_requests_host", "host_id"),
        Index("idx_requests_type", "request_type"),
        Index("idx_requests_endpoint", "endpoint_id"),
        Index("idx_requests_api_key", "api_key_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    request_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    endpoint: Mapped[str | None] = mapped_column(Text, nullable=True)
    endpoint_id: Mapped[str | None] = mapped_column(
        PG_UUID(as_uuid=False),
        ForeignKey("api_endpoints.id", ondelete="SET NULL"),
        nullable=True,
    )
    # Named /v1 credential that authenticated the request. The FK nulls out
    # when the key is deleted; api_key_name is the snapshot taken at log
    # time, so history keeps a readable label after deletion or rename.
    api_key_id: Mapped[str | None] = mapped_column(
        PG_UUID(as_uuid=False),
        ForeignKey("api_keys.id", ondelete="SET NULL"),
        nullable=True,
    )
    api_key_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    client_ip: Mapped[str | None] = mapped_column(Text, nullable=True)
    stream: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    start_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    end_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    duration_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    host_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    host_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    instance_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    instance_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Prompt-cache hit portion of prompt_tokens (llama.cpp / SGLang only).
    # NULL = backend not cache-aware (HuggingFace); sums coalesce it to 0 but
    # the cache-hit rate only counts rows where this is not NULL.
    cached_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    decode_tps: Mapped[float | None] = mapped_column(Double, nullable=True)
    decode_ms_per_token: Mapped[float | None] = mapped_column(Double, nullable=True)


class JobRow(Base):
    """A job step routed through Solar Control to a Solar Host."""

    __tablename__ = "jobs"
    __table_args__ = (
        Index("idx_jobs_status", "status"),
        Index("idx_jobs_host_id", "host_id"),
        Index("idx_jobs_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    host_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("hosts.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    payload: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    result: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    correlation_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    submission_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_step_name: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Name of the currently executing pipeline step (e.g. 'train')",
    )
    current_step_index: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="Zero-based index of the currently executing pipeline step",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class VirtualModelRow(Base):
    """A virtual model: stable public name over ordered fallback targets (S-060)."""

    __tablename__ = "virtual_models"
    __table_args__ = (Index("idx_virtual_models_name", "name", unique=True),)

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    targets: Mapped[list] = mapped_column(JSONB, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    contract: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class InstanceStateHistoryRow(Base):
    """One sampled instance state; the source of availability and uptime history."""

    __tablename__ = "instance_state_history"
    __table_args__ = (
        # Summary reads: one alias or instance over a 90-day sampled_at window.
        Index("idx_state_history_alias_ts", "alias", "sampled_at"),
        Index("idx_state_history_instance_ts", "instance_id", "sampled_at"),
        # Retention cleanup: range delete on sampled_at alone.
        Index("idx_state_history_sampled_at", "sampled_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    alias: Mapped[str] = mapped_column(Text, nullable=False)
    instance_id: Mapped[str] = mapped_column(Text, nullable=False)
    host_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    state: Mapped[str] = mapped_column(Text, nullable=False)
    sampled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class InstanceStateDailyRollupRow(Base):
    """One materialized UTC day of uptime ticks per alias and instance.

    Closed days are aggregated from ``instance_state_history`` with the same
    per-tick ``bool_or`` collapse as the live status query, so the status build
    reads a few thousand rows instead of scanning 90 days of raw samples.
    """

    __tablename__ = "instance_state_daily_rollup"

    bucket_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    alias: Mapped[str] = mapped_column(Text, primary_key=True)
    instance_id: Mapped[str] = mapped_column(Text, primary_key=True)
    ticks: Mapped[int] = mapped_column(BigInteger, nullable=False)
    ticks_up: Mapped[int] = mapped_column(BigInteger, nullable=False)


class InstanceStateDailyRollupSignatureRow(Base):
    """One materialized UTC day of per-instance tick signatures.

    ``signature`` is a JSON object mapping each alias present for one instance
    at one ``sampled_at`` to whether that alias's rows were ``running``
    (``bool_or`` per alias). ``ticks`` counts sample ticks sharing the
    signature, so a same-timestamp tick reported under two aliases collapses to
    one instance tick while per-alias and alias-union queries stay exact.
    """

    __tablename__ = "instance_state_daily_rollup_signatures"

    bucket_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    instance_id: Mapped[str] = mapped_column(Text, primary_key=True)
    signature: Mapped[str] = mapped_column(Text, primary_key=True)
    ticks: Mapped[int] = mapped_column(BigInteger, nullable=False)


class InstanceStateDailyRollupDayRow(Base):
    """Marker that a closed UTC day has been materialized (even when empty)."""

    __tablename__ = "instance_state_daily_rollup_days"

    bucket_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True
    )
    materialized_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class StatusMessageRow(Base):
    """A maintainer-written status message shown on the public status page."""

    __tablename__ = "status_messages"
    __table_args__ = (Index("idx_status_messages_window", "start_time", "end_time"),)

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    body: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    start_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    end_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class IntentRow(Base):
    """A declarative deployment intent (S-040)."""

    __tablename__ = "intents"
    __table_args__ = (
        Index("idx_intents_alias", "alias"),
        Index("idx_intents_phase", "phase"),
        Index("idx_intents_priority", "priority"),
        Index("idx_intents_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=False), primary_key=True, server_default=func.gen_random_uuid()
    )
    alias: Mapped[str] = mapped_column(Text, nullable=False)
    model_source: Mapped[str] = mapped_column(Text, nullable=False)
    replicas: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    priority: Mapped[str] = mapped_column(Text, nullable=False, default="production")
    strategy: Mapped[str] = mapped_column(Text, nullable=False, default="rolling")
    backend: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    placement: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    resources: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    phase: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    reconcile: Mapped[str] = mapped_column(Text, nullable=False, default="idle")
    status_json: Mapped[dict] = mapped_column(
        "status",
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_reconciled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    ready_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
