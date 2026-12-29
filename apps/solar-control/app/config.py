import sys
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Under pytest, never read the developer-local .env — the test suite must
# be hermetic and unaffected by local overrides (a real MANAGEMENT_API_KEY
# in .env used to turn hardcoded-key route tests into 401s locally while
# CI stayed green). Env vars still take precedence, so spawned processes
# (integration suite) are unaffected.
_TESTING = "pytest" in sys.modules


class Settings(BaseSettings):
    """Application settings"""

    model_config = SettingsConfigDict(
        env_file=None if _TESTING else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000

    management_api_key: str = "change-me-management"

    # Per-key request rate limit on /v1 and /cursor/v1 (fixed 60 s window in
    # Redis). The edge's per-IP cap owns volume; this owns identity. Fails
    # open when Redis is unavailable: availability wins over the limiter.
    rate_limit_enabled: bool = True
    rate_limit_rpm: int = Field(default=300, ge=1)

    # Comma-separated proxy CIDRs whose X-Forwarded-For is trusted. The
    # ingress pods sit in the cluster pod CIDR, and the cursor proxy's self-call
    # arrives over loopback; a header from anywhere else is ignored. Any pod in
    # this CIDR can still forge the recorded client address, so narrow the range
    # to the ingress pods where the cluster allows it.
    trusted_proxy_cidrs: str = "10.42.0.0/16,127.0.0.1/32"

    registry_refresh_interval_s: float = 2.0
    health_check_interval_s: float = 1.0
    health_ttl_s: float = 3.0
    health_cooldown_s: float = 5.0
    route_connect_timeout_s: float = 0.5
    route_total_timeout_s: float = 600.0
    # The host gives an audio request up to 1800 s (its
    # audio_request_timeout_s); the generic route budget would cut a long
    # recording the host would finish, so the transcription route asks for
    # this budget instead. The 60 s headroom covers the multipart upload and
    # the response, which run outside the host's own forward budget.
    audio_route_total_timeout_s: float = 1860.0
    route_max_attempts: int = 3
    route_retry_delay_s: float = 0.15

    health_probe_use_http: bool = False
    health_probe_http_path: str = "/v1/models"

    # Read-path cache for the aggregated /v1/models payload (seconds). The
    # payload is a fan-out to every registered backend, so a short TTL removes
    # it from the hot path; a registry change shows up within this TTL.
    models_cache_ttl_s: float = 5.0

    # Bounded parallel fan-out for the /v1/models payload: at most this many
    # backend probes at once, each bounded by this timeout; an alias that fails
    # or times out falls back to its alias entry instead of stalling the list.
    # The probe DNS HTTP lane reserves an 8-probe share for this fan-out
    # (host_resolver._HTTP_EXECUTOR_WORKERS = 32 admits 8 registry polls + 8
    # fan-out probes + 8 reconnect posts + 8 last-generation probes); a value
    # above the share is clamped at use in gateway._fanout_semaphore rather
    # than rejected, so an existing deployment that sets a wider value still
    # starts.
    models_fanout_concurrency: int = Field(default=8, ge=1)
    models_fanout_timeout_s: float = Field(default=2.0, gt=0)

    disconnect_grace_period_s: float = 15.0
    reconnect_request_interval_s: float = 30.0

    database_url: str = "postgresql://solar:solar@localhost:5432/solar_gateway"
    redis_url: str = "redis://localhost:6379/0"
    # Per-command socket timeout (seconds) for the shared Redis client.
    # Unset/None leaves command waits unbounded, as before: the reconcile
    # leases already bound their own round trips with asyncio.wait_for, and a
    # finite value applies to every reader/writer of the shared client
    # (instance map, registry, drain stalls, rate limiter), turning a
    # slow-but-successful command into redis.exceptions.TimeoutError.
    redis_socket_timeout_s: float | None = None

    # HMAC key for hashing API keys inside endpoint-cache Redis key names
    # (IT Sec #97). Must be identical on every replica, or hashed lookups
    # miss and fall back to Postgres.
    endpoint_cache_secret: str = ""

    data_repository_url: str = ""
    data_repository_api_key: str = ""
    data_repository_timeout_s: float = 10.0

    # Artifact upload relay (S-047)
    harbor_url: str = ""
    harbor_username: str = ""
    harbor_password: str = ""
    # Chunk size for the streaming OCI blob upload. 8 MiB is above the 5 MiB
    # minimum that object-storage registry drivers impose (spec §4.4).
    upload_chunk_size_bytes: int = 8 * 1024 * 1024
    # Redis TTL for an upload session; refreshed on each file completion.
    upload_session_ttl_s: int = 86400

    db_pool_size: int = 20
    db_max_overflow: int = 10

    # Job step execution
    job_min_disk_gb: float = 50.0
    job_submission_timeout_s: float = 30.0
    # Fallback container image registry/tag for pipeline steps when the
    # SuperNova intent does not specify an explicit `image` per step.
    # When empty, an explicit image is required for every step.
    job_step_image_registry: str = ""
    job_step_image_tag: str = "latest"

    # Reconciliation (S-041)
    reconcile_interval_s: float = 10.0
    # Maximum number of intent reconcile tasks that may run concurrently on
    # one control replica. Each task holds its own renewable per-intent lease;
    # the bound caps host/DB work while letting independent intents progress.
    reconcile_max_concurrency: int = Field(default=8, ge=1)

    # Strategy health gate timeout (S-042)
    # Maximum seconds to wait for a replacement instance to become healthy
    # before the rolling strategy holds and reports failure. Raised now that
    # an instance is only ``running`` when its backend genuinely serves
    # requests: a cold large model legitimately needs longer than 2 minutes.
    reconcile_health_gate_timeout_s: float = 600.0

    # Host instance start timeout: POST /instances/{id}/start blocks until
    # the backend reports readiness (log-gated), so a cold model load must
    # fit inside this window on every hop of the call chain.
    host_start_timeout_s: float = 900.0

    # Model pull timeout: the resolver's POST /models/pull hop on the host.
    # A multi-GB HuggingFace/Harbor download can legitimately take minutes;
    # the reconciler's cold-start action bound derives from this value.
    model_pull_timeout_s: float = 1800.0

    # C1 churn circuit breaker: consecutive drift-driven REPLACE rounds
    # before the reconciler stops planning REPLACE for the intent and
    # records a BackendDriftUnsettled error instead of looping forever.
    max_drift_replace_attempts: int = 3

    # C5 WS-first resource read model: how old a Redis-cached host resource
    # snapshot may be (seconds) before _fetch_host_resource_snapshot falls
    # back to an HTTP call. The host pushes health every 10 s, so 30 s is
    # three health ticks.
    host_snapshot_max_age_s: float = 30.0

    # C4 progress-aware cold-start bound: the action wait slices into
    # action_progress_slice_s chunks and keeps waiting while the host's pull
    # progress is newer than pull_progress_stale_after_s.
    action_progress_slice_s: float = 120.0
    pull_progress_stale_after_s: float = 180.0
    # How long a finished pull (phase completed/failed) stays readable before
    # it is pruned. Long enough for a late-joining webui to render the outcome,
    # short enough that the pulls hash does not grow without bound.
    pull_progress_terminal_grace_s: float = 300.0

    # Routing snapshot: how old a reported instance runtime state may be and
    # still count as current. Hosts refresh busy states on every ~10 s engine
    # stats tick, so 60 s is six missed ticks; beyond that the state is not
    # refreshed by a live reporter and the snapshot must not serve it (the
    # 300 s Redis TTL is only the hard expiry, not a freshness guarantee).
    instance_state_stale_after_s: float = 60.0

    # Per-request registry liveness. The replica handling a request heartbeats
    # its entry this often; the snapshot drops an entry whose heartbeat is older
    # than the stale window (a crashed replica stops beating, so its ghosts go
    # away in one window instead of waiting out the Redis TTL).
    active_request_heartbeat_s: float = 20.0
    active_request_stale_after_s: float = 60.0
    # No-progress ceiling on a registry entry, heartbeat or not. The heartbeat
    # is what keeps a long generation visible, so nothing else bounds an entry
    # whose terminal event was never emitted; this does, and it is what stops a
    # leaked entry from living forever. It bounds one route segment only: a
    # request that keeps routing re-stamps its deadline (and restarts its
    # heartbeat task) on every request_routed / request_reroute, which covers
    # the per-target attempts and a virtual model's whole target itinerary.
    # Both are runtime data, so neither can enter the static check below.
    # 2100 s clears the longest single route timeout (audio: 1860 s) with 240 s
    # of headroom.
    active_request_max_age_s: float = 2100.0

    # Authoritative snapshot push: one replica (elected with a Redis lock) emits
    # the full routing snapshot to /webui on this cadence, so a connected client
    # reconciles against the server instead of drifting on deltas forever.
    # 0 disables the periodic push (connect-time snapshots still happen).
    routing_snapshot_interval_s: float = 15.0

    # Coalescing window for the per-model/per-user concurrency event that keeps
    # the live counts moving between snapshots. A burst of starts costs one
    # registry scan, not one per request.
    routing_concurrency_debounce_ms: float = 750.0

    # Instance-state sampler: how often every registered instance's state is
    # written to the history table that backs the status page's uptime. One
    # replica samples per interval (Redis lock), so this is a fleet-wide rate.
    state_sample_interval_s: float = 30.0

    # State-history retention: samples older than this many days are deleted
    # by a background job that runs every ``state_history_cleanup_interval_s``.
    # 1826 days = 5 years including one leap day. The daily rollup tables are
    # pruned at the status page's read window instead, since status reads
    # never look past it.
    state_history_retention_days: int = 1826
    state_history_cleanup_interval_s: float = 86400.0

    # Public status summary: how long the 90-day uptime aggregation is reused
    # in-process. The endpoint is unauthenticated, so this bounds the history
    # query rate regardless of traffic; the full response cache below is a
    # separate, shorter layer.
    status_history_cache_ttl_s: float = 60.0

    # Full status response cache (seconds): the whole payload is rebuilt on
    # every request otherwise, and a flood of unauthenticated reads would pay
    # that cost each time. This is the freshness window after a build; after
    # it expires, the next reader awaits one shared rebuild, up to
    # ``status_reader_wait_s`` when a previous payload exists. A rebuild that
    # finishes inside that wait returns the fresh payload; once the wait
    # elapses the reader is served the previous payload with a fresh
    # ``generated_at`` while the rebuild keeps running, and its result goes to
    # the next reader. Readers arriving during that rebuild get the previous
    # payload the same way; a cold reader has nothing to fall back to and
    # waits for the rebuild. A failed rebuild keeps serving the previous
    # payload and the next reader retries, but only while that payload is at
    # most ``status_stale_max_age_s`` past its expiry: past that the reader
    # fails instead of re-stamping last-good data as live. A status-message
    # write invalidates the writer replica explicitly; the other replicas
    # serve the old payload until their next successful refresh.
    status_response_cache_ttl_s: float = 10.0

    # Bound on how far past ``status_response_cache_ttl_s`` the previous
    # /api/status payload may still be served (seconds). A failed or
    # timed-out rebuild keeps serving that payload with a fresh
    # ``generated_at`` while the next reader retries, but only up to this
    # age; past the expiry plus this bound the payload is too old to pass for
    # live, so the reader fails (a 5xx, which the SPA renders as its "The
    # status API is unreachable" alert) instead of answering 200 with
    # last-good data through a long outage. A reader whose previous payload
    # is that old waits for the rebuild like a cold reader.
    status_stale_max_age_s: float = Field(default=300.0, gt=0)

    # Bound on how long a /api/status reader waits for an expired rebuild
    # (seconds) before it is served the previous payload. The shared refresh
    # keeps running past this wait and stores its result for the next reader;
    # this only caps how long the page can sit in its loading state behind a
    # degraded Postgres, whose DB reads can queue up to the 30 s pool timeout.
    # A cold reader has no previous payload and waits for the rebuild bound
    # below, and so does a reader whose previous payload is past
    # ``status_stale_max_age_s`` and cannot be served.
    status_reader_wait_s: float = Field(default=5.0, gt=0)

    # Bound on one shared /api/status rebuild (seconds). A build that hangs
    # rather than raises fails at this deadline like any other refresh, so a
    # stuck build cannot serve the previous payload forever; the next reader
    # retries, and the previous payload is only served while it is within
    # ``status_stale_max_age_s`` of its expiry. The deadline cancels the
    # awaiting coroutine; the status history
    # reads run shielded under ``@isolated_db_op`` and apply what is left of
    # this bound as a server-side ``statement_timeout`` (the refresh passes its
    # deadline down and every statement is armed to the budget still left), so
    # a hung query is cancelled by Postgres and releases its connection. Loose
    # enough for a cold build, whose DB reads can queue up to the 30 s pool
    # timeout.
    status_refresh_timeout_s: float = Field(default=60.0, gt=0)

    # Cursor proxy (/cursor/v1, S-059)
    # Self-HTTP target: solar-control's own /v1 gateway on the pod port.
    cursor_upstream_base_url: str = "http://127.0.0.1:8015/v1"
    cursor_upstream_model: str = "deepseek-v4-flash:284b"
    cursor_thinking: str = "enabled"
    cursor_reasoning_effort: str = "max"
    cursor_request_timeout_s: float = 300.0
    cursor_max_request_body_bytes: int = 20 * 1024 * 1024
    cursor_missing_reasoning_strategy: str = "recover"
    cursor_reasoning_cache_max_age_s: int = 30 * 24 * 60 * 60
    cursor_reasoning_cache_max_rows: int = 100_000
    cursor_display_reasoning: bool = True
    cursor_collapsible_reasoning: bool = True

    # Built solar-status SPA served at /status. The default points at the
    # sibling SPA checkout next to this package (apps/solar-status/dist);
    # the Docker image overrides it to the baked-in copy via env var.
    status_dist_dir: Path = (
        Path(__file__).resolve().parent.parent / ".." / "solar-status" / "dist"
    )

    def liveness_invariant_error(self) -> str | None:
        """Why the startup settings cannot work together, or None.

        A stale window that does not clear two heartbeat intervals reaps live
        requests between two beats; an entry ceiling below the stale window can
        never apply, and a ceiling below the longest single route timeout makes
        the heartbeat drop a request that is still running. The ceiling is a
        no-progress bound, re-stamped by every ``request_routed`` /
        ``request_reroute``, so per-target attempts and a virtual model's target
        itinerary are covered by that re-stamp and deliberately do not multiply
        this static check. All fail silently at runtime, so they are checked
        once at startup instead.

        The instance-state window is checked here too, because clients derive
        their aging clock from it: a non-positive value blanks the routing view
        and turns that clock into a continuous re-render loop.
        """
        if self.instance_state_stale_after_s <= 0:
            return (
                "INSTANCE_STATE_STALE_AFTER_S must be greater than 0, otherwise "
                "no instance state can ever be current and the routing view's "
                "aging clock collapses to a continuous re-render"
            )
        if self.active_request_stale_after_s <= 2 * self.active_request_heartbeat_s:
            return (
                "ACTIVE_REQUEST_STALE_AFTER_S must be greater than "
                "2 x ACTIVE_REQUEST_HEARTBEAT_S, otherwise live requests are "
                "reaped between heartbeats"
            )
        if self.active_request_max_age_s <= self.active_request_stale_after_s:
            return (
                "ACTIVE_REQUEST_MAX_AGE_S must be greater than "
                "ACTIVE_REQUEST_STALE_AFTER_S, otherwise the ceiling never applies"
            )
        longest_route = max(
            self.route_total_timeout_s, self.audio_route_total_timeout_s
        )
        if self.active_request_max_age_s <= longest_route:
            return (
                "ACTIVE_REQUEST_MAX_AGE_S must be greater than the longest route "
                "timeout (ROUTE_TOTAL_TIMEOUT_S / AUDIO_ROUTE_TOTAL_TIMEOUT_S), "
                "otherwise the heartbeat drops a request that is still running"
            )
        return None


settings = Settings()
