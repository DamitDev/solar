"""Public status summary: current availability and 90-day uptime.

Two independent sources feed every component:

- *current availability* comes from the Redis registry plus host snapshot
  freshness, via the same observation the sampler records; the assembled
  response is reused for ``status_response_cache_ttl_s``;
- *uptime history* comes from ``instance_state_history`` only, never from
  ``gateway_requests``, so a requestless outage still counts as downtime.

Components are virtual models, aliases (e.g. ``core``, ``wind``) and
instances of aliases no intent manages. An intent-managed alias is listed as a
single component instead of one row per replica, even when it is scaled to zero.
A manual alias is listed only while a live instance of it exists, so a deleted
instance does not linger as a "down" row. Instance counts and intent phases stay
internal: they decide which components exist and their availability, but are not
published.

The public page is read during incidents, so every source degrades on its own:
an unreadable registry, history or message table yields empty data and an
``unknown`` availability instead of a failed response.
"""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.database.intents import intent_db
from app.database.logs import TIMESERIES_BUCKETS, fill_buckets, resolve_bucket
from app.database.state_history import (
    STATE_RUNNING,
    STATUS_WINDOW_DAYS,
    StateSample,
    StatusBuckets,
    state_history_db,
)
from app.database.status_messages import status_message_db
from app.database.virtual_models import virtual_model_db
from app.models.gateway import RegistryEntry
from app.models.status import (
    AliasStatus,
    Availability,
    InstanceStatus,
    StatusSummary,
    UptimePoint,
    VirtualModelStatus,
)
from app.models.status_message import StatusMessageResponse
from app.models.virtual_model import VirtualModelResponse
from app.redis_state import registry_store
from app.services.state_sampler import state_sampler
from app.services.virtual_model_cache import virtual_model_cache
from app.services.virtual_model_contract import enrich_target_status

logger = logging.getLogger(__name__)

BUCKET = "1d"
# Intent listing page size; far above any realistic number of intents.
_INTENT_LIMIT = 10_000
# target_status values under which a target can actually serve requests.
_SERVING_TARGET_STATUS = ("satisfied", "unverified")

# The only message type published ahead of its start_time.
UPCOMING_TYPE = "planned maintenance"

Buckets = dict[int, tuple[int, int]]


def availability_of(running: int, total: int) -> Availability:
    """``operational`` when all up, ``down`` when none, else ``degraded``."""
    if total <= 0 or running <= 0:
        return "down"
    return "operational" if running >= total else "degraded"


def window_start(now: datetime) -> datetime:
    """Start of the oldest 1d bucket so the window spans exactly 90 buckets."""
    bucket_s = TIMESERIES_BUCKETS[resolve_bucket(now, now, BUCKET)]
    today = int(now.timestamp()) // bucket_s * bucket_s
    return datetime.fromtimestamp(
        today - (STATUS_WINDOW_DAYS - 1) * bucket_s, tz=timezone.utc
    )


def uptime_series(
    start: datetime, end: datetime, buckets: Buckets
) -> tuple[list[UptimePoint], float | None]:
    """Gap-free daily uptime series and the window uptime percentage.

    ``buckets`` maps bucket epoch -> ``(ticks, ticks_up)`` and is sparse: a
    day without samples is an outage and is emitted as zero, never
    interpolated. The percentage averages the daily ratios from the first
    day that has samples, so gaps after it count as downtime while days
    before the component existed do not. Every complete day weighs the same,
    so a zero-sample gap counts exactly like a fully down day; the
    in-progress day is left out of the average (its bar still renders),
    because a few ticks so far cannot speak for the whole day. ``None`` when
    no complete day has samples.
    """
    bucket_s = TIMESERIES_BUCKETS[resolve_bucket(start, end, BUCKET)]
    aggregates: dict[int, dict[str, Any]] = {
        epoch: {
            "success": up,
            "error": total - up,
            "missed": 0,
            "token_in": 0,
            "token_cached": 0,
            "token_out": 0,
            "avg_duration_s": None,
        }
        for epoch, (total, up) in buckets.items()
    }
    filled = fill_buckets(start, end, bucket_s, aggregates)
    points = [
        UptimePoint(
            ts=p["ts"],
            uptime=(
                p["success"] / (p["success"] + p["error"])
                if p["success"] + p["error"]
                else 0.0
            ),
            samples=p["success"] + p["error"],
        )
        for p in filled
    ]
    first = next((i for i, p in enumerate(points) if p.samples), None)
    if first is None:
        return points, None
    # The bucket containing ``end`` is still in progress: a few ticks so far
    # would weigh as much as a complete day, so the percentage counts only
    # complete days while the bars keep rendering the partial one.
    current = datetime.fromtimestamp(
        int(end.timestamp()) // bucket_s * bucket_s, tz=timezone.utc
    ).isoformat()
    counted = [p for p in points[first:] if p.ts != current]
    if not counted:
        return points, None
    pct = sum(p.uptime for p in counted) / len(counted) * 100
    return points, round(pct, 3)


def visible_messages(
    messages: list[StatusMessageResponse], now: datetime
) -> list[StatusMessageResponse]:
    """Messages the public read exposes at ``now``, purely from their windows.

    Ended messages (``end_time <= now``) are dropped for every type. A message
    whose ``start_time`` is still in the future is hidden, except planned
    maintenance, which is published ahead of time. Telling an upcoming message
    from an active one is left to the client (``start_time`` vs
    ``generated_at``).
    """
    return [
        message
        for message in messages
        if (message.end_time is None or message.end_time > now)
        and (message.start_time <= now or message.type == UPCOMING_TYPE)
    ]


class StatusSummaryService:
    def __init__(self) -> None:
        # key -> (expires_at, value); every entry owns its deadline, so a new
        # key cannot extend the life of the aggregations already cached.
        self._cache: dict[Any, tuple[float, Any]] = {}
        self._response: StatusSummary | None = None
        self._response_expires_at = 0.0
        self._refresh_task: asyncio.Task[StatusSummary] | None = None
        # Strong references to tasks detached by clear_cache(); asyncio only
        # keeps weak task references, so an in-flight detached refresh must be
        # held here until its done callback runs.
        self._detached_tasks: set[asyncio.Task[StatusSummary]] = set()
        self._generation = 0

    def clear_cache(self) -> None:
        self._cache = {}
        self._response = None
        self._response_expires_at = 0.0
        # A build already in flight must not store the pre-write payload
        # with a fresh deadline after this invalidation. Detaching the task
        # lets the next reader start a fresh build; the old task is kept in a
        # strong-reference set until it finishes, and its generation snapshot
        # makes it discard the result.
        self._generation += 1
        task = self._refresh_task
        self._refresh_task = None
        if task is not None and not task.done():
            self._detached_tasks.add(task)

    def _ensure_refresh(self) -> asyncio.Task[StatusSummary]:
        task = self._refresh_task
        if task is None or task.done():
            generation = self._generation
            task = asyncio.create_task(self._refresh(generation))
            self._refresh_task = task
            task.add_done_callback(self._refresh_done)
        return task

    def _refresh_done(self, task: asyncio.Task[StatusSummary]) -> None:
        self._detached_tasks.discard(task)
        if self._refresh_task is task:
            self._refresh_task = None
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Status summary: refresh failed",
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    async def _refresh(self, generation: int) -> StatusSummary:
        """Build one shared response and store it if still current.

        The build is bounded by ``status_refresh_timeout_s``: a source that
        hangs rather than raising times out and fails this refresh like any
        other error, so a stuck build cannot pin the previous payload
        indefinitely; the next reader retries. The deadline cancels the
        awaiting coroutine; the status history read is shielded by
        ``@isolated_db_op``, so its sessions also apply that same deadline as a
        Postgres ``statement_timeout`` and a hung query is cancelled
        server-side instead of holding its pool connection. The deadline is
        taken once here and passed down, so the history read arms its
        statements against what the refresh has left rather than a fresh full
        bound measured from the moment the read starts.
        """
        now = time.monotonic()
        if self._response is not None and now < self._response_expires_at:
            return self._response
        deadline = time.monotonic() + settings.status_refresh_timeout_s
        async with asyncio.timeout(settings.status_refresh_timeout_s):
            result = self._restamp(await self._build(deadline))
        if generation == self._generation:
            self._response = result
            self._response_expires_at = (
                time.monotonic() + settings.status_response_cache_ttl_s
            )
        return result

    async def stop(self) -> None:
        """Cancel any in-flight refresh tasks before clients shut down."""
        self._generation += 1
        tasks: set[asyncio.Task[StatusSummary]] = set(self._detached_tasks)
        if self._refresh_task is not None:
            tasks.add(self._refresh_task)
        self._refresh_task = None
        self._detached_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def build(self) -> StatusSummary:
        """Reuse the whole response for ``status_response_cache_ttl_s``.

        A burst of misses shares one refresh task (and one attempt: if that
        build fails, every cold waiter observes the same failure and a later
        request starts a new refresh). Readers await that task through
        ``asyncio.shield`` so a request cancellation does not cancel the shared
        build. When the cached response expires, the first reader awaits one
        shared rebuild and returns its fresh payload; when a previous response
        exists the wait is bounded by ``status_reader_wait_s``, after which
        the reader is served that response with a fresh ``generated_at`` while
        the shared rebuild keeps running and stores its result for the next
        reader. Readers that arrive while a refresh is already in flight are
        served the previous response the same way; a cold reader has nothing
        to fall back to and waits for the rebuild. If the awaited rebuild
        fails – including a build that runs past ``status_refresh_timeout_s``
        and times out – an existing response is still served and logged
        rather than failing the status page, and the next reader retries,
        but only while that response is at most ``status_stale_max_age_s``
        past its expiry: a long outage must not keep answering 200 with
        last-good data indistinguishable from live, so past that age the
        failure is re-raised (the route answers 5xx) and a reader whose
        previous response is that old waits for the rebuild like a cold one.
        A build that raced an invalidation is returned but not stored.
        ``generated_at`` is re-stamped on every response because the status
        page compares message start times against it.
        """
        now = time.monotonic()
        if self._response is not None and now < self._response_expires_at:
            return self._restamp(self._response)
        stale = self._serveable_stale()
        in_flight = self._refresh_task
        if stale is not None and in_flight is not None and not in_flight.done():
            # In-flight refreshes are bounded by ``status_refresh_timeout_s``
            # (see ``_refresh``), so serving the previous response here cannot
            # pin stale data forever: the task fails at the deadline and the
            # next reader starts a new one. ``_serveable_stale`` keeps it to
            # a payload within ``status_stale_max_age_s`` of its expiry; past
            # that the reader waits for the rebuild instead.
            return self._restamp(stale)
        task = self._ensure_refresh()
        # A reader with a previous response to fall back on waits only
        # ``status_reader_wait_s``: a rebuild slowed by a degraded Postgres
        # keeps running and stores its result for the next reader, while this
        # one is served the previous payload instead of parking the page. A
        # cold reader has nothing to serve and awaits the rebuild itself, and
        # so does one whose previous payload is past ``status_stale_max_age_s``.
        reader_wait = settings.status_reader_wait_s if stale is not None else None
        try:
            return self._restamp(
                await asyncio.wait_for(asyncio.shield(task), timeout=reader_wait)
            )
        except Exception:
            stale = self._serveable_stale()
            if stale is not None:
                return self._restamp(stale)
            raise

    def _serveable_stale(self) -> StatusSummary | None:
        """The previous payload while it may still be served, else ``None``.

        A payload past ``_response_expires_at`` may stand in for a rebuild that
        failed, timed out or is still running, but only up to
        ``status_stale_max_age_s`` past that expiry. Past the cap it is too old
        to pass for live: serving it with a fresh ``generated_at`` would make a
        long outage look like live data, so the caller fails (5xx, the SPA's
        "The status API is unreachable" alert) instead. ``None`` when there is
        no previous payload or it is older than the cap.
        """
        if self._response is None:
            return None
        if (
            time.monotonic()
            > self._response_expires_at + settings.status_stale_max_age_s
        ):
            return None
        return self._response

    @staticmethod
    def _restamp(summary: StatusSummary) -> StatusSummary:
        """Stamp ``generated_at`` with the response time, not the build time."""
        return summary.model_copy(
            update={"generated_at": datetime.now(timezone.utc).isoformat()}
        )

    async def _cached(
        self,
        key: Any,
        loader: Callable[[], Awaitable[Any]],
        *,
        cache_if: Callable[[Any], bool] | None = None,
    ) -> Any:
        """Reuse a history aggregation for ``status_history_cache_ttl_s``.

        Every key owns its deadline; a slow query must not shorten the window
        of the aggregations already cached. ``cache_if`` lets the caller keep a
        degraded value out of the cache (an incomplete history read), so the
        next build loads again instead of reusing it for the whole TTL.
        """
        now = time.monotonic()
        # Prune expired entries so superseded component-set snapshots do not
        # retain whole-window maps for the lifetime of the process.
        for stale_key in [
            cached_key
            for cached_key, (expires_at, _) in self._cache.items()
            if expires_at <= now
        ]:
            del self._cache[stale_key]
        entry = self._cache.get(key)
        if entry is not None:
            return entry[1]
        value = await loader()
        if cache_if is None or cache_if(value):
            self._cache[key] = (
                time.monotonic() + settings.status_history_cache_ttl_s,
                value,
            )
        return value

    async def _history_buckets(
        self,
        start: datetime,
        end: datetime,
        *,
        aliases: list[str],
        instance_ids: list[str],
        deadline: float,
    ) -> StatusBuckets | None:
        """One cached rollup + current-day raw read for the status components.

        The read is filtered to the requested aliases and unmanaged instance
        ids, and the cache key carries that component set so a change misses
        and reloads the window once; closed days stay cheap because they come
        from the materialized rollup table, not from cross-key cache reuse.
        History has one Postgres dependency, so a failed read blanks histories
        and uptime percentages for every component while live availability
        stays intact. A read that came back incomplete – a raw day Postgres
        could not read, a statement skipped once the refresh budget was spent –
        blanks the histories the same way and is not cached: its absent days
        would otherwise render as confident outages instead of unknown, and the
        next build retries the read. ``deadline`` is the refresh deadline the
        read is bounded by (see :meth:`_refresh`). ``None`` when history is
        unreadable.
        """
        key = (
            "status_buckets",
            start,
            tuple(sorted(aliases)),
            tuple(sorted(instance_ids)),
        )
        try:
            history = await self._cached(
                key,
                lambda: state_history_db.status_buckets(
                    start,
                    end,
                    now=end,
                    aliases=aliases,
                    instance_ids=instance_ids,
                    deadline=deadline,
                ),
                cache_if=lambda result: not result.incomplete,
            )
        except Exception:
            logger.warning("Status summary: uptime history read failed", exc_info=True)
            return None
        if history.incomplete:
            logger.warning(
                "Status summary: uptime history read incomplete for %s..%s; "
                "history treated as unreadable",
                start.isoformat(),
                end.isoformat(),
            )
            return None
        return history

    async def _registry(self) -> dict[str, list[RegistryEntry]] | None:
        """Live registry, ``None`` when Redis cannot be read."""
        try:
            return await registry_store.get_registry()
        except Exception:
            logger.warning("Status summary: registry read failed", exc_info=True)
            return None

    async def _live(
        self, now: datetime, registry: dict[str, list[RegistryEntry]] | None
    ) -> list[StateSample] | None:
        """Live observations, ``None`` when the registry is unreadable."""
        if registry is None:
            return None
        try:
            return await state_sampler.observe(now, registry)
        except Exception:
            logger.warning("Status summary: live state read failed", exc_info=True)
            return None

    async def _intent_phase(self) -> dict[str, str]:
        """Alias -> reconciliation phase; empty when intents are unreadable."""
        try:
            intents = await intent_db.list_intents(limit=_INTENT_LIMIT)
        except Exception:
            logger.warning("Status summary: intent listing failed", exc_info=True)
            return {}
        return {intent.alias: intent.status.phase.value for intent in intents}

    async def _components(
        self, start: datetime, end: datetime, *, deadline: float
    ) -> list[str] | None:
        """Aliases sampled in the window, ``None`` when unreadable.

        ``deadline`` is the refresh deadline the shielded read is armed
        against (see :meth:`_refresh`), like the history read.
        """
        try:
            return await self._cached(
                ("components", start),
                lambda: state_history_db.list_components(start, end, deadline=deadline),
            )
        except Exception:
            logger.warning(
                "Status summary: component history read failed", exc_info=True
            )
            return None

    async def _messages(self, now: datetime) -> list[StatusMessageResponse]:
        """Visible status messages, empty when Postgres cannot be read."""
        try:
            return visible_messages(await status_message_db.list_not_ended(now), now)
        except Exception:
            logger.warning("Status summary: status message read failed", exc_info=True)
            return []

    async def _virtual_models(self) -> list[VirtualModelResponse]:
        """Virtual models, empty when the registry table cannot be read."""
        try:
            entries = virtual_model_cache.get_all()
            if entries is None:
                entries = await virtual_model_db.list_all()
                virtual_model_cache.set_all(entries)
            return entries
        except Exception:
            logger.warning("Status summary: virtual model read failed", exc_info=True)
            return []

    async def _build(self, deadline: float) -> StatusSummary:
        now = datetime.now(timezone.utc)
        start = window_start(now)

        # Every external source degrades on its own: the public status page must
        # stay up (and say "unknown", never a confident "down") during an
        # infrastructure incident.
        registry = await self._registry()
        live = await self._live(now, registry)
        intent_phase = await self._intent_phase()

        running_by_alias, total_by_alias = _count_by_alias(live or [])
        virtual_model_entries = await self._virtual_models()
        managed_aliases = set(intent_phase)

        # Every intent-managed alias is published even when neither the registry
        # nor the history knows it: an intent whose instances all failed to
        # start (or that is still pending) exists only in the intent table, and
        # must still surface (as "down") rather than vanish from the page.
        #
        # A manual alias, on the other hand, exists only while the live
        # observation still sees an instance of it. History alone is not enough:
        # a deleted instance would otherwise linger as a "down" row for the whole
        # window. When the live source is unreadable, keep the history aliases
        # instead of hiding components we cannot verify.
        alias_names = set(registry or {}) | managed_aliases
        if live is not None:
            alias_names |= {sample.alias for sample in live}
        else:
            # Only this fallback needs the history aliases: the live path would
            # discard the query.
            alias_names |= set(
                await self._components(start, now, deadline=deadline) or []
            )
        alias_names = sorted(alias_names)
        live_by_id: dict[str, StateSample] = {
            sample.instance_id: sample for sample in live or []
        }
        instance_ids = sorted(
            instance_id
            for instance_id, sample in live_by_id.items()
            if sample.alias not in managed_aliases
        )
        history_aliases = set(alias_names)
        for vm in virtual_model_entries:
            history_aliases.update(vm.targets)
        if history_aliases or instance_ids:
            history = await self._history_buckets(
                start,
                now,
                aliases=sorted(history_aliases),
                instance_ids=instance_ids,
                deadline=deadline,
            )
        else:
            # Nothing to render from history; skip the full-window query.
            history = StatusBuckets({}, {}, {})

        decoded_signatures = (
            _signature_entries(history)
            if history is not None and virtual_model_entries
            else None
        )
        virtual_models = [
            self._virtual_model(
                vm,
                registry,
                running_by_alias,
                total_by_alias,
                live is not None,
                start,
                now,
                _combine_target_buckets(
                    history, vm.targets, decoded=decoded_signatures
                ),
            )
            for vm in virtual_model_entries
        ]

        aliases = []
        by_alias_buckets = history[0] if history is not None else None
        for name in alias_names:
            running = running_by_alias.get(name, 0)
            total = total_by_alias.get(name, 0)
            buckets = (
                by_alias_buckets.get(name, {}) if by_alias_buckets is not None else None
            )
            points, pct = _series_from_buckets(start, now, buckets)
            aliases.append(
                AliasStatus(
                    alias=name,
                    availability=_availability(
                        running,
                        total,
                        known=live is not None,
                    ),
                    uptime_pct=pct,
                    history=points,
                )
            )

        instances = self._instances(
            live_by_id.values(),
            managed_aliases=managed_aliases,
            start=start,
            end=now,
            history=history,
        )

        messages = await self._messages(now)

        return StatusSummary(
            generated_at=now.isoformat(),
            window_days=STATUS_WINDOW_DAYS,
            bucket=BUCKET,
            virtual_models=virtual_models,
            aliases=aliases,
            instances=instances,
            messages=messages,
        )

    def _virtual_model(
        self,
        vm: VirtualModelResponse,
        registry: dict[str, list[RegistryEntry]] | None,
        running_by_alias: dict[str, int],
        total_by_alias: dict[str, int],
        live_ok: bool,
        start: datetime,
        end: datetime,
        buckets: Buckets | None,
    ) -> VirtualModelStatus:
        # An unreadable registry has no per-target verdicts: "missing" would
        # contradict the "unknown" availability below.
        target_status: dict[str, str] = {}
        if registry is not None:
            target_status = enrich_target_status(vm, registry).target_status or {}
        # A target serves fully only when every one of its instances runs: one
        # replica down must degrade the model, exactly as the alias row for the
        # same target reports. A target with some instances up still serves
        # partially, so it cannot leave the model "down".
        fully_serving = 0
        partially_serving = 0
        for target in vm.targets:
            if target_status.get(target) not in _SERVING_TARGET_STATUS:
                continue
            running = running_by_alias.get(target, 0)
            total = total_by_alias.get(target, 0)
            if total and running >= total:
                fully_serving += 1
            elif running:
                partially_serving += 1
        availability = availability_of(fully_serving, len(vm.targets))
        if partially_serving and availability == "down":
            availability = "degraded"
        points, pct = _series_from_buckets(start, end, buckets)
        return VirtualModelStatus(
            name=vm.name,
            description=vm.description,
            targets=list(vm.targets),
            target_status=target_status,
            availability=availability if live_ok else "unknown",
            uptime_pct=pct,
            history=points,
        )

    def _instances(
        self,
        live_samples: Iterable[StateSample],
        *,
        managed_aliases: set[str],
        start: datetime,
        end: datetime,
        history: StatusBuckets | None,
    ) -> list[InstanceStatus]:
        """Instances the live observation knows and no intent manages.

        The history only supplies each instance's uptime series: an instance that
        survives there alone was deleted or decommissioned, gone from both the
        registry and the host instance cache, so it must not linger as a "down"
        row for the whole window. The series folds a same-timestamp tick once per
        instance even when conflicting aliases reported it: the history read
        names every instance rendered here in ``instance_ids``, so each one
        keeps its full per-alias signature instead of the requested-alias subset
        a filtered read gives an instance it was not asked for.
        """
        api_by_instance = history[1] if history is not None else None
        result = []
        for sample in sorted(live_samples, key=lambda item: item.instance_id):
            if sample.alias in managed_aliases:
                continue
            buckets = (
                api_by_instance.get(sample.instance_id, {})
                if api_by_instance is not None
                else None
            )
            points, pct = _series_from_buckets(start, end, buckets)
            result.append(
                InstanceStatus(
                    instance_id=sample.instance_id,
                    alias=sample.alias,
                    availability=(
                        "operational" if sample.state == STATE_RUNNING else "down"
                    ),
                    uptime_pct=pct,
                    history=points,
                )
            )
        return result


def _series_from_buckets(
    start: datetime, end: datetime, buckets: Buckets | None
) -> tuple[list[UptimePoint], float | None]:
    """Uptime series for one component, empty when history is unreadable."""
    if buckets is None:
        return [], None
    return uptime_series(start, end, buckets)


def _signature_entries(
    history: StatusBuckets,
) -> list[tuple[int, dict[str, bool], int]]:
    """Decode every per-tick signature JSON once for the virtual models.

    An entry whose signature does not decode to an alias -> up mapping is
    skipped with a warning instead of raising: the signatures are
    producer-supplied JSON, and one undecodable entry must not fail every
    status build (a 500 on a cold replica, the last payload forever on a
    warm one). The virtual models lose only that tick's signature.
    """
    entries: list[tuple[int, dict[str, bool], int]] = []
    for (epoch, signature), ticks in history.signatures.items():
        try:
            states = json.loads(signature)
        except (TypeError, ValueError):
            states = None
        if not isinstance(states, dict):
            logger.warning(
                "Status summary: skipping undecodable history signature %r",
                signature,
            )
            continue
        entries.append((epoch, states, ticks))
    return entries


def _combine_target_buckets(
    history: StatusBuckets | None,
    targets: list[str],
    *,
    decoded: list[tuple[int, dict[str, bool], int]] | None = None,
) -> Buckets | None:
    """Sum the per-tick buckets of a virtual model's targets per day.

    ``None`` when history is unreadable. A same-timestamp instance tick
    reported under two target aliases counts once for the union (with ``up``
    from the ``bool_or`` of the matched aliases), matching the legacy
    ``alias IN (...)`` query; duplicate targets collapse the same way. The
    per-instance tick signatures are the only source: summing the per-alias
    buckets would double-count a same-timestamp cross-alias tick.

    ``decoded`` is the list built once by :func:`_signature_entries`; the
    status build passes it so each signature JSON is parsed once for all
    virtual models instead of once per model.
    """
    if history is None:
        return None
    entries = decoded if decoded is not None else _signature_entries(history)
    target_set = set(targets)
    combined: Buckets = {}
    for epoch, states, ticks in entries:
        matched = [up for alias, up in states.items() if alias in target_set]
        if not matched:
            continue
        previous = combined.get(epoch)
        entry = (ticks, ticks if any(matched) else 0)
        if previous is None:
            combined[epoch] = entry
        else:
            combined[epoch] = (
                previous[0] + entry[0],
                previous[1] + entry[1],
            )
    return combined


def _availability(running: int, total: int, *, known: bool) -> Availability:
    """``unknown`` when the live source is missing, else the live verdict."""
    return availability_of(running, total) if known else "unknown"


def _count_by_alias(
    samples: list[StateSample],
) -> tuple[dict[str, int], dict[str, int]]:
    running: dict[str, int] = {}
    total: dict[str, int] = {}
    for sample in samples:
        total[sample.alias] = total.get(sample.alias, 0) + 1
        if sample.state == STATE_RUNNING:
            running[sample.alias] = running.get(sample.alias, 0) + 1
    return running, total


status_summary_service = StatusSummaryService()
