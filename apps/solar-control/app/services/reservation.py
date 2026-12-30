"""Cluster-level reservation coordinator (S-038).

Orchestrates resource reservation across Solar Hosts by:
1. Querying aggregated resources (S-035)
2. Finding candidate hosts via placement policy (shared with S-041)
3. Evaluating lower-priority migration (S-037) when no immediate capacity
4. Proxying reservation calls to the selected Solar Host (S-034)
5. Tracking reservation→host mapping in Redis for release/cancel
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import aiohttp
from fastapi import HTTPException

from app.database.hosts import host_db
from app.models import Host, HostResourceSnapshot
from app.models.reservation import (
    ReservationFailure,
    ReservationReleaseResponse,
    ReservationRequest,
    ReservationResponse,
)
from app.redis_state.connection import redis_client
from app.services.migration import (
    InstanceClaimBusy,
    InstanceClaimLost,
    execute_migration,
)
from app.services.placement import (
    find_candidates,
    find_displaceable_instances,
    find_gpu_assignment,
    fits_resources,
)

logger = logging.getLogger(__name__)

# Redis key for reservation tracking
RESERVATION_MAP = "solar:reservations"  # reservation_id → {host_id, ...}


async def _call_host_reserve(
    host: Host,
    request: ReservationRequest,
    *,
    gpu_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Proxy a reservation request to a Solar Host (S-034 POST /resources/reservations)."""
    payload: dict[str, Any] = {
        "vram_gb": request.vram_gb,
        "ram_gb": request.ram_gb or 0.0,
        "job_id": request.job_id,
        "workload_type": request.workload_type,
        "requester": request.requester,
        "gpu_count": request.gpu_count,
    }
    if request.disk_gb is not None:
        payload["disk_gb"] = request.disk_gb
    if request.ttl_seconds is not None:
        payload["ttl_seconds"] = request.ttl_seconds
    if request.expiration is not None:
        payload["expires_at"] = request.expiration
    # S-058: placement decided the exact devices — the host does not
    # self-assign when gpu_ids arrives.
    if gpu_ids is not None:
        payload["gpu_ids"] = gpu_ids

    try:
        async with aiohttp.ClientSession() as session:
            url = f"{host.url.rstrip('/')}/resources/reservations"
            headers = {
                "X-API-Key": host.api_key,
                "Content-Type": "application/json",
            }
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as response:
                if response.status in (200, 201):
                    return await response.json()
                text = await response.text()
                raise HTTPException(
                    status_code=response.status,
                    detail=f"Host '{host.name}' reservation failed: {text}",
                )
    except HTTPException:
        raise
    except (
        aiohttp.ClientConnectionError,
        aiohttp.ClientConnectorError,
        asyncio.TimeoutError,
    ):
        raise HTTPException(
            status_code=502,
            detail=f"Host '{host.name}' is unreachable at {host.url}",
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"Cannot reach host '{host.name}': {e}",
        )


async def _call_host_release(
    host: Host,
    host_reservation_id: str,
) -> dict[str, Any]:
    """Proxy reservation release to Solar Host (S-034 DELETE /resources/reservations/{id})."""
    try:
        async with aiohttp.ClientSession() as session:
            url = f"{host.url.rstrip('/')}/resources/reservations/{host_reservation_id}"
            headers = {"X-API-Key": host.api_key}
            async with session.delete(
                url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as response:
                if response.status in (200, 204):
                    return {"status": "released"}
                text = await response.text()
                raise HTTPException(
                    status_code=response.status,
                    detail=f"Host '{host.name}' release failed: {text}",
                )
    except HTTPException:
        raise
    except (
        aiohttp.ClientConnectionError,
        aiohttp.ClientConnectorError,
        asyncio.TimeoutError,
    ):
        raise HTTPException(
            status_code=502,
            detail=f"Host '{host.name}' is unreachable at {host.url}",
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"Cannot reach host '{host.name}': {e}",
        )


async def _store_reservation(
    reservation_id: str,
    host_id: str,
    host_reservation_id: str,
    request: ReservationRequest,
    *,
    gpu_ids: list[int] | None = None,
) -> None:
    """Store reservation metadata in Redis for later release/cancel."""
    r = redis_client()
    data = {
        "reservation_id": reservation_id,
        "host_id": host_id,
        "host_reservation_id": host_reservation_id,
        "job_id": request.job_id,
        "requester": request.requester,
        "vram_gb": request.vram_gb,
        "ram_gb": request.ram_gb,
        "disk_gb": request.disk_gb,
        "gpu_ids": gpu_ids,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await r.hset(RESERVATION_MAP, reservation_id, json.dumps(data))


async def _get_reservation(reservation_id: str) -> dict[str, Any] | None:
    """Retrieve reservation metadata from Redis."""
    r = redis_client()
    raw = await r.hget(RESERVATION_MAP, reservation_id)
    if raw is None:
        return None
    return json.loads(raw)


async def _remove_reservation(reservation_id: str) -> None:
    """Remove reservation metadata from Redis."""
    r = redis_client()
    await r.hdel(RESERVATION_MAP, reservation_id)


async def reserve_resources(
    request: ReservationRequest,
) -> ReservationResponse:
    """Execute the cluster-level reservation workflow.

    1. Fetch all hosts and resource snapshots (S-035)
    2. Find candidate hosts via placement policy (§8.4)
    3. If no candidates, evaluate migration of lower-priority workloads (S-037)
    4. Call host reservation endpoint (S-034)
    5. Return reservation details
    """
    reservation_id = str(uuid.uuid4())

    # ── 1. Fetch hosts ──────────────────────────────────────────
    hosts = await host_db.get_all_hosts()

    if not hosts:
        raise HTTPException(
            status_code=409,
            detail=ReservationFailure(
                reason="no_hosts",
                detail="No Solar Hosts are registered in the cluster",
                hosts_checked=0,
                eligible_hosts=0,
            ).model_dump(),
        )

    # ── 2. Fetch resource snapshots ─────────────────────────────
    from app.routes.management.resources import (
        _fetch_host_resource_snapshot,
    )

    snapshots_list: list[HostResourceSnapshot] = await asyncio.gather(
        *[_fetch_host_resource_snapshot(h) for h in hosts]
    )
    snapshots: dict[str, HostResourceSnapshot] = {s.host_id: s for s in snapshots_list}

    # A host can start draining while the snapshots are being gathered.
    # Refresh host metadata before placement so both the candidate path and
    # the displacement fallback use current drain_state.
    hosts = await host_db.get_all_hosts()

    # ── 3. Find candidates ──────────────────────────────────────
    candidates = await find_candidates(
        hosts,
        snapshots,
        roles=request.host_roles,
        gpu_type=request.gpu_type,
        host_allow=request.host_allow if request.host_allow else None,
        host_deny=request.host_deny if request.host_deny else None,
        vram_gb=request.vram_gb,
        ram_gb=request.ram_gb,
        disk_gb=request.disk_gb,
        exclude_alias=request.preserve_alias,
        # S-058: the fit check must account for the device set.
        gpu_count=request.gpu_count,
    )

    migration_details: list[dict[str, Any]] = []
    target_host: Host | None = None
    target_snapshot: HostResourceSnapshot | None = None

    if candidates:
        target_host, target_snapshot = candidates[0]
    else:
        # ── 4. No immediate candidate — evaluate migration ──────
        logger.info(
            "No immediate candidate for reservation %s (vram=%.1f GB), "
            "evaluating migration of lower-priority workloads",
            reservation_id,
            request.vram_gb,
        )
        # A host can start draining while this request is in flight; hosts was
        # refreshed after snapshot gathering so drain_state is current for
        # choosing sources and targets here too.
        migration_evaluated = 0
        migration_busy = 0
        for host in hosts:
            snap = snapshots.get(host.id)
            if snap is None or not snap.reachable:
                continue

            displaceable = await find_displaceable_instances(
                host.id,
                request.priority,
                host=host,
                preserve_alias=request.preserve_alias,
            )

            if not displaceable:
                continue

            # Try migrating the lowest-priority displaceable instance
            for inst in displaceable:
                inst_id = inst.get("instance_id") or inst.get("id", "")
                inst_alias = inst.get("config", inst).get("alias") or inst.get("alias")
                if not inst_id:
                    continue

                # Find a target host for migration
                for other_host in hosts:
                    if other_host.id == host.id:
                        continue
                    if getattr(other_host, "drain_state", None) is not None:
                        continue
                    other_snap = snapshots.get(other_host.id)
                    if other_snap is None or not other_snap.reachable:
                        continue

                    # Check if other host can take this instance
                    inst_vram = float(inst.get("vram_gb", 0) or 0)
                    # S-058: the instance dict carries gpu_ids from the host
                    # payload, so judge the fit with the instance's real
                    # device count — a 2-GPU instance must not be judged
                    # against a host with one free device (default 1).
                    inst_gpu_count = len(inst.get("gpu_ids") or []) or 1
                    if fits_resources(
                        other_snap,
                        inst_vram,
                        None,
                        None,
                        gpu_count=inst_gpu_count,
                    ):
                        try:
                            mig_result = await execute_migration(
                                instance_id=inst_id,
                                source_host_id=host.id,
                                target_host_id=other_host.id,
                                allow_production=False,
                            )
                        except InstanceClaimLost as exc:
                            # The migration started and then lost its
                            # per-instance claim mid-operation; the source
                            # may already be stopped or disowned. Count it
                            # as an evaluated failed attempt, not as a busy
                            # claim that never began, and stop trying this
                            # instance (the claim is per instance).
                            migration_evaluated += 1
                            logger.warning(
                                "Migration lost its instance claim: %s → %s: %s",
                                host.id,
                                other_host.id,
                                exc,
                            )
                            break
                        except InstanceClaimBusy as exc:
                            # Another replica already holds this
                            # instance's action claim before the migration
                            # starts; skip it without counting it as an
                            # evaluated migration. The claim is per instance,
                            # not per target, so no other target host can
                            # start it either: count the candidate once and
                            # stop trying targets for it.
                            migration_busy += 1
                            logger.info(
                                "Skipping busy migration for instance %s to %s: %s",
                                inst_id,
                                other_host.id,
                                exc.detail,
                            )
                            break
                        except HTTPException as exc:
                            # Any other refusal — including the 409s raised
                            # for active training jobs or an existing
                            # replica of the alias on the target — was an
                            # evaluated attempt, not a busy claim.
                            migration_evaluated += 1
                            logger.warning(
                                "Migration attempt failed: %s → %s: %s",
                                host.id,
                                other_host.id,
                                exc,
                            )
                            continue
                        except Exception as e:  # noqa: BLE001
                            migration_evaluated += 1
                            logger.warning(
                                "Migration attempt failed: %s → %s: %s",
                                host.id,
                                other_host.id,
                                e,
                            )
                            continue

                        migration_evaluated += 1
                        try:
                            migration_details.append(
                                {
                                    "migration_id": mig_result.migration_id,
                                    "status": mig_result.status,
                                    "source_host_id": host.id,
                                    "target_host_id": other_host.id,
                                    "instance_id": inst_id,
                                    "alias": inst_alias,
                                }
                            )

                            if mig_result.status == "completed":
                                # Re-fetch snapshot for source host
                                snapshots[host.id] = (
                                    await _fetch_host_resource_snapshot(host)
                                )
                                # Check if this host now fits
                                if fits_resources(
                                    snapshots[host.id],
                                    request.vram_gb,
                                    request.ram_gb,
                                    request.disk_gb,
                                    gpu_count=request.gpu_count,
                                ):
                                    target_host = host
                                    target_snapshot = snapshots[host.id]
                                    break
                        except Exception as e:  # noqa: BLE001
                            logger.warning(
                                "Migration attempt failed: %s → %s: %s",
                                host.id,
                                other_host.id,
                                e,
                            )
                            continue

                if target_host is not None:
                    break

            if target_host is not None:
                break

        if target_host is None:
            if migration_evaluated == 0 and migration_busy > 0:
                failure_reason = "migration_in_progress"
                failure_detail = (
                    f"No host with sufficient capacity for "
                    f"{request.vram_gb} GB VRAM"
                    + (f" ({request.ram_gb} GB RAM)" if request.ram_gb else "")
                    + f" across {len(hosts)} hosts. "
                    f"{migration_busy} migration candidate(s) are already "
                    "in progress."
                )
            else:
                failure_reason = (
                    "insufficient_capacity"
                    if migration_evaluated == 0
                    else "migration_insufficient"
                )
                failure_detail = (
                    f"No host with sufficient capacity for "
                    f"{request.vram_gb} GB VRAM"
                    + (f" ({request.ram_gb} GB RAM)" if request.ram_gb else "")
                    + (
                        f" across {len(hosts)} hosts. "
                        f"Evaluated {migration_evaluated} migration "
                        f"candidates but none freed enough capacity."
                        if migration_evaluated > 0
                        else (
                            f" across {len(hosts)} hosts. "
                            "No lower-priority workloads available "
                            "for migration."
                        )
                    )
                )
            raise HTTPException(
                status_code=409,
                detail=ReservationFailure(
                    reason=failure_reason,
                    detail=failure_detail,
                    requested=request,
                    eligible_hosts=0,
                    hosts_checked=len(hosts),
                    migration_candidates=migration_evaluated,
                ).model_dump(),
            )

    # ── 5. Call host reservation endpoint ───────────────────────
    if target_host is None or target_snapshot is None:
        raise HTTPException(
            status_code=500,
            detail="Internal error: no target host after placement",
        )

    # S-058: pick the exact physical devices on the chosen host (same
    # placement policy as the fit check) and send them to the host so it
    # does not self-assign. Claims are re-fetched: find_candidates computed
    # its own copy, and determinism only requires the same snapshot+claims.
    gpu_ids: list[int] | None = None
    if getattr(target_snapshot, "gpus", None):
        claims = await gpu_claims_by_device(target_host.id, target_snapshot)
        gpu_ids = find_gpu_assignment(
            target_snapshot, request.gpu_count, request.vram_gb, claims=claims
        )

    host_result = await _call_host_reserve(target_host, request, gpu_ids=gpu_ids)
    host_reservation_id = host_result.get("reservation_id") or host_result.get("id", "")

    # S-058: the host is authoritative for the resolved device set. When
    # placement's fit check and the host's live ledger race, control may
    # have sent no gpu_ids (L4) or a set the host had to adjust — the host
    # echoes what it actually reserved, so that is what the response and
    # the Redis record must carry. Reconciler cold starts always send
    # gpu_ids, so those reservations echo the same set.
    resolved = host_result.get("gpu_ids")
    if isinstance(resolved, list) and resolved:
        gpu_ids = [int(x) for x in resolved]

    # ── 6. Store tracking metadata ──────────────────────────────
    await _store_reservation(
        reservation_id,
        target_host.id,
        host_reservation_id,
        request,
        gpu_ids=gpu_ids,
    )

    return ReservationResponse(
        reservation_id=reservation_id,
        host_reservation_id=host_reservation_id,
        host_id=target_host.id,
        host_name=target_host.name,
        host_url=target_host.url,
        vram_gb=request.vram_gb,
        ram_gb=request.ram_gb,
        disk_gb=request.disk_gb,
        gpu_ids=gpu_ids,
        workload_type=request.workload_type,
        priority=request.priority,
        expiration=host_result.get("expires_at"),
        migrated=bool(migration_details),
        migrations=migration_details,
    )


async def release_reservation(
    reservation_id: str,
) -> ReservationReleaseResponse:
    """Release a reservation by ID, proxying to the host.

    Looks up the reservation tracking data in Redis, then calls
    DELETE /resources/reservations/{id} on the target host.
    """
    reservation = await _get_reservation(reservation_id)
    if not reservation:
        raise HTTPException(
            status_code=404,
            detail=f"Reservation '{reservation_id}' not found",
        )

    host_id = reservation["host_id"]
    host = await host_db.get_host(host_id)
    if not host:
        raise HTTPException(
            status_code=404,
            detail=(f"Host '{host_id}' not found for reservation '{reservation_id}'"),
        )

    host_reservation_id = reservation["host_reservation_id"]

    try:
        await _call_host_release(host, host_reservation_id)
        await _remove_reservation(reservation_id)

        return ReservationReleaseResponse(
            reservation_id=reservation_id,
            host_reservation_id=host_reservation_id,
            host_id=host_id,
            released=True,
            message=(f"Reservation '{reservation_id}' released on host '{host.name}'"),
        )
    except HTTPException:
        # Still remove from tracking even if host release failed
        # (the host will expire it via TTL)
        await _remove_reservation(reservation_id)
        raise


# ── Reconciler cold-start reservations ──────────────────────────
#
# The intent reconciler holds capacity on a host while a cold start (model
# pull + load) is in flight — the host has no running instance yet, so
# without a reservation placement would treat it as free and could
# oversubscribe it. The reservation is created directly on the already
# selected host (unlike the S-038 coordinator flow above, which selects the
# host itself) and tracked in a per-intent Redis hash so the reconciler can
# find and release its own reservations idempotently. Separate namespace
# from RESERVATION_MAP so the two lifecycles never collide.

RECONCILE_RESERVATION_PREFIX = "solar:reconcile:reservations"

# S-058: reverse index — per-host cold-start GPU claims. The reservations
# hash above is keyed by intent, so answering "what is claimed on host X"
# would mean scanning every intent; this hash is keyed by host and written
# in the same path, so per-device placement sees the claims of all intents
# in flight on a host with one read.
GPU_CLAIMS_PREFIX = "solar:reconcile:gpu_claims"


def _reconcile_reservation_key(intent_id: str) -> str:
    """Redis hash key holding all reservations of one intent."""
    return f"{RECONCILE_RESERVATION_PREFIX}:{intent_id}"


def _gpu_claims_key(host_id: str) -> str:
    """Redis hash key holding all cold-start GPU claims on one host."""
    return f"{GPU_CLAIMS_PREFIX}:{host_id}"


async def reserve_host_capacity(
    host: Host,
    *,
    vram_gb: float,
    ram_gb: float | None = None,
    ttl_seconds: float | None = None,
    requester: str = "reconciler",
    job_id: str,
    gpu_count: int = 1,
    gpu_ids: list[int] | None = None,
) -> str:
    """Create a reservation directly on *host*; returns the host reservation id.

    The host's capacity check doubles as an early gate: a 409 means the
    host cannot fit the estimate, so the caller can abort before any model
    download starts. S-058: ``gpu_ids`` (chosen by control-side placement)
    travel in the payload when the host reports per-device telemetry.
    """
    request = ReservationRequest(
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        job_id=job_id,
        workload_type="inference",
        requester=requester,
        gpu_count=gpu_count,
    )
    if ttl_seconds is not None:
        request.ttl_seconds = int(ttl_seconds)
    result = await _call_host_reserve(host, request, gpu_ids=gpu_ids)
    return result.get("reservation_id") or result.get("id", "")


async def release_host_capacity(host: Host, host_reservation_id: str) -> None:
    """Release a reservation directly on *host* (404-tolerant)."""
    try:
        await _call_host_release(host, host_reservation_id)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise


async def store_reconcile_reservation(
    intent_id: str,
    host_id: str,
    host_reservation_id: str,
    vram_gb: float,
    ram_gb: float,
    *,
    gpu_ids: list[int] | None = None,
) -> None:
    """Record a reconciler reservation for ``(intent_id, host_id)`` in Redis.

    S-058: when the reservation carries a device set, the host-keyed GPU
    claim hash is written in the same path, so per-device placement counts
    the devices held by in-flight cold starts.
    """
    r = redis_client()
    data = {
        "host_reservation_id": host_reservation_id,
        "vram_gb": vram_gb,
        "ram_gb": ram_gb,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await r.hset(_reconcile_reservation_key(intent_id), host_id, json.dumps(data))
    if gpu_ids:
        claim = {
            "gpu_ids": list(gpu_ids),
            "vram_gb": vram_gb,
            "host_reservation_id": host_reservation_id,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        await r.hset(_gpu_claims_key(host_id), intent_id, json.dumps(claim))


async def get_reconcile_reservations(intent_id: str) -> dict[str, dict[str, Any]]:
    """Return all reconciler reservations of *intent_id*: host_id → tracking dict."""
    r = redis_client()
    raw = await r.hgetall(_reconcile_reservation_key(intent_id))
    out: dict[str, dict[str, Any]] = {}
    for host_id, payload in raw.items():
        try:
            out[host_id] = json.loads(payload)
        except (TypeError, ValueError):
            continue
    return out


async def remove_reconcile_reservation(intent_id: str, host_id: str) -> None:
    """Drop the reconciler reservation for ``(intent_id, host_id)``.

    Clears both the intent-keyed tracking hash and the per-host GPU claim
    (S-058), so the devices return to the pool for placement.
    """
    r = redis_client()
    await r.hdel(_reconcile_reservation_key(intent_id), host_id)
    await r.hdel(_gpu_claims_key(host_id), intent_id)


async def get_host_gpu_claims(host_id: str) -> dict[str, dict[str, Any]]:
    """All cold-start GPU claims on *host_id*: intent_id → claim dict."""
    r = redis_client()
    raw = await r.hgetall(_gpu_claims_key(host_id))
    out: dict[str, dict[str, Any]] = {}
    for intent_id, payload in raw.items():
        if isinstance(intent_id, bytes):
            intent_id = intent_id.decode()
        try:
            out[intent_id] = json.loads(payload)
        except (TypeError, ValueError):
            continue
    return out


async def gpu_claims_by_device(
    host_id: str, snapshot: HostResourceSnapshot
) -> dict[int, float]:
    """Per-device cold-start claim amounts on *host_id* (S-058 §6/§7).

    Each claim blocks its full per-GPU ``vram_gb`` on every device in its
    ``gpu_ids`` (pending reservation semantics — no actual usage yet).

    A claim whose ``host_reservation_id`` already appears in
    ``snapshot.reservations`` is skipped: the host-side headroom term now
    accounts for it, so counting it again would shrink the device for
    nothing. Claims older than the cold-start TTL
    (``model_pull_timeout_s + host_start_timeout_s + 600``) are skipped as
    leaked. Net effect: the claim covers exactly the window between
    "control decided" and "the host's snapshot reflects it" — the
    double-booking window spec §6 is about.
    """
    from app.config import settings

    claims = await get_host_gpu_claims(host_id)
    if not claims:
        return {}
    host_reservation_ids = {r.id for r in snapshot.reservations}
    cutoff_s = settings.model_pull_timeout_s + settings.host_start_timeout_s + 600
    now = datetime.now(timezone.utc)

    per_device: dict[int, float] = {}
    for claim in claims.values():
        if claim.get("host_reservation_id") in host_reservation_ids:
            continue
        at = claim.get("at")
        if at:
            try:
                age = (now - datetime.fromisoformat(at)).total_seconds()
            except (TypeError, ValueError):
                age = 0.0
            if age > cutoff_s:
                continue
        try:
            vram_gb = float(claim.get("vram_gb") or 0)
            gpu_ids = [int(x) for x in (claim.get("gpu_ids") or [])]
        except (TypeError, ValueError):
            continue
        if not gpu_ids or vram_gb <= 0:
            continue
        for idx in gpu_ids:
            per_device[idx] = per_device.get(idx, 0.0) + vram_gb
    return per_device
