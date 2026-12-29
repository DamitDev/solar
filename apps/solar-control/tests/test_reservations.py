"""Tests for reservation coordinator (S-038)."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from app.models import DrainState, Host, HostStatus
from app.models.reservation import (
    ReservationRequest,
    ReservationResponse,
)
from app.services.migration import InstanceClaimBusy, InstanceClaimLost
from app.services.reconcile_lease import RedisLease
from app.services.reservation import release_reservation, reserve_resources

# ── Fixtures ────────────────────────────────────────────────────


@pytest.fixture
def host_gpu() -> Host:
    return Host(
        id="h-gpu",
        name="GPU Node",
        url="http://gpu:8000",
        api_key="k",
        status=HostStatus.ONLINE,
        gpu_type="nvidia_cuda",
        roles=["training"],
    )


@pytest.fixture
def host_gpu2() -> Host:
    return Host(
        id="h-gpu2",
        name="GPU Node 2",
        url="http://gpu2:8000",
        api_key="k",
        status=HostStatus.ONLINE,
        gpu_type="nvidia_cuda",
        roles=["training"],
    )


@pytest.fixture
def reservation_request() -> ReservationRequest:
    return ReservationRequest(
        requester="supernova",
        job_id="job-001",
        vram_gb=20.0,
        ram_gb=64.0,
        workload_type="training",
        priority="production",
        host_roles=["training"],
    )


def _snap(
    host: Host,
    *,
    vram_avail=80.0,
    ram_avail=200.0,
    disk_avail=500.0,
):
    from app.models import HostResourceSnapshot

    return HostResourceSnapshot(
        host_id=host.id,
        host_name=host.name,
        url=host.url,
        status=host.status,
        roles=host.roles or [],
        gpu_type=host.gpu_type,
        reachable=True,
        vram_total_gb=80.0,
        vram_available_gb=vram_avail,
        ram_total_gb=256.0,
        ram_available_gb=ram_avail,
        disk_total_gb=1000.0,
        disk_available_gb=disk_avail,
        running_instance_count=0,
    )


# ── reserve_resources ───────────────────────────────────────────


@pytest.mark.anyio
async def test_reserve_happy_path(host_gpu, reservation_request):
    """Simple reservation succeeds when capacity is available."""
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu])
        mock_fetch.return_value = _snap(host_gpu)
        mock_reserve.return_value = {
            "reservation_id": "host-res-1",
            "expiration": "2026-08-01T00:00:00Z",
        }
        mock_store.return_value = None
        mock_host_store.get_host_instances = AsyncMock(return_value=[])

        result = await reserve_resources(reservation_request)

        assert isinstance(result, ReservationResponse)
        assert result.host_id == "h-gpu"
        assert result.host_name == "GPU Node"
        assert result.migrated is False
        assert result.vram_gb == 20.0
        assert result.ram_gb == 64.0
        mock_reserve.assert_called_once()


@pytest.mark.anyio
async def test_reserve_uses_host_resolved_gpu_ids(host_gpu, reservation_request):
    """The host's echoed gpu_ids win over control's (possibly None) guess.

    The snapshot has no ``gpus`` list, so control's fit check runs on the
    aggregate path and sends no gpu_ids — the host L4-self-assigns and
    echoes ``[1]``. The response and the Redis record must carry the
    host's resolved set, not control's ``None``.
    """
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu])
        mock_fetch.return_value = _snap(host_gpu)
        mock_reserve.return_value = {
            "reservation_id": "host-res-1",
            "gpu_ids": [1],
        }
        mock_store.return_value = None
        mock_host_store.get_host_instances = AsyncMock(return_value=[])

        result = await reserve_resources(reservation_request)

        assert result.gpu_ids == [1]
        # Control passed no gpu_ids (aggregate snapshot) and the host answered.
        assert mock_reserve.call_args.kwargs["gpu_ids"] is None
        mock_store.assert_called_once()
        assert mock_store.call_args.kwargs["gpu_ids"] == [1]


@pytest.mark.anyio
async def test_reserve_no_hosts():
    """No hosts registered returns deterministic failure."""
    with patch("app.services.reservation.host_db") as mock_db:
        mock_db.get_all_hosts = AsyncMock(return_value=[])

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(
                ReservationRequest(
                    requester="test",
                    job_id="j1",
                    vram_gb=10.0,
                    host_roles=["training"],
                )
            )

        assert exc.value.status_code == 409
        failure = exc.value.detail
        assert failure["reason"] == "no_hosts"


@pytest.mark.anyio
async def test_reserve_insufficient_capacity(host_gpu, reservation_request):
    """Host exists but doesn't have enough VRAM."""
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.placement.host_store") as mock_host_store,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu])
        mock_fetch.return_value = _snap(host_gpu, vram_avail=5.0)
        mock_host_store.get_host_instances = AsyncMock(return_value=[])

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

        assert exc.value.status_code == 409
        failure = exc.value.detail
        assert failure["reason"] == "insufficient_capacity"
        assert failure["hosts_checked"] == 1


@pytest.mark.anyio
async def test_reserve_with_migration(host_gpu, host_gpu2, reservation_request):
    """When no host has capacity, migration frees capacity."""
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        # Both hosts have low VRAM initially — triggers migration path
        # host_gpu2 has VRAM for displaced instance but not enough RAM for the request
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=30.0, ram_avail=10.0),
            # After migration re-fetch: now host_gpu has capacity
            _snap(host_gpu, vram_avail=90.0, ram_avail=200.0),
        ]

        # host_gpu has a displaceable ephemeral instance
        mock_host_store.get_host_instances = AsyncMock(
            return_value=[
                {
                    "instance_id": "inst-ephem",
                    "config": {"alias": "old-model", "priority": "ephemeral"},
                    "vram_gb": 6,
                }
            ]
        )

        from app.models.migration import MigrationResult

        mock_migrate.return_value = MigrationResult(
            migration_id="mig-1",
            status="completed",
            source_host_id="h-gpu",
            source_host_name="GPU Node",
            target_host_id="h-gpu2",
            target_host_name="GPU Node 2",
            source_instance_id="inst-ephem",
            target_instance_id="new-inst",
            alias="old-model",
            model_source="repo://old:v1",
            priority="ephemeral",
        )

        mock_reserve.return_value = {"reservation_id": "host-res-1"}
        mock_store.return_value = None

        result = await reserve_resources(reservation_request)

        assert result.host_id == "h-gpu"
        assert result.migrated is True
        assert len(result.migrations) == 1
        assert result.migrations[0]["status"] == "completed"


@pytest.mark.anyio
async def test_reserve_does_not_displace_a_draining_host(
    host_gpu, host_gpu2, reservation_request
):
    """The S-038 no-candidate path must never migrate a draining host's replica."""
    host_gpu.drain_state = DrainState.DRAINING
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=30.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "insufficient_capacity"
    mock_migrate.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_does_not_migrate_onto_a_draining_target(
    host_gpu, host_gpu2, reservation_request
):
    """The fallback target loop must skip a draining host."""
    host_gpu2.drain_state = DrainState.DRAINING
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=30.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "insufficient_capacity"
    mock_migrate.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_rechecks_source_drain_after_initial_fetch(
    host_gpu, host_gpu2, reservation_request
):
    """A drain that starts after the first host fetch still blocks migration."""
    online = host_gpu.model_copy(update={"drain_state": None})
    draining = host_gpu.model_copy(update={"drain_state": DrainState.DRAINING})
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(
            side_effect=[[online, host_gpu2], [draining, host_gpu2]]
        )
        mock_fetch.side_effect = [
            _snap(online, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=10.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "insufficient_capacity"
    mock_migrate.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_rechecks_candidate_target_drain_after_snapshot_fetch(
    host_gpu, reservation_request
):
    """A drain that starts during snapshot gathering blocks the candidate path."""
    draining = host_gpu.model_copy(update={"drain_state": DrainState.DRAINING})
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
    ):
        mock_db.get_all_hosts = AsyncMock(side_effect=[[host_gpu], [draining]])
        mock_fetch.return_value = _snap(host_gpu)
        mock_host_store.get_host_instances = AsyncMock(return_value=[])

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "insufficient_capacity"
    mock_reserve.assert_not_awaited()
    mock_store.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_reports_busy_migration_claim_as_in_progress(
    host_gpu, host_gpu2, reservation_request
):
    """A held instance claim is reported as in progress, not evaluated."""
    holder = await RedisLease.acquire("solar:reconcile:instance:inst-ephem", 30)
    assert holder is not None
    try:
        with (
            patch("app.services.reservation.host_db") as mock_db,
            patch(
                "app.routes.management.resources._fetch_host_resource_snapshot"
            ) as mock_fetch,
            patch("app.services.reservation._call_host_reserve") as mock_reserve,
            patch("app.services.reservation._store_reservation") as mock_store,
            patch("app.services.placement.host_store") as mock_host_store,
        ):
            mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
            mock_fetch.side_effect = [
                _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
                _snap(host_gpu2, vram_avail=10.0, ram_avail=10.0),
            ]
            mock_host_store.get_host_instances = AsyncMock(
                side_effect=lambda hid: (
                    [
                        {
                            "instance_id": "inst-ephem",
                            "config": {
                                "alias": "old-model",
                                "priority": "ephemeral",
                            },
                            "vram_gb": 6,
                        }
                    ]
                    if hid == host_gpu.id
                    else []
                )
            )

            with pytest.raises(HTTPException) as exc:
                await reserve_resources(reservation_request)

        assert exc.value.status_code == 409
        assert exc.value.detail["reason"] == "migration_in_progress"
        assert exc.value.detail["migration_candidates"] == 0
        assert "in progress" in exc.value.detail["detail"]
        mock_reserve.assert_not_awaited()
        mock_store.assert_not_awaited()
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_reserve_counts_a_busy_migration_candidate_once(
    host_gpu, host_gpu2, reservation_request
):
    """A busy instance claim is one candidate, however many targets it has.

    The claim is per instance, not per target: the target loop must stop at
    the first InstanceClaimBusy instead of retrying the same instance against
    every candidate host and inflating the in-progress count.
    """
    host_gpu3 = host_gpu2.model_copy(
        update={"id": "h-gpu3", "name": "GPU Node 3", "url": "http://gpu3:8000"}
    )
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2, host_gpu3])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=10.0, ram_avail=10.0),
            _snap(host_gpu3, vram_avail=10.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )
        mock_migrate.side_effect = InstanceClaimBusy(
            "Instance 'inst-ephem' already has an action in progress"
        )

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "migration_in_progress"
    assert exc.value.detail["migration_candidates"] == 0
    assert (
        "1 migration candidate(s) are already in progress."
        in exc.value.detail["detail"]
    )
    mock_migrate.assert_awaited_once()
    mock_reserve.assert_not_awaited()
    mock_store.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_counts_a_loss_mid_migration_as_evaluated(
    host_gpu, host_gpu2, reservation_request
):
    """A claim lost after the migration started was an evaluated failure.

    ``_run_under_claim_watch`` may already have stopped or disowned the
    source, so reporting it as "already in progress" with zero candidates
    would hide an aborted destructive migration.
    """
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=10.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )
        mock_migrate.side_effect = InstanceClaimLost(
            "Lost the instance claim during migration of 'inst-ephem'; "
            "the operation was aborted"
        )

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "migration_insufficient"
    assert exc.value.detail["migration_candidates"] == 1
    assert "in progress" not in exc.value.detail["detail"]
    assert "Evaluated 1 migration candidates" in exc.value.detail["detail"]
    mock_migrate.assert_awaited_once()
    mock_reserve.assert_not_awaited()
    mock_store.assert_not_awaited()


@pytest.mark.anyio
async def test_reserve_counts_a_non_claim_409_as_evaluated_migration(
    host_gpu, host_gpu2, reservation_request
):
    """A 409 that is not the instance claim (e.g. active training) was evaluated."""
    training_refusal = HTTPException(
        status_code=409,
        detail=(
            "Source host 'GPU Node' has 1 active training job(s): job-1. "
            "Training jobs are non-migratable workloads."
        ),
    )
    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
        patch("app.services.reservation.execute_migration") as mock_migrate,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_gpu, host_gpu2])
        mock_fetch.side_effect = [
            _snap(host_gpu, vram_avail=5.0, ram_avail=10.0),
            _snap(host_gpu2, vram_avail=10.0, ram_avail=10.0),
        ]
        mock_host_store.get_host_instances = AsyncMock(
            side_effect=lambda hid: (
                [
                    {
                        "instance_id": "inst-ephem",
                        "config": {
                            "alias": "old-model",
                            "priority": "ephemeral",
                        },
                        "vram_gb": 6,
                    }
                ]
                if hid == host_gpu.id
                else []
            )
        )
        mock_migrate.side_effect = training_refusal

        with pytest.raises(HTTPException) as exc:
            await reserve_resources(reservation_request)

    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "migration_insufficient"
    assert exc.value.detail["migration_candidates"] == 1
    assert "in progress" not in exc.value.detail["detail"]
    mock_migrate.assert_awaited_once()
    mock_reserve.assert_not_awaited()
    mock_store.assert_not_awaited()


# ── release_reservation ─────────────────────────────────────────


@pytest.mark.anyio
async def test_release_reservation_success(host_gpu):
    """Release finds the reservation and proxies to the host."""
    with (
        patch("app.services.reservation._get_reservation") as mock_get,
        patch("app.services.reservation.host_db") as mock_db,
        patch("app.services.reservation._call_host_release") as mock_release,
        patch("app.services.reservation._remove_reservation") as mock_remove,
    ):
        mock_get.return_value = {
            "reservation_id": "res-1",
            "host_id": "h-gpu",
            "host_reservation_id": "host-res-1",
        }
        mock_db.get_host = AsyncMock(return_value=host_gpu)
        mock_release.return_value = {"status": "released"}
        mock_remove.return_value = None

        result = await release_reservation("res-1")

        assert result.released is True
        assert result.host_id == "h-gpu"


@pytest.mark.anyio
async def test_release_not_found():
    """Release with unknown reservation ID returns 404."""
    with patch(
        "app.services.reservation._get_reservation",
        return_value=None,
    ):
        with pytest.raises(HTTPException) as exc:
            await release_reservation("nonexistent")
        assert exc.value.status_code == 404


@pytest.mark.anyio
async def test_release_host_not_found():
    """Release when host no longer exists returns 404."""
    with (
        patch("app.services.reservation._get_reservation") as mock_get,
        patch("app.services.reservation.host_db") as mock_db,
    ):
        mock_get.return_value = {
            "reservation_id": "res-1",
            "host_id": "h-missing",
            "host_reservation_id": "host-res-1",
        }
        mock_db.get_host = AsyncMock(return_value=None)

        with pytest.raises(HTTPException) as exc:
            await release_reservation("res-1")
        assert exc.value.status_code == 404


# ── With GPU type filtering ─────────────────────────────────────


@pytest.mark.anyio
async def test_reserve_gpu_type_filter(reservation_request):
    """Only hosts with matching GPU type are candidates."""
    host_cuda = Host(
        id="h-cuda",
        name="CUDA",
        url="http://cuda:8000",
        api_key="k",
        status=HostStatus.ONLINE,
        gpu_type="nvidia_cuda",
        roles=["training"],
    )
    host_mps = Host(
        id="h-mps",
        name="MPS",
        url="http://mps:8000",
        api_key="k",
        status=HostStatus.ONLINE,
        gpu_type="apple_mps",
        roles=["training"],
    )

    req = ReservationRequest(
        requester="test",
        job_id="j1",
        vram_gb=10.0,
        host_roles=["training"],
        gpu_type="nvidia_cuda",
    )

    with (
        patch("app.services.reservation.host_db") as mock_db,
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot"
        ) as mock_fetch,
        patch("app.services.reservation._call_host_reserve") as mock_reserve,
        patch("app.services.reservation._store_reservation") as mock_store,
        patch("app.services.placement.host_store") as mock_host_store,
    ):
        mock_db.get_all_hosts = AsyncMock(return_value=[host_cuda, host_mps])
        mock_fetch.side_effect = [
            _snap(host_cuda),
            _snap(host_mps),
        ]
        mock_reserve.return_value = {"reservation_id": "hr-1"}
        mock_store.return_value = None
        mock_host_store.get_host_instances = AsyncMock(return_value=[])

        result = await reserve_resources(req)

        assert result.host_id == "h-cuda"
