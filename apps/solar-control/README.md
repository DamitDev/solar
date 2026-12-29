# Solar Control

A coordinator for multiple solar-host instances with OpenAI-compatible API gateway. Supports multiple backend types including llama.cpp and HuggingFace models.

## Features

- **Stateless, multi-replica ready** - Host connection state and endpoint auth cache in Redis; no in-process state
- **Multi-backend support** - Route to llama.cpp, HuggingFace Causal LM, Classification, and Embedding models
- Manage multiple solar-host instances via Socket.IO (/hosts namespace)
- OpenAI-compatible API gateway with model routing
- **Classification endpoint** - Custom `/v1/classify` endpoint for sequence classification models
- Model alias resolution (exact match; optional prefix fallback)
- Host-aware, model-size-weighted load balancing (prefers free hosts; otherwise chooses lowest active parameter load; round-robin tiebreaker)
- **Endpoint-aware routing** - Routes requests only to instances that support the requested endpoint
- **Multi-tenant API** - Create multiple API endpoints with individual keys, tracked usage stats
- **WebUI Socket.IO namespace** - `/webui` for dashboard: real-time host/instance status, gateway events, pending host approval
- **Pending host approval** - Hosts register first; management API lists and approves/rejects before they join the pool
- Transparent authentication handling (endpoint API keys for gateway; management API key for WebUI and admin routes)
- **WebSocket log aggregation**
- **WS-first host telemetry (S-050)** — hosts push the full resource snapshot with `host_health`; control serves it cache-first from Redis (`solar:hosts:snapshots`) with HTTP proxying as the degraded fallback (`snapshot_source: ws | http | none`)
- **Model pull progress (S-051)** — `GET /api/pulls` exposes the latest pull progress per (host, source_uri); the reconciler's cold-start actions wait with progress-aware bounds instead of a raw timeout
- **Drift-safe intents (S-049)** — backend comparison is JSON-structural with host-mirrored coercion; a churn circuit breaker turns an unsettled spec into a recorded `BackendDriftUnsettled` error
- **Intent validation (S-052)** — accelerator vocabulary with aliases, per-backend field ownership, device contract, and fleet-aware advisory warnings that never block an edit
- **Virtual models (S-060)** — stable public model names with an ordered failover target list and a guaranteed context/capability contract
- Docker support with automatic database migrations

## Supported Backend Types

| Backend | Endpoints |
|---------|-----------|
| **llama.cpp** | `/v1/chat/completions`, `/v1/completions`, `/v1/models` |
| **HuggingFace Causal** | `/v1/chat/completions`, `/v1/completions`, `/v1/models` |
| **HuggingFace Classification** | `/v1/classify`, `/v1/models` |
| **HuggingFace Embedding** | `/v1/embeddings`, `/v1/models` |
| **Reranker** | `/v1/rerank`, `/v1/models` |

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file or set environment variables:

```bash
MANAGEMENT_API_KEY=your-management-api-key-here
HOST=0.0.0.0
PORT=8000
DATABASE_URL=postgresql://solar:solar@localhost:5432/solar_gateway
REDIS_URL=redis://localhost:6379/0
# REDIS_SOCKET_TIMEOUT_S=5
ENDPOINT_CACHE_SECRET=
RATE_LIMIT_ENABLED=true
RATE_LIMIT_RPM=300
MODELS_CACHE_TTL_S=5
MODELS_FANOUT_CONCURRENCY=8
MODELS_FANOUT_TIMEOUT_S=2
STATUS_RESPONSE_CACHE_TTL_S=10
STATUS_STALE_MAX_AGE_S=300
STATUS_READER_WAIT_S=5
STATUS_REFRESH_TIMEOUT_S=60
TRUSTED_PROXY_CIDRS=10.42.0.0/16,127.0.0.1/32
```

- **MANAGEMENT_API_KEY** - Required for WebUI and management API (host approval, endpoints, gateway stats). Sent as `X-API-Key` or `Authorization: Bearer <key>` (or via Socket.IO `auth` for the `/webui` namespace).
- **DATABASE_URL** - PostgreSQL connection string. Stores hosts, API endpoints, and gateway request logs.
- **REDIS_URL** - Required. Used for host connection state (sid-to-host, instances, pending hosts), endpoint API key cache, and routing state. Enables stateless operation and multiple replicas.
- **REDIS_SOCKET_TIMEOUT_S** - Optional per-command socket timeout in seconds for the shared Redis client. Unset (default) leaves command waits unbounded: the reconcile leases already bound their own round trips with `asyncio.wait_for`, and a finite value applies to every Redis caller (instance map, registry, drain stalls, rate limiter), turning a slow-but-successful command into `redis.exceptions.TimeoutError`.
- **ENDPOINT_CACHE_SECRET** - HMAC key for hashing API keys inside the endpoint-cache Redis key names (IT Sec #97). Must be identical on every replica, or hashed lookups miss and fall back to Postgres. Unset falls back to a constant — set a real secret in every environment.
- **RATE_LIMIT_ENABLED** / **RATE_LIMIT_RPM** - Per-key request rate limit on `/v1` and `/cursor/v1` (fixed 60 s window in Redis). Default 300 requests/minute; the management key is exempt. Fails open when Redis is unavailable.
- **MODELS_CACHE_TTL_S** - In-process TTL for the aggregated `/v1/models` payload. A short TTL removes the backend fan-out from the hot path; a registry change shows up within the TTL. Default 5 seconds.
- **MODELS_FANOUT_CONCURRENCY** / **MODELS_FANOUT_TIMEOUT_S** - Bounded parallel fan-out for the models list: at most N backend probes at once, each bounded by the timeout. A failed or slow alias falls back to its alias entry instead of stalling the list. A value above 8 is clamped to 8 at use: the probe DNS HTTP lane admits 8 registry polls + 8 fan-out probes + 8 reconnect posts + 8 last-generation probes.
- **STATUS_RESPONSE_CACHE_TTL_S** - In-process TTL for the full public `/api/status` response; a status-message write invalidates it explicitly. Default 10 seconds.
- **STATUS_STALE_MAX_AGE_S** - A `/api/status` előző payloadja a `STATUS_RESPONSE_CACHE_TTL_S` lejárta után legfeljebb ennyi másodpercig szolgálható ki friss `generated_at`-tel; efölött a payload már nem számít élőnek, ezért a rebuild hibája (timeout is) 5xx-ként jut el a felületig (a „The status API is unreachable” riasztás), ahelyett hogy egy hosszú kiesés alatt 200-at adna utolsó jó adatokkal. Az ilyen olvasó a rebuildet várja, mint egy hideg olvasó. Alapértelmezés: 300 másodperc.
- **STATUS_READER_WAIT_S** - A `/api/status` olvasó legfeljebb ennyi másodpercet vár a lejárt válasz megosztott újraépítésére; utána a korábbi payloadot kapja meg friss `generated_at`-tel, miközben a rebuild tovább fut és eredményét a következő olvasó kapja meg. A rebuild közben érkező olvasók is a korábbi payloadot kapják; hideg olvasónak nincs mihez visszaesnie, az a rebuildet várja. Egy `STATUS_STALE_MAX_AGE_S`-nél öregebb payloadot senki sem kap meg, az ilyen olvasó a rebuildet várja. Alapértelmezés: 5 másodperc.
- **STATUS_REFRESH_TIMEOUT_S** - Egy megosztott `/api/status` rebuild felső korlátja másodpercben: a beragadó build ezen a határon ugyanúgy elbukik, mint bármely más hiba, ilyenkor a korábbi payload marad kiszolgálva (legfeljebb `STATUS_STALE_MAX_AGE_S`-ig a lejárata után), a következő olvasó pedig újrapróbálja. Alapértelmezés: 60 másodperc.
- **TRUSTED_PROXY_CIDRS** - Comma-separated proxy CIDRs whose `X-Forwarded-For` is trusted for the real client IP. Default `10.42.0.0/16,127.0.0.1/32` (the ingress pods plus the cursor proxy's loopback self-call); a header from anywhere else is ignored.

Gateway API keys are managed through the multi-tenant endpoint system (see `/api/endpoints`).

## Running Natively

```bash
# Run database migrations first
./migrate.sh

# Start the server (ASGI app; Socket.IO and HTTP on same port)
uvicorn app.main:sio_asgi_app --host 0.0.0.0 --port 8000 --reload
```

## Running with Docker

```bash
# Build and start with docker-compose
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

The container entrypoint automatically runs Alembic database migrations before starting the application. PostgreSQL and Redis healthchecks ensure the app only starts after both services are ready.

## Database Migrations

Schema changes are managed with [Alembic](https://alembic.sqlalchemy.org/). SQLAlchemy table models live in `app/database/tables.py`.

```bash
# Apply all pending migrations (runs automatically on container start)
python -m alembic upgrade head

# Check current revision
python -m alembic current

# Create a new migration after modifying tables.py
python -m alembic revision --autogenerate -m "description of change"
```

Migration files are in `app/database/migrations/versions/` and follow a `NNNN_description.py` naming convention.

## Virtuális modellek (S-060)

A virtuális modellek egy fix, nyilvános modellnevet adnak a klienseknek, amely mögött
rendezett céllista (igazi registry aliasok) áll. A gateway a célokat sorban próbálja:
az első kiszolgálja, amelyik élő példánya igazolja a virtuális modell **kontraktját** —

- `context_size` — minimális kontextusablak (token), amit minden példánynak teljesíteni kell
- `capabilities` — kötelező képességek (pl. `multimodal`), a host által jelentett lista alapján

Ha egy cél nincs elindítva vagy nem teljesíti a kontraktot, a kérés a következő célhoz
megy; ha egyik sem jó, a válasz `503`, célonkénti okkal. A `/v1/models` lista minden
virtuális modellt is behirdet (`owned_by: "solar-virtual"`) a deklarált kontextussal és
képességekkel, így a kliens oldalon is ellenőrizhető a kontrakt.

Ha egy cél nem jelent kontextusméretet (pl. régebbi solar-host SGLang példány), a
kontrakt nem *igazolható*: a cél `unverified` jelöléssel továbbra is kiszolgál
(sárga chip a WebUI-n), a routing nem blokkol — ellenben egy * ellentmondó* mérettel,
amely továbbra is kemény kihagyás.

Kezelés a WebUI **Virtual Models** oldalán, vagy az API-n keresztül:

- `GET /api/virtual-models` — lista, élő célállapotokkal (`satisfied` / `missing` / `violating: …`)
- `POST /api/virtual-models` — létrehozás (név, rendezett `targets`, opcionális `contract`);
  még nem futó cél csak figyelmeztetés, de a nevek ütközése (pontos vagy előtag-egyezőség
  egy valós aliassal) `422`
- `PUT /api/virtual-models/{name}` — módosítás (teljes csere a megadott mezőkön)
- `DELETE /api/virtual-models/{name}` — törlés; a mögöttes modellekhez nem nyúl

## API Endpoints

### Host Management

- `GET /api/hosts` - List all solar-hosts
- `POST /api/hosts` - Register a new solar-host (or create with approved config)
- `GET /api/hosts/{host_id}` - Get host details
- `DELETE /api/hosts/{host_id}` - Remove a solar-host
- `GET /api/hosts/{host_id}/instances` - Get instances from a host
- `POST /api/hosts/refresh-all` - Refresh all hosts (reconnect and sync instances)

### Host Draining (Maintenance)

- `POST /api/hosts/{host_id}/drain` - Take a host out of service. Returns `202` with the drain status, or `409` with a `blockers` list when the preflight refuses (a running manually created instance, or an active training job step). Idempotent
- `DELETE /api/hosts/{host_id}/drain` - Cancel a drain or return a drained host to service
- `GET /api/hosts/{host_id}/drain` - Drain progress: `drain_state`, `managed_remaining`, `manual_running`, per-replica `blocked_reason`, and the preflight `blockers`

A drain marks the host `draining` in the database, which excludes it from placement and from new manual instances (`409`). The reconciler then evacuates the intent-managed replicas, one migration per tick, deleting each source instance once its replacement is up, and the host becomes `drained` once nothing managed and nothing running remains. A replica with no eligible target keeps serving and the drain waits — serving capacity is never dropped to finish a drain. See `training-platform-project/docs/specs/host-draining.md`.

### Declarative Intents

- `GET /api/intents` - List intents (filters: `alias`, `priority`, `phase`, `limit`, `offset`)
- `POST /api/intents` - Submit an intent; solar-control chooses the hosts
- `GET /api/intents/{intent_id}` - Intent spec and status (replica set, conditions, rollout progress)
- `PUT /api/intents/{intent_id}` - Replace the spec. Full-replace semantics: an omitted field is reset to its default, so send a complete spec. `alias` is immutable (`422`), and the reconciler converges the change under the strategy in the new spec, abandoning any rollout that was in flight
- `DELETE /api/intents/{intent_id}` - Delete the intent and stop its instances; `?orphan=true` leaves them running with the ownership markers cleared

A rollout that cannot bring its replacement up on the intended host tries the next eligible host, and holds with the reason in `status.strategy_progress.message` and `status.last_error` when there is none — retried with backoff rather than every tick. An instance the host refuses to start is deleted, so a retry never leaves dead instances behind; a start the host never answers is left alone instead, since it is probably still coming up. An edit whose replicas could not be read (unreachable host) stays pending in `status.spec_changed_at` instead of being reported as rolled out.

`resources.gpu_count` (S-058) declares how many GPUs a replica needs; `vram_gb` is the **per-GPU** footprint. The count must agree with what the backend implies (`tp_size` for `sglang`; `tensor_parallel_size` × `pipeline_parallel_size` for `vllm`, each defaulting to 1; `devices`/`tensor_split` for `llamacpp`) and cannot exceed 1 for `huggingface_*` — disagreements are 422. Physical device selection is automatic: on a host with per-device telemetry the reconciler bin-packs exactly `gpu_count` devices (most free first), reserves them, pins the instance to them (`CUDA_VISIBLE_DEVICES` on the host), and re-derives the set on migration/evacuation targets. Hosts without telemetry keep the aggregate path unchanged.

See `training-platform-project/docs/specs/deployment-intent.md`.

### Pending Host Approval (Management API)

- `GET /api/hosts/pending` - List hosts awaiting approval
- `POST /api/hosts/pending/{pending_id}/approve` - Approve and add host (body: name, url)
- `POST /api/hosts/pending/{pending_id}/reject` - Reject pending host

Hosts connect via Socket.IO to the `/hosts` namespace; they appear in pending until approved via these endpoints. The WebUI uses the same management API key for Socket.IO and REST.

### API Endpoint & Key Management

Endpoints are the tenant boundary (ownership, model scoping, telemetry); API keys are many-to-one credentials beneath them. Model scoping is fnmatch globs over registry aliases: a scoped endpoint only ever sees (and can be routed to) the aliases its `model_patterns` match.

- `GET /api/endpoints` - List endpoints (each with `key_count` and model scope)
- `POST /api/endpoints` - Create an endpoint (no key generated; add keys via `/api/api-keys`)
- `POST /api/endpoints/preview-models` - Live alias preview for `{serve_all_models, model_patterns}`
- `GET /api/endpoints/{id}` - Endpoint details (with key count)
- `GET /api/endpoints/{id}/keys` - List keys for an endpoint
- `GET /api/endpoints/{id}/models` - Aliases this endpoint currently serves
- `PUT /api/endpoints/{id}` - Update (incl. `serve_all_models` / `model_patterns`)
- `DELETE /api/endpoints/{id}` - Delete endpoint (cascades its keys)
- `GET /api/endpoints/{id}/usage` - Get usage statistics

API keys (flat `/api/api-keys`):

- `GET /api/api-keys?endpoint_id=` - List all keys (or filter by endpoint)
- `POST /api/api-keys` - Create a key (endpoint_id + name; returns full key once)
- `PUT /api/api-keys/{id}` - Rename / toggle `enabled` / reassign `endpoint_id`
- `POST /api/api-keys/{id}/rotate` - Replace the key material (returns it once)
- `DELETE /api/api-keys/{id}` - Delete a key

Both routers invalidate the Redis endpoint cache and emit `endpoints_update` / `api_keys_update` Socket.IO events on mutation.

### OpenAI Gateway

- `POST /v1/chat/completions` - Chat completions (routed by model)
- `POST /v1/completions` - Text completions (routed by model)
- `GET /v1/models` - List all available models

### Classification Gateway

- `POST /v1/classify` - Text classification (routed by model to HuggingFace Classification instances)

### Embeddings Gateway

- `POST /v1/embeddings` - Text embeddings (routed by model to HuggingFace Embedding instances)

### Rerank Gateway

- `POST /v1/rerank` - Rerank documents against a query (routed by model to reranker instances)

### Gateway Monitoring

- `GET /api/gateway/stats` - Request statistics with per-model and per-host breakdowns
- `GET /api/gateway/requests` - Paginated request history with filtering
- `GET /api/gateway/events/recent` - Recent routing events (errors, reroutes)

### Model Management

- `GET /api/models/availability` - Which models exist on which hosts
- `POST /api/models/distribute` - Distribute (pull) a model to target hosts from its authoritative source

### Resource Queries

- `GET /api/resources` - Aggregated cluster-wide view of host capacity, workloads, and reservations. Supports filters: `role`, `gpu_type`, `min_available_vram_gb`, `min_available_ram_gb`. Each host entry includes finer details for the resource dashboard (U-004): `instances` (inference workload list with aliases), `reservations` (per-reservation details with owner `job_id`, requested vs actual), `*_training_used_gb` (the portion of in-use capacity consumed by active training job steps), and — on hosts reporting per-device telemetry — a `gpus` list (S-058: `index`, `name`, `total_gb`, `used_gb`, `available_gb`) plus `gpu_ids` on each instance and reservation. `snapshot_source` reports where the entry came from: `ws` (the Redis read model fed by `host_health`), `http` (the degraded per-host proxy), or `none`
- `GET /api/pulls` - Latest model pull progress per `{host_id}|{source_uri}` (S-051), so a client that loads mid-download renders it without waiting for the next `pull_progress` event. Each value is `{"at": <iso8601>, "data": {source_uri, phase, bytes_done, bytes_total, speed_bps}}`; `bytes_total` is `null` for `huggingface://` sources, whose size is not known up front. Doubles as the pruner for the hash, which has no TTL: finished pulls are dropped after `PULL_PROGRESS_TERMINAL_GRACE_S`, and unfinished ones once the host has been silent for well past `PULL_PROGRESS_STALE_AFTER_S` (a host that dies mid-pull never sends a terminal event)

### Instance Proxy (via solar-control to host)

- `POST /api/hosts/{host_id}/instances` - Create an inference instance
- `PUT /api/hosts/{host_id}/instances/{instance_id}` - Update instance configuration
- `DELETE /api/hosts/{host_id}/instances/{instance_id}` - Delete an instance

- `POST /api/hosts/{host_id}/instances/{instance_id}/start` - Start instance
- `POST /api/hosts/{host_id}/instances/{instance_id}/stop` - Stop instance
- `POST /api/hosts/{host_id}/instances/{instance_id}/restart` - Restart instance
- `GET /api/hosts/{host_id}/instances/{instance_id}/state` - Get runtime state
- `GET /api/hosts/{host_id}/instances/{instance_id}/logs` - Get recent logs

## Authentication

- **Gateway requests** (e.g. `/v1/chat/completions`, `/v1/embeddings`) use **API keys** (created via `/api/api-keys`, each bound to one endpoint). Send as `X-API-Key` or `Authorization: Bearer <key>`. The management key also works for gateway requests and is unrestricted.
- **Management and WebUI** use **MANAGEMENT_API_KEY**: management REST routes and the Socket.IO `/webui` namespace. WebUI clients can send the key in Socket.IO `auth.api_key` or the reverse proxy can inject `X-API-Key` / `Authorization` on the upgrade request.

Solar-control handles authentication to solar-hosts transparently using stored credentials. Endpoint API keys are cached in Redis (key → endpoint + key id) with TTL and invalidation on create/update/delete; each successful request also stamps the key's `last_used_at` (throttled).

## Socket.IO Namespaces

- **/hosts** - Solar-host instances connect here. They register, send heartbeat and instance updates; control stores connection state in Redis.
- **/webui** - Dashboard clients connect here. Authenticated with MANAGEMENT_API_KEY (via `auth.api_key` or proxy-injected headers). Receives `initial_status`, host/instance updates, gateway events, and pending host list.

## Example Host Registration

After a host is approved (or when creating directly via management API):

```json
{
  "name": "GPU Server 1",
  "url": "http://192.168.1.100:8001",
  "api_key": "host-specific-api-key"
}
```

## Gateway Usage Examples

### Chat Completions (llama.cpp or HuggingFace Causal)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "X-API-Key: your-endpoint-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3:8b",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Text Classification (HuggingFace Classification)

```bash
curl http://localhost:8000/v1/classify \
  -H "X-API-Key: your-endpoint-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "classifier:deberta",
    "input": "This product is amazing! I love it."
  }'
```

**Classification Response:**

```json
{
  "id": "clf-abc123",
  "object": "classification",
  "model": "classifier:deberta",
  "choices": [
    {
      "index": 0,
      "label": "positive",
      "score": 0.9876
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "total_tokens": 12
  }
}
```

### Batch Classification

```bash
curl http://localhost:8000/v1/classify \
  -H "X-API-Key: your-endpoint-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "classifier:deberta",
    "input": [
      "This is great!",
      "This is terrible."
    ]
  }'
```

### Text Embeddings (HuggingFace Embedding)

```bash
curl http://localhost:8000/v1/embeddings \
  -H "X-API-Key: your-endpoint-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embed:minilm",
    "input": "Hello, world!"
  }'
```

**Embedding Response:**

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.0123, -0.0456, 0.0789],
      "index": 0
    }
  ],
  "model": "embed:minilm",
  "usage": {
    "prompt_tokens": 4,
    "total_tokens": 4
  }
}
```

### Batch Embeddings

```bash
curl http://localhost:8000/v1/embeddings \
  -H "X-API-Key: your-endpoint-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embed:minilm",
    "input": [
      "First text to embed",
      "Second text to embed"
    ]
  }'
```

## Routing Behavior

Solar-control automatically routes requests based on:

1. **Model alias** - Matches the `model` field to instance aliases
2. **Endpoint support** - Only routes to instances that support the requested endpoint
3. **Load balancing** - Prefers idle instances; distributes load based on model size

For example:
- A `/v1/chat/completions` request will only route to llama.cpp or HuggingFace Causal instances
- A `/v1/classify` request will only route to HuggingFace Classification instances
- A `/v1/embeddings` request will only route to HuggingFace Embedding instances

The gateway automatically discovers which endpoints each instance supports when the model registry is refreshed.

## Host DNS resolution

Host health probes and the gateway's host HTTP polling resolve hostnames on a dedicated, bounded resolver instead of the event loop's shared `getaddrinfo` pool. Probe lookups and HTTP polls use separate DNS lanes, and in-flight lookups are deduplicated per lane: concurrent callers in one lane share a single `getaddrinfo` call, so a probe lookup and an HTTP poll for the same name can run two concurrent lookups (an HTTP poll must not queue behind a slow probe lookup). The result cache is shared by both lanes and keyed by hostname and address family, so the per-lane split costs at most one duplicate lookup per name and family per cache TTL.

## Project Structure

```
app/
  config.py              # Settings (pydantic-settings)
  auth.py                # API key authentication middleware
  gateway.py             # Request routing and load balancing
  main.py                # FastAPI + Socket.IO app assembly
  models/                # Pydantic domain models
    host.py              #   Host, HostStatus, MemoryInfo
    openai.py            #   OpenAI-compatible request/response models
    socketio.py          #   Socket.IO event payload models
  database/
    tables.py            # SQLAlchemy declarative table models
    connection.py        # Async engine + session factory
    hosts.py             # Host CRUD
    endpoints.py         # API endpoint CRUD
    logs.py              # Buffered gateway event logging
    migrations/          # Alembic migrations
      env.py
      versions/          # Migration scripts (0001_initial_schema.py, ...)
  redis_state/           # Redis-backed shared state
    connection.py        # Redis client
    hosts.py             # Socket.IO connection tracking
    registry.py          # Model-to-instance registry
    routing.py           # Active request counts, weights, round-robin
    health.py            # Instance health TTLs
  routes/
    openai.py            # /v1/* gateway routes
    management/          # /api/* admin routes
      hosts.py           #   Host management + instance proxy
      endpoints.py       #   API endpoint management
      gateway.py         #   Gateway stats and request history
      models.py          #   Model availability and distribution
      resources.py       #   Aggregated cluster resource queries
  services/              # Shared business logic
    migration.py         #   Instance migration orchestrator
  socketio_app/
    server.py            # Socket.IO server setup
    host_handlers.py     # /hosts namespace handlers
    webui_handlers.py    # /webui namespace handlers
```
