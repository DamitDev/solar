# Request Concurrency Limiter Specification

| Field       | Value                              |
|-------------|------------------------------------|
| Issue       | #102                               |
| Status      | Implemented (2026-12-22)           |
| Created     | 2026-12-21                         |
| Depends on  | Gateway routing, API key auth      |
| Depended by | (none)                             |

## 1. Overview

The gateway previously had no rate limiting or concurrency control: any API key could issue unlimited concurrent requests, and the only load-shaping was the host-aware, size-weighted balancer. This specification defines policy-based concurrency limiting for `/v1` traffic and the WebUI management surface for it.

Three policies work together:

- **Group limits:** a named `concurrency_groups` entry carries a per-model map of positive integer limits, such as `{"core": 2, "wind": 5}`. API keys reference at most one group.
- **Key overrides:** each API key carries a per-model override map. A positive integer overrides the group limit for that model; an explicit `null` override means unlimited for that model.
- **Per-model ideal:** each model alias can have a maintainer-defined ideal concurrency, such as `core = 8`.

The effective limit for one request is resolved as **key override > group limit > unlimited**. Admission then applies two checks: a user-level limit from the effective policy and a model-level ideal with a zero-active first-request exception. Admission is performed by atomic Redis counters before the request enters the gateway routing context. Denied requests receive the usual OpenAI-style rate limit error with an explicit `CONCURRENCY:` marker.

The limiter is deliberately availability-first: Redis or policy-resolution failures fail open with a single warning per process, matching the existing per-key RPM limiter's stance. The admission counters use Redis TTLs as an idle-time backstop so a crashed replica's leaked counter is reaped once the key receives no admissions for one TTL.

## 2. Data model

### 2.1 Tables and columns

Migration `0014_add_concurrency_controls` (down revision `0013`) adds the following storage. The migration uses existence probes for tables, columns and indexes so it is safe to re-run on partially upgraded databases.

`concurrency_groups`:

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID | primary key, default `gen_random_uuid()` |
| `name` | text | not null, unique |
| `limits` | JSONB | not null, default `'{}'::jsonb`, map of trimmed alias to positive integer |
| `created_at` | timestamptz | not null, default `now()` |
| `updated_at` | timestamptz | not null, default `now()` |

`concurrency_ideals`:

| Column | Type | Constraints |
|---|---|---|
| `alias` | text | primary key, trimmed non-empty model alias |
| `ideal` | integer | not null, check `ideal > 0` |
| `created_at` | timestamptz | not null, default `now()` |
| `updated_at` | timestamptz | not null, default `now()` |

`api_keys` additions:

| Column | Type | Constraints |
|---|---|---|
| `concurrency_group_id` | UUID | nullable, foreign key to `concurrency_groups.id` with `ON DELETE SET NULL`, indexed as `ix_api_keys_concurrency_group_id` |
| `concurrency_overrides` | JSONB | not null, default `'{}'::jsonb`, map of trimmed alias to positive integer or `null` |

Deleting a concurrency group clears the group reference on every API key in it through the foreign key. Those keys then fall back to unlimited unless they hold per-key overrides.

### 2.2 Validation rules

- Group names are strings trimmed to non-empty values. Duplicate names are rejected with HTTP `409`.
- Model aliases are strings trimmed to non-empty values. A map with two aliases that collapse to the same trimmed alias is rejected.
- Group limits and ideals are positive integers. Booleans, zero, negative values, decimals and non-integers are rejected with HTTP `422`.
- API key overrides accept a positive integer or `null` (explicitly unlimited) for each alias.
- Alias configuration is free-form: ideals, group limits and overrides may name aliases that are not currently registered or deployed. They simply match nothing until that alias exists. There is no registry validation on write.
- API key create defaults to no group (`null`) and an empty override map. API key update is partial: omitted fields stay untouched; explicitly sending `concurrency_group_id: null` clears the group; an override map replaces the previous map when provided, and an empty map clears overrides; sending `null` for the override map itself is rejected with `422`; referencing an unknown group returns `404`.

### 2.3 Ordering and timestamps

Group lists are ordered by name. Ideal lists are ordered by alias. Group and ideal records carry creation and update timestamps returned in UTC ISO form through the Pydantic API models.

## 3. Effective limit resolution

For one request, the gateway resolves a pair `(ideal, user_limit)`:

- `ideal`: the `concurrency_ideals.ideal` value for the served alias, or `null` when no ideal is configured. A `null` ideal disables the model-level check.
- `user_limit`: resolved for the served alias from the API key's override map and its referenced group's limits:

| Key override for alias | Group limit for alias | Effective user limit |
|---|---|---|
| positive integer | any | key override |
| `null` | any | `null` (unlimited) |
| absent | positive integer | group limit |
| absent | absent | `null` (unlimited) |

When the request has no API key identity, such as management-key traffic on `/v1`, `user_limit` is `null`; the request still uses the alias ideal through the shared `anonymous` actor bucket. A missing API key row or a missing referenced group is treated as having no overrides and no group, so the user limit is unlimited.

The resolved `(ideal, user_limit)` pair is cached in Redis under `solar:concurrency:policy:{actor}:{alias}` with a 30 second TTL. The actor is the API key id, or `anonymous` when no API key id is present. Every group, ideal and API key mutation invalidates the policy cache by scanning and deleting `solar:concurrency:policy:*`. Cache read failures, database lookup failures and invalid cache payloads fail open to `(null, null)` and log one warning per process. Cache write failures are logged once per process and ignored: the resolved `(ideal, user_limit)` pair is still returned and enforced.

## 4. Admission algorithm

### 4.1 Where admission happens

Admission is hooked into the gateway at a single point per request, before `request_start` is broadcast and before an active-registry entry or gateway log row is created:

- For non-streaming requests, `gateway.route_request` resolves and acquires a lease at the top of the request unless a lease was already supplied by the route handler.
- For streaming requests in `chat_completions` and `completions`, the route handler calls `gateway.admit` before constructing the streaming response. A denied streamed request therefore returns a real HTTP `429` instead of an already-started `200` SSE stream. The lease is passed into the stream and released when the response exits.
- `classify`, `embeddings`, `rerank` and `audio_transcriptions` use the same non-streaming admission path.
- The Cursor proxy reaches the same `/v1` handlers through its loopback forwarding path, so it inherits the same admission checks. Non-streaming Cursor requests pass an upstream denial through with its real `429` status; streaming Cursor requests return a `200` SSE stream whose denial arrives as an SSE `data:` error event, matching the cursor proxy's documented streaming-error behavior.

`gateway.admit` resolves the served alias using the same identity used by routing and the routing snapshot:

- A virtual model name resolves to the first available target alias; if no target is available because of routing reasons, admission is skipped (`null`) and the normal routing error path handles the request.
- A regular model name uses the same exact-then-prefix registry resolution as placement.
- If alias resolution fails or finds no alias, admission is skipped so the existing `404`/`503` behavior remains unchanged and no counter is touched. An alias-resolution failure is logged at warning level once per process, matching the limiter's other fail-open warnings; a missing alias is not a failure and logs nothing.

The admission actor is the API key id. If no API key identity exists, the actor is the shared `anonymous` bucket. The first-request exception described below applies per actor, so concurrent management-key requests share one anonymous actor.

Requests whose model cannot be resolved do not consume a slot. A request that is denied does not increment any counter and leaves no active-registry entry or gateway log row.

### 4.2 Checks and first-request exception

Admission evaluates the user-level check first, then the model-level check:

1. **User-level check:** if `user_limit` is configured and the actor's active count on the alias is at least `user_limit`, deny with reason `user_limit`.
2. **Model-level check:** if `ideal` is configured and the model's active count on the alias is at least `ideal` and the actor's active count is greater than zero, deny with reason `ideal`.
3. Otherwise admit the request.

Consequences:

- Below the ideal, requests are admitted normally, subject to the user-level limit.
- At or above the ideal, an actor with zero active calls on the model is still admitted for its first request. This prevents existing traffic from starving a fresh caller while still bounding how many additional calls an already-active caller can make.
- When both limits are `None`, every request is admitted.
- When both checks would deny, the user-level reason takes precedence and the error reports the user limit.

### 4.3 Walk-through with ideal = 8

| Step | Actor | Active before (model / actor) | Decision | Active after (model / actor) |
|---|---|---|---|---|
| 1 | `u1` | 0 / 0 | admit, below ideal | 1 / 1 |
| 2 | `u2` | 1 / 0 | admit, below ideal | 2 / 1 |
| 3 | `u3` | 2 / 0 | admit, below ideal | 3 / 1 |
| 4 | `u4` | 3 / 0 | admit, below ideal | 4 / 1 |
| 5 | `u5` | 4 / 0 | admit, below ideal | 5 / 1 |
| 6 | `u5` | 5 / 1 | admit, below ideal | 6 / 2 |
| 7 | `u5` | 6 / 2 | admit, below ideal | 7 / 3 |
| 8 | `u6` | 7 / 0 | admit, below ideal | 8 / 1 |
| 9 | `u6` | 8 / 1 | deny `ideal`: at ideal and actor already active | 8 / 1 |
| 10 | `u7` | 8 / 0 | admit first request despite at ideal | 9 / 1 |
| 11 | `u8` | 9 / 0 | admit first request despite above ideal | 10 / 1 |
| 12 | `u7` | 10 / 1 | deny `ideal`: at ideal and actor already active | 10 / 1 |

Releasing a lease decrements both the model and actor counters. A counter that reaches zero is deleted; releasing a missing key or an already-released lease is a no-op.

### 4.4 Redis counters and Lua atomicity

Two keys are maintained per tracked request:

- Model bucket: `solar:concurrency:model:{alias}`
- Actor bucket: `solar:concurrency:user:{alias}:{actor}`

Aliases containing colons are supported because live-load snapshots scan only the `solar:concurrency:model:` keys and strip that fixed `MODEL_PREFIX` with `removeprefix`; no user-key parsing or splitting on `:` is involved. Every admitted request sets both keys to expire after `COUNTER_TTL_S = 3600` seconds on admission. The TTL is longer than the 1860 second audio route timeout so a live request's lease cannot expire mid-flight. The TTL is an idle-time backstop: a leaked counter (a replica crash mid-request or a failed release) is reaped once the key receives no admissions for one TTL, and while the alias keeps receiving traffic a leaked increment persists.

Admission is executed as one Redis Lua `EVAL` script over the two keys. The script reads both counters, checks the user limit first, then the ideal with the zero-active exception, and only when allowed increments both keys and refreshes both TTLs. It returns the allowed flag, denial reason and the counters observed before any increment. The whole check-and-increment is one uninterruptible server-side step, so two concurrent requests from different replicas cannot both take the same last slot and a denied request cannot leave one counter incremented without the other.

Release is a separate Lua `EVAL` script over the same two keys. It decrements each existing positive counter, deletes the key when its value is 1, and never creates a missing key or drives a counter negative.

`list_model_active` scans the model-prefix keys, reads their values, drops missing and non-positive entries, strips the prefix and returns a sorted alias-to-count map. Policy cache keys use `solar:concurrency:policy:` and are not part of the admission counters.

### 4.5 Lease lifecycle and failure handling

A successful admission returns a `ConcurrencyLease` holding the alias, actor and store. The lease is released in a `finally` block around request handling. `release` is idempotent: calling it more than once only decrements once. Release runs through the isolated-task helper so a client disconnect or cancellation during stream cleanup cannot cancel the decrement; a release error is logged once per process and swallowed, with the counter TTL as the idle-time backstop.

Streaming responses are wrapped in a lease-aware streaming response. The lease is released when the response finishes or the client disconnects, and also when the stream generator exits because of an error. A stream that is never iterated still releases through the response wrapper.

If a client cancels while the atomic admission call is in flight, the admission runs in a shielded task; if it eventually succeeds, an orphan cleanup task releases the slot. This avoids both a lost increment and a permanent leak.

Policy resolution and admission failures fail open: an inactive lease is returned, no counter is incremented, and release is a no-op. A policy failure is distinguished from a legitimate unlimited policy at the resolver boundary so the gateway can apply the warning-once fail-open path consistently. A denied admission raises a `ConcurrencyLimitError` carrying the alias, reason, limit/ideal and observed active count.

## 5. Error contract

A concurrency denial returns HTTP `429` with:

- `Retry-After: 1`
- Content type and envelope matching the existing rate-limit error:
  `{"error": {"message": "CONCURRENCY: ...", "type": "rate_limit_error", "param": null, "code": "rate_limit_exceeded"}}`

The message begins with the explicit `CONCURRENCY:` marker:

- User-level denial: `CONCURRENCY: API key '<name-or-id>' is at its concurrency limit of <limit> for model <alias>`
- Model-level denial: `CONCURRENCY: model <alias> is at its ideal load of <ideal> concurrent requests`

The user-level message uses the key's display name when known, otherwise its id or `anonymous`. The model-level message uses the served alias and configured ideal. When both checks would deny, the user-level message is returned.

Because gateway streaming requests in `chat_completions` and `completions` are admitted before the streaming response is constructed, a denied `stream: true` gateway request returns a real `429` JSON error, not a `200` SSE stream with an error chunk. Non-streaming handlers catch the denial and map it through the same error helper. The Cursor proxy inherits the same admission checks through its `/v1` loopback hop: non-streaming Cursor requests pass the upstream denial status through (a real `429`), while streaming Cursor requests return a `200` SSE stream whose denial arrives as an SSE `data:` error event, per the cursor proxy's documented streaming-error behavior. Denied requests are rejected before `request_start`, so they do not create active-registry entries or gateway request log rows.

## 6. Management API

All concurrency management routes live under the existing management API router at `/api/concurrency` and require the management API key. Every group, ideal and API key mutation invalidates all cached concurrency policies after the database write.

### 6.1 Groups

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/api/concurrency/groups` | List groups ordered by name. |
| `POST` | `/api/concurrency/groups` | Create a group; `201` with the group, `409` duplicate name, `422` validation failure. |
| `GET` | `/api/concurrency/groups/{group_id}` | Fetch one group; `404` when missing. |
| `PUT` | `/api/concurrency/groups/{group_id}` | Partial update: omitted `name`/`limits` stay unchanged; supplied `limits` replaces the whole map; `409` duplicate name, `404` missing, `422` validation. |
| `DELETE` | `/api/concurrency/groups/{group_id}` | Delete a group; `404` missing; referenced API keys are set to no group; returns `{"message": ..., "id": ...}`. |

### 6.2 Ideals

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/api/concurrency/ideals` | List configured ideals. |
| `PUT` | `/api/concurrency/ideals/{alias:path}` | Upsert a positive ideal for a URL-decoded trimmed alias; the path converter accepts aliases containing slashes, such as a merged `owner/repo:tag` name; `422` invalid alias or ideal. Colon-containing aliases are URL-encoded by clients. |
| `DELETE` | `/api/concurrency/ideals/{alias:path}` | Delete an ideal; `404` when missing; returns `{"message": ..., "alias": ...}`. |

### 6.3 Live load

`GET /api/concurrency/load` returns:

```json
{
  "generated_at": "2026-12-22T00:00:00Z",
  "models": [
    {"alias": "core", "active": 3, "ideal": 8}
  ]
}
```

The model list is the sorted union of:

- aliases with active admission counters;
- aliases with configured ideals;
- aliases referenced in any group limits map;
- aliases present in the live routing registry with at least one instance.

`active` defaults to 0 when no counter exists and `ideal` is `null` when no ideal is configured. Every source lookup degrades independently on failure: active counters and ideals fall back to empty maps, registry and group-limit reads fall back to empty sets, each with a warning naming the source, so the remaining sources still render when one of them is unavailable.

### 6.4 API key fields

`POST /api/api-keys` accepts optional `concurrency_group_id` and `concurrency_overrides` fields. `PUT /api/api-keys/{key_id}` applies partial semantics: omission preserves the existing value, explicit `concurrency_group_id: null` clears the group, and any supplied override map replaces the existing map (an empty map clears overrides). An unknown group returns `404`; invalid override values return `422`. API key responses include both fields. API key create, update and delete invalidate the policy cache; key responses and `api_keys_update` events carry the new fields.

## 7. WebUI surfaces

### 7.1 `/concurrency` page

The WebUI adds a `/concurrency` route and a `Concurrency` navigation item using the `Timer` icon, active only on the exact `/concurrency` path. The page loads groups, ideals and live load on mount, provides a Refresh button, and polls `GET /api/concurrency/load` about every 3 seconds while mounted.

Page behavior:

- **Live model load:** a table per alias with active count, ideal value or `Unlimited`, and a status indicator (`At/above ideal` when `active >= ideal`, `No ideal` when ideal is null, otherwise `Below ideal`).
- **Per-model ideals:** rows from the load response with an editable positive-integer ideal input, Save and Remove actions, inline validation, per-row busy/disabled state and reload after mutations. A failed mutation displays the error without losing the page state.
- **Concurrency groups:** cards showing the group name and `alias: limit` chips, Edit and Delete actions, and a New group button. The group modal edits a name and per-model limits rows with alias suggestions, positive limit validation, duplicate/blank-row handling, add/remove controls and create/update payloads. Delete confirmation explains that keys in the group lose its limits and become unlimited unless they have per-key overrides.
- **Polling and errors:** hidden tabs skip poll ticks, overlapping load requests are skipped while one is in flight, stale responses are discarded by request sequence, successful polls clear poll-originated errors, and unmount clears the interval and invalidates in-flight requests. Initial load, poll and mutation errors render an alert banner with Retry; Retry is disabled while a full refresh is pending.
- **Loading states:** initial loading shows a spinner; empty model, ideal and group states explain what will appear.
- Rendered strings contain no internal issue identifiers, preserving the issue-reference guard used by the WebUI tests.

### 7.2 API key concurrency editor

`ApiKeyFormModal` extends the create and edit flows (not rotate) with a Concurrency section:

- A select choosing `No group (unlimited)` or one of the concurrency groups. Fetching groups is isolated: a fetch failure shows inline error text but leaves the form usable.
- Override rows with a model-alias input and a limit number input using the `Limit` placeholder. A blank limit sends an explicit `null` override (unlimited); a positive whole number is sent as an integer; blank alias/limit rows are ignored; duplicate aliases after trimming are rejected; invalid limits are rejected before submit.
- Create and update payloads include `concurrency_group_id` (`null` when no group is selected) and `concurrency_overrides` (empty map clears on edit). Rotate mode skips the concurrency section and does not fetch groups or load data.

### 7.3 Shared model alias input

Both the API key override rows and group limit rows use the shared `ModelAliasInput` component. It sources suggestions from the aliases in `GET /api/concurrency/load`, deduplicates and sorts them, opens a click/focus dropdown, allows selecting an option with the mouse or keyboard, and keeps manual alias entry available for aliases not currently in the load list.

The dropdown is rendered in a fixed-position portal anchored to the input so opening it never changes modal height or causes modal overflow. It measures available space against the nearest scrollable modal ancestor and the viewport, clamps width and height, opens upward when there is insufficient space below and the space above is larger, and shows at most six 32 px option rows (194 px maximum including border) with an internal scroll for longer lists. Its shadow is direction-aware: it is cast away from the input and uses negative spread so it does not cover the input. Keyboard behavior supports ArrowUp, ArrowDown, Home, End, Enter and Escape with `aria-activedescendant`; outside scroll and resize close the dropdown, while scrolling inside the dropdown list is preserved. Listeners are removed on close and unmount.

## 8. Deliberate decisions

- **Lua for admission and release.** The check-then-increment over two keys must be atomic across gateway replicas. Redis Lua `EVAL` executes the decision as one uninterruptible server-side step. `WATCH`/`MULTI`/`EXEC` retries would need more code and could spin under contention; pipelining provides no isolation. If Redis Cluster is introduced later, the model and actor keys will need a shared hash tag.
- **Served-alias bucket.** Counters use the served registry alias, matching how routing snapshots key model traffic and how group limits and ideals are configured. Virtual models admit under their selected target alias. If a virtual model's target fails over mid-request, the request keeps the initially admitted alias bucket until completion; this approximation is accepted.
- **Explicit null override.** A present `null` override means unlimited, allowing a key to opt out of a group limit for one model without removing the key from the group. An absent override inherits the group limit.
- **Anonymous traffic.** Management-key requests have no user limit, but still participate in the model ideal through one shared anonymous actor so the zero-active first-request rule has a consistent actor identity.
- **Fail-open limiter.** Policy resolution, Redis cache, Redis admission and lease-release failures never take down gateway traffic. Admission returns an inactive lease on failure, warnings are rate-limited to once per process, and the counter TTL is the idle-time backstop: a leaked counter is reaped once the key receives no admissions for one TTL, while a leaked increment persists as long as the alias keeps receiving traffic.
- **Admission before routing context.** Denied requests do not emit `request_start`, do not enter the active registry and do not create gateway request logs. Gateway streaming routes (`chat_completions`, `completions`) admit before returning the streaming response so gateway denials remain real 429 responses; a streaming Cursor request instead returns a 200 SSE stream whose denial arrives as an SSE `data:` error event.
- **Free-form alias configuration.** Admins may configure ideals and limits for aliases before the model is deployed; no registry lookup is required on write. This also leaves room for a future status-page view shaped per alias.
- **Live load source.** Admission counters are authoritative for the limiter and `/api/concurrency/load`. The WebUI polls the REST endpoint about every 3 seconds rather than adding a new WebSocket event; the existing routing snapshot `by_model_user` stays unchanged.
- **No new environment settings.** Counter TTL (3600 seconds) and policy cache TTL (30 seconds) are module constants. `app/config.py` and `docs/DEVELOPMENT.md` stay untouched while open PR #159 modifies them; promoting either value to a setting would be a small follow-up.
- **Shared alias dropdown UX.** Reusing one accessible, boundary-aware `ModelAliasInput` in both key overrides and group limits keeps alias entry consistent; suggestions are convenience only and manual entry is never blocked.

## 9. Out of scope

- Time-based or token-based limits (RPM/TPM), other than the existing per-key RPM limiter.
- Per-endpoint concurrency limits.
- Measuring load from instance logs or host telemetry; the gateway's admission counters are the single source.
- Notifications, alerts or auto-scaling based on concurrency load.
- Host-side changes or a new WebSocket event for concurrency load.
- A status-page view of per-alias ideals, which a future follow-up can build on this per-alias shape.

## 10. Operational notes and follow-ups

- The `solar-control` README API list is intentionally not updated in this change because open PR #140 modifies `apps/solar-control/README.md`. Add the `/api/concurrency/*` endpoints and API key fields after #140 merges.
- The concurrency integration test clears its own `solar:concurrency:*` Redis keys in a `finally` block. Once open PR #159 merges, add `solar:concurrency:` (and later `solar:concurrency:policy:`) to `_flush_volatile_redis` prefixes in the shared integration harness.
- Live end-to-end denial verification against a host/model stack is deferred when no running host/model stack is available; unit/route tests and the real-Redis integration tests exercise admission, policy resolution, 429 mapping and Lua atomicity.
