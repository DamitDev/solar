# Development Guide

Rövid útmutató azoknak, akik a monorepóban dolgoznak.

## uv alapok (conda-soknak)

A repo `uv`-t használ a Python függőségekhez. A legfontosabb parancsok:

```bash
uv sync              # lockfile alapján szinkronizálja a root .venv-t (workspace tagok)
uv run <cmd>         # parancs futtatása a workspace venv-jében
uv add <pkg>         # függőség hozzáadása az aktuális projekt pyproject-jéhez
uv lock              # lockfile újragenerálás
```

A workspace tagok (`apps/solar-control`, `apps/data-repository`) egy közös `.venv`-t
használnak a repo gyökerében. A `solar-host` és a `supernova-steps` saját venv-vel
dolgozik:

```bash
cd apps/solar-host && uv sync          # saját .venv (host)
cd apps/supernova-steps && uv sync     # saját .venv (steps, virtuális projekt)
```

## Quality gate-ek

Minden PR-nak zölden kell átmennie a saját app-ja quality gate-jén:

- **Python appok**: `ruff check` + `black --check` + `pytest` (a `make lint-<app>` /
  `make test-<app>` targetekkel).
- **solar-webui**: `eslint` + `prettier --check` (a `pnpm --filter solar-webui lint`
  script).
- **solar-control** érintő változásoknál a cross-service integration suite is fut
  (`make integration`, CI-ben az `integration-tests.yaml`).

## Hidegindítás és hibakeresés (S-049 – S-052)

Egy olyan modellhez, ami még nincs a hoston, az intent létrehozása annyi ideig tart,
ameddig a letöltés. Több GB esetén ez percek, és ez alatt **nem hiba**, ha az intent
`reconciling` állapotban áll:

- A host `pull_progress` eseményeket küld (fázis, letöltött bájtok, sebesség), amit a
  WebUI folyamatjelzőként mutat. A `GET /api/pulls` ugyanezt adja vissza annak a
  kliensnek, ami menet közben csatlakozott.
- A reconciler hidegindítós műveletei (CREATE / EVACUATE / MIGRATE) a
  `MODEL_PULL_TIMEOUT_S + HOST_START_TIMEOUT_S + 60` másodperces korláton belül
  várnak, nem a rövid 60 másodpercesen. Amíg a letöltés halad, a várakozás
  végigmegy; ha a host abbahagyja a jelentést, a művelet hamarabb feladja.
- A külső korláton belül van egy **belső korlát is**: a modell letöltése a
  resolverben `MODEL_PULL_TIMEOUT_S` (alapból 1800 s, azaz 30 perc) teljes
  időkorláttal fut, és ez a teljes letöltésre vonatkozik, nem a némaságra. Egy
  elég nagy modell elég lassú kapcsolaton tehát akkor is elbukhat 30 percnél,
  ha a letöltés végig haladt. Ilyenkor a `MODEL_PULL_TIMEOUT_S` megemelése a
  megoldás, nem az újrapróbálkozás.
- Ha egy hidegindítás úgy szakad meg, hogy a host közben még dolgozott, a hiba
  `recoverable` jelölést kap, és a WebUI-n sárga „még dolgozik” üzenetként jelenik
  meg piros hiba helyett. Ilyenkor nincs teendő, a következő kör folytatja.
  Üzemeltetőként ez a különbség számít: a **piros** hiba azt állítja, hogy a
  művelet magától nem lesz jobb (rossz konfiguráció, elérhetetlen host), a
  **sárga** viszont csak annyit, hogy a kör lejárt, miközben a letöltés
  bizonyíthatóan haladt — a Redisben tárolt `pull_progress` frissebb volt
  `PULL_PROGRESS_STALE_AFTER_S`-nél. Sárgánál a helyes reakció a várakozás; ha
  órákon át sárga marad, akkor a fenti belső korlátot érdemes megnézni.
- Ha egy instance elindulás közben elszáll, a host megőrzi a kimenetét (a logfájl
  neve tartalmazza az instance id-t), így a WebUI-ról a hibaüzenet mellől
  megnyitható akkor is, ha a reconciler már törölte az instance-t.

### Új környezeti változók

Mindkét app `pydantic_settings.BaseSettings`-t használ `env_prefix` nélkül, így a
környezeti változó a mező nagybetűs neve. Minden alapérték úgy van megválasztva, hogy
beállítás nélkül a viselkedés változatlan maradjon.

**solar-control**

| Változó | Alap | Mit állít |
|---|---|---|
| `MAX_DRIFT_REPLACE_ATTEMPTS` | `3` | Hány egymást követő, drift miatti REPLACE után adja fel a reconciler, és rögzít `BackendDriftUnsettled` hibát végtelen ciklus helyett. Csak a ténylegesen lefutott REPLACE számít bele, így egy host-kiesés nem meríti ki a keretet. |
| `HOST_SNAPSHOT_MAX_AGE_S` | `30.0` | Meddig használható a Redisben tárolt host-erőforrás pillanatkép, mielőtt HTTP-re esik vissza. A host 10 másodpercenként küld health-et, tehát ez három tick. |
| `ACTION_PROGRESS_SLICE_S` | `120.0` | Milyen sűrűn nézi meg a reconciler a letöltés állapotát egy hidegindítás alatt. |
| `PULL_PROGRESS_STALE_AFTER_S` | `180.0` | Ennyi néma másodperc után tekinti elakadtnak a futó letöltést. |
| `PULL_PROGRESS_TERMINAL_GRACE_S` | `300.0` | Meddig marad olvasható egy befejezett letöltés a `GET /api/pulls` válaszában. |
| `ACTIVE_REQUEST_HEARTBEAT_S` | `20.0` | Milyen sűrűn frissíti a kiszolgáló replica egy futó kérés registry-bejegyzésének `last_seen_at` mezőjét és TTL-jét. A heartbeat az, ami miatt egy hosszú generáció nem tűnik el a live nézetből. |
| `ACTIVE_REQUEST_STALE_AFTER_S` | `60.0` | Ennyi heartbeat nélküli idő után a snapshot már nem szolgálja ki a bejegyzést; magát a kulcsot a Redis TTL takarítja el. Egy összeomlott replica szellemei így egy ablak alatt eltűnnek a nézetből. |
| `ACTIVE_REQUEST_MAX_AGE_S` | `2100.0` | Haladás nélküli (no-progress) felső korlát egy registry-bejegyzés életkorára, a heartbeat-től függetlenül. Ha a terminális esemény soha nem érkezik meg, a heartbeat örökre frissítené a bejegyzést; ez a plafon törli. Minden `request_routed` / `request_reroute` esemény új `deadline`-t ír a bejegyzésbe és újraindítja a heartbeat task monoton plafonját, így egy kérés kísérletei és egy virtuális modell teljes cél-listája le van fedve, bármennyi is legyen az (ezek futásidejű adatok, nem lehetnek statikus invariánsban). Ezért a statikus ellenőrzésnek csak a leghosszabb egyetlen route timeoutnál kell nagyobbnak lennie (audio: 1860 s); az alapérték 2100 s, 240 s ráhagyással. Az invariánst indításkor ellenőrizzük. |
| `ROUTING_SNAPSHOT_INTERVAL_S` | `15.0` | Milyen sűrűn küldi újra egy (Redis-lockkal megválasztott) replica a teljes routing snapshotot a `/webui` klienseknek. `0` esetén csak csatlakozáskor megy snapshot. |
| `ROUTING_CONCURRENCY_DEBOUNCE_MS` | `750.0` | A modellenkénti, API-kulcsonkénti élő concurrency esemény (`routing_concurrency`) összevonási ablaka. Egy burst indítás így egy registry-scanbe kerül, nem kérésenként egybe. |
| `RECONCILE_MAX_CONCURRENCY` | `8` | Egyszerre futó intent-reconciler taskok felső korlátja egy solar-control replicán. Minden task saját, megújuló per-intent lease-t tart, a korlát pedig a host- és adatbázis-terhelést szabályozza, miközben a független intentek párhuzamosan haladnak. |

### Routing nézet: egyetlen frissességi szabály

A routing oldal minden száma a szerverről jön: a `routing_snapshot` (csatlakozáskor és `ROUTING_SNAPSHOT_INTERVAL_S` szerint) az authoritative alap, a `request_*`/`instance_state` delták erre épülnek, a `routing_concurrency` pedig a modellenkénti, kulcsonkénti darabszámokat viszi. A `by_model_user` és a `by_endpoint` a shared Redis registryből számolódik, nem a böngésző saját request Map-jéből, ezért több replica esetén is cluster-szintű. A `by_endpoint` kulcsa az endpoint **rekord id-ja**, nem az API útvonal (`/v1/chat/completions`), mert a gráf endpoint csomópontjai is id-ra kulcsoltak. Ez a snapshot `SCHEMA_VERSION` 2-jében változott meg az 1-hez képest.

Az instance state frissességére egyetlen szabály van, és a szerver birtokolja: egy állapot a saját `timestamp`-jétől számítva `INSTANCE_STATE_STALE_AFTER_S` másodpercig aktuális. A snapshot csak ilyen bejegyzéseket tartalmaz, és ugyanezt az ablakot (`instance_state_stale_after_s`) küldi el a kliensnek, ami a deltákat ezzel az értékkel öregíti — nincs külön kliens-oldali konstans. Ha egy kliens nem kap snapshotot (elveszett frame), a watchdog `request_snapshot` eseménnyel kér újat, majd `GET /api/routing/state`-re esik vissza; mindhárom út ugyanazt a resetet alkalmazza, ezért a nézet nem ragadhat be egy elavult alapra. A REST válasz csak akkor lép életbe, ha a delta-kapu még zárva van: ha közben megérkezett a snapshot, a régebbi válasz eldobódik, hogy ne írja felül a frissebb alapot.

A `/routing` oldal szándékosan nem mutat API-hibákat: a hibák egyetlen felülete a `/gateway` Errors & Reroutes panelje. A host- és instance-egészség (offline/failed) viszont marad, mert az flotta-állapot, nem kérés-hiba.

**solar-host**

| Változó | Alap | Mit állít |
|---|---|---|
| `RETAINED_LOG_BUFFERS` | `20` | Hány leállt instance logpuffere marad a memóriában. Egyenként `LOG_BUFFER_SIZE` sor, tehát a memóriaigény felülről korlátos. |
| `LOG_FILE_RETENTION_S` | `86400.0` | Meddig maradnak meg a logfájlok a lemezen (24 óra a korábbi 5 perc helyett). Minden `(alias, instance_id)` páros legfrissebb fájlja kortól függetlenül megmarad, tehát egy több replikás alias nem veszíti el a többi replika utolsó logját. |
| `START_FAILURE_LOG_TAIL_LINES` | `20` | Hány sort csatol a host a strukturált indítási hibaválaszhoz. |
| `PULL_PROGRESS_INTERVAL_S` | `5.0` | Milyen sűrűn küld a host letöltési folyamatjelzést. |

## Konvenciók

- Felhasználó felé néző dokumentáció magyarul, kivéve a kódkommenteket és a
  fejlesztői (AGENTS) dokumentációt.
- Conventional commits; PR template a `.github/PULL_REQUEST_TEMPLATE.md`.
- A Docker image nevek és Harbor projektek **nem változnak** a régi repo-khoz képest
  (`aiops/solar-control`, `aiops/solar-webui`, `aiops/data-repository`,
  `supernova/steps/*`) — az aiops-k8s értékfájlok ettől függetlenek maradnak.
