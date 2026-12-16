# Data update survey — Kilter / Boardsesh / new Kilter API

Surveyed 2026-12-16 (read-only; no logins, no account creation, minimal unauthenticated probes).
Companion to `NOTES.md` / `REPORT.md`. Current dataset: Boardsesh `kilter/1` snapshot **2026-10-03**
(385,746 climbs, 369,737 stat rows) + legacy Aurora Kilter DB (`data/kilter_old.db`, layout-1 geometry).

## TL;DR

- **There is a much newer maintained dump**: Boardsesh now publishes **formatVersion 2** snapshots at
  **`https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json`** (gzip, schema 16, shape 2).
  Current `kilter/1` artifact is built **2026-12-15**: **396,541 climbs / 387,947 stat rows**
  (+10,795 climbs, +18,210 stat rows vs our 2026-10-03 copy), **85.8 MB gzipped / 220.5 MB SQLite**.
  The old Tigris `.../board-snapshots/v1/manifest.json` from 2026-10-03 still resolves but is stale
  (23 entries, no `quantum`, formatVersion 1).
- **No account is needed for Boardsesh data** and it is explicitly welcomed for reuse (see `LEGAL.md`).
  This is the ToS-clean, low-effort path (~1–2 h to refresh and retrain).
- **Direct Kilter (kiltergrips.com) REST catalog reads are reachable without auth** in a quick probe
  (`GET /api/climbs/all/27`, `GET /api/climb-stat/all/27`, `GET /api/grades` → 200), while
  `/api/climbs/curated`, `/api/climbs/delteduuids`, `/api/climbs/logged`, `/api/logs` → 401.
  But Kilter's Terms of Use explicitly prohibit automated copying/scraping and access outside the
  provided interface; use direct API only for your own low-volume account data, not bulk datasets.
- **BoardLib now supports the new Kilter logbook** (`v0.16.0`, 2026-10-28): Keycloak password grant +
  `GET /api/logs`. Its `database kilter` command only extracts the frozen last Aurora APK DB
  (climbs to Jan 2026); it cannot sync Kilter's catalog and images no longer work.
- **Other boards in the same snapshot** make cross-board work feasible: tension 3 layouts (~171k climbs),
  moonboard 7 layouts (~296k climbs), plus grasshopper/decoy/soill/touchstone/woods/quantum.
  A separate **hardware catalog** (`v1-catalog/manifest.json`) has holes/placements for all boards.

---

## 1. Boardsesh snapshots — what exists now

### URLs and format

- **Canonical (use this):** `https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json`
  - `formatVersion: 2`, `generatedAt: 2026-12-16T00:24:49.660Z`, **25 entries**.
  - `contentEncoding: gzip`; entries carry `bytes`, `uncompressedBytes`, `schemaVersion: 16`,
    `artifactShape: 2`, `privacyVersion: 1`, and a `grades` sibling object.
- Identity/rollback copy: `https://snapshots.boardsesh.com/board-snapshots/v1/manifest.json`
  (formatVersion 2, 25 entries; ~220 MB for kilter/1). Older Tigris copy:
  `https://boardsesh-board-snapshots.t3.tigrisfiles.io/board-snapshots/v1/manifest.json`
  (still the 2026-10-03 formatVersion 1 manifest, 23 entries).
- Docs: `boardsesh/boardsesh` repo `docs/data/board-snapshots-dataset.md` and `board-snapshots.md`;
  `docs/data/kilter-sync.md`; `docs/integrations/KILTER_HTTP_API_SPEC.md`.
- Freshness: nightly full export **07:15 UTC**; live threshold scans at **:07/:22/:37/:52** rebuild a
  layout when ≥500 rows changed. Manifest cached 5 min. **Artifact URLs are timestamped and pruned
  after a 14-day grace window — always resolve the URL from the manifest, never hardcode it.**
  Docs recommend daily downloads, verify `bytes` and `PRAGMA quick_check`.

### Current entries (v1-gzip manifest, 2026-12-16)

| board | layout | climbs | stat rows |
|---|---:|---:|---:|
| decoy | 1 | 121 | 92 |
| decoy | 2 | 9,576 | 11,625 |
| grasshopper | 1 | 24,577 | 30,742 |
| **kilter** | **1** | **396,541** | **387,947** |
| kilter | 2 | 162 | 158 |
| kilter | 3 | 2 | 0 |
| kilter | 5 | 637 | 462 |
| kilter | 6 | 6 | 2 |
| kilter | 7 | 12 | 11 |
| kilter | 8 | 35,069 | 53,205 |
| moonboard | 1 | 129 | 130 |
| moonboard | 2 | 98,113 | 98,087 |
| moonboard | 3 | 46,619 | 46,788 |
| moonboard | 4 | 76,615 | 76,449 |
| moonboard | 5 | 60,868 | 60,978 |
| moonboard | 6 | 8,127 | 8,200 |
| moonboard | 7 | 5,729 | 5,754 |
| quantum | 9101 | 7,061 | 7,061 |
| quantum | 9104 | 117 | 117 |
| soill | 1 | 2,451 | 2,214 |
| tension | 9 | 73,457 | 80,555 |
| tension | 10 | 60,538 | 62,461 |
| tension | 11 | 37,243 | 44,363 |
| touchstone | 1 | 1,528 | 1,193 |
| woods | 1 | 5,392 | 5,641 |

`kilter/1` built `2026-12-15T07:22:11Z`, stored 85,825,263 B, uncompressed 220,536,832 B; climb watermark
`2026-12-11T07:49Z`, stats watermark `2026-12-15T07:17Z`. Other layouts were mostly built at the same 07:22
pass; tension/10 and /11 were refreshed live at 00:22 / 23:22 UTC. **So yes: newer kilter data exists,
through 2026-12-15; no Kilter gaps in the manifest.**

`kilter/1` also has a **grades sibling** (`...-grades.db`, 17.7 MB gz / 48.4 MB, 371,722 rows,
`board_climb_grades`: `local_grade`, `universal_grade`, `grade_low/high`, `confidence`,
`ascensionist_count`, `computed_at`) — Boardsesh-computed grades, optional auxiliary label; not needed
for the current pipeline.

### Hardware catalog (all boards, useful for cross-board)

`https://snapshots.boardsesh.com/board-snapshots/v1-catalog/manifest.json` → one 37 MB gz / 201 MB SQLite
artifact (built 2026-12-15) with 25 `board_layouts`, 9,877 `board_placements`, 7,722 `board_holes`,
18,273 `board_leds`, 79 sets, 57 placement roles, 299 difficulty grades, plus aliases/beta links.
Layout-1 Kilter has **692 placements**, matching `data/kilter_old.db`; placements exist for every board
(kilter 3,773, tension 1,683, moonboard 1,022, decoy 1,036, …), so cross-board world-coordinate features
can be built from it.

### What changed for kilter/1 vs our 2026-10-03 copy (measured)

- **Rows:** 396,541 vs 385,746 climbs; 387,947 vs 369,737 stats.
- **UUID overlap:** 382,293 shared; **new-only 14,248**; **old-only 3,453**.
  - 3,313 of the 3,453 old-only rows had `user_id` set; all rows in the new snapshot have
    `user_id IS NULL` (`is_boardsesh_authored = 0`). The new snapshot is privacy-filtered
    (`privacyVersion: 1`: published imported climbs without a linked Boardsesh author), so some
    old personal/linked climbs and delisted rows disappear.
  - 1,187 of the old-only climbs are in our current processed `climbs.parquet`, but they contribute
    only **4 usable samples** (198 old-only climbs had any stats). Swapping loses almost no labels;
    unioning old+new would preserve them if continuity matters.
- **New-only usability:** **100% of the 14,248 new climbs parse with the legacy 692 placements**
  (0 missing placement IDs; `frames` format unchanged). 14,099 are single-frame; **13,776 pass the
  current clean-climb filters**; new-only has **4,535 usable (climb, angle) rows** (asc ≥ 5,
  `round(difficulty_average)` 10–33).
- **Projected rebuild** (same cleaning rules on the new snapshot alone): **~308,976 clean climbs**
  (vs 296,790, +12,186) and **~94,987 usable rows** (vs 86,541, **+8,446 / +9.8%**).
  Usable new-only rows concentrate at 40° (1,947), 30° (678), 50° (450).
- **Label drift:** 53,874 pre-existing stat rows changed `difficulty_average`/`ascensionist_count`,
  and there are 18,441 new stat rows. Retrained numbers will not be strictly comparable to 1.303
  unless old labels are kept or both models are re-evaluated on the new snapshot.
- **Schema:** `schemaVersion` 10 → 16; `board_climbs` gains 9 columns
  (`revision_number`, `holds_revision_number`, `retired_by_reset`, `controller_route_uuid`,
  `is_boardsesh_authored`, …). Columns our loader selects are unchanged. Shape 2 files are
  `WITHOUT ROWID`, vacuumed, **no secondary indexes / no `rowid`** (add your own indexes after copy).
  `snapshot_meta` now has formatVersion 2; `board_climb_stats` columns are unchanged.

### Other boards (cross-board potential)

- Tension l9/l10/l11: 171,238 climbs / 187,379 stats — largest non-Kilter set; legacy `tensionboard2`
  geometry/APK support exists in BoardLib, and the hardware catalog covers tension placements.
- MoonBoard l1–l7: 295,360 climbs / 295,386 stats (note: MoonBoard has no universal grades per docs;
  stats angles differ; geometry present in catalog).
- Grasshopper 24.6k, decoy 9.7k, soill 2.5k, woods 5.4k, touchstone 1.5k, quantum 7.2k.
- Kilter Homewall (`kilter/8`): 35,069 climbs / 53,205 stats — natural cross-layout test after layout 1,
  with 499 placements in the hardware catalog.

---

## 2. The new Kilter ecosystem (kiltergrips.com)

Kilter left Aurora in March 2026 (old `kilterboardapp.com` shut down). New stack, documented by the
Boardsesh `packages/kilter-sync` reverse-engineering and community clients:

| plane | host | transport | auth |
|---|---|---|---|
| Identity | `idp.kiltergrips.com` (Keycloak realm `kilter`, client `kilter`, scope `openid offline_access`, redirect `com.kiltergrips:/oauthredirect`) | OIDC / token endpoint | password grant (`grant_type=password`) works for scripts; user accounts only |
| REST | `portal.kiltergrips.com/api/*` | JSON (camelCase) | Bearer Keycloak JWT for user/private routes; some catalog routes answered without auth |
| Sync | `sync1.kiltergrips.com/sync/stream` | PowerSync NDJSON snapshot (`checkpoint_complete` terminator) | Bearer JWT |

Community docs/code: `boardsesh/boardsesh` (`docs/data/kilter-sync.md`,
`docs/integrations/KILTER_HTTP_API_SPEC.md`, `packages/kilter-sync`), `lemeryfertitta/BoardLib#78`
(migration report), `Stevie-Ray/hangtime-climbing-boards` (`api/kilter.client.ts`),
`wmmg101/kilter-mcp`, `milwil-2/boardlink`, `daniloaleixo/kilter-analysis`.

### Catalog-sync REST family (the data-relevant endpoints)

Read from Boardsesh's verified contract (version 2.10.1 APK + live checks 2026-06-02, 2026-11-09):

| Purpose | Endpoint | Response / notes |
|---|---|---|
| Full per-layout climbs | `GET /api/climbs/all/{productLayoutUuid}` | Full JSON array, **no pagination**; camelCase fields (`climbUuid`, `name`, `climbConcat`, `edgeLeft/Right/Bottom/Top`, `frameCount`, `framesPace`, `angle`, `isListed`, `isDraft`, `productLayoutUuid`, …). `climbConcat` is Grips format `h{holeId}p{code}[s{start}][e{end}]`, remapped via `board_placements` to legacy `p{placementId}r{code}`. No id → `[]`. |
| Full per-layout stats | `GET /api/climb-stat/all/{productLayoutUuid}` | Full array of `{climbUuid, angle, ascentCount, currentDifficultyId, difficultyAverage, qualityAverage, faUsername, faAt}` (plus `officialKilterDifficulty` sometimes). |
| Deletion list | `GET /api/climbs/delteduuids` | `string[]`, mixed casing; note the real typo `delted`. Gated/report-only in Boardsesh; **401 without auth** in our probe. |
| Curated/Verified | `GET /api/climbs/curated` | `{climbs, climbStats}` no paging, ~5.2k climbs / 5.5k stats (~5 MB), per-angle Verified marks + `officialKilterDifficulty`. **401 without auth** in our probe. |
| Grades table | `GET /api/grades` | **200 without auth**; difficulty id → Font/V/route grades. |
| User logbook | `GET /api/logs` | Bearer required; one row per climb+angle+date, `attempts`, `topped`, `flashed`, `currentDifficultyId`, `climbRating`. |
| Logged/curated user climbs | `/api/climbs/logged`, `/api/climbs/curated` | Bearer required (401 in our probe). |
| Mounting holes | `/api/climb-mounting-holes/{climbUuid}?angle=&productLayoutUuid=` | Hold placements for one climb. |
| Writes (not needed) | `/api/v2/logs/bulk`, `/api/v2/climb-rating/`, `/api/circuits`, … | Write contract mostly unverified; don't touch. |

`productLayoutUuid` is a **small integer-string** (e.g. `27`) and Grips splits layouts finer than legacy:
six "Kilter Board Original" variants collapse onto Boardsesh `layout_id=1`. Resolve the UUID list from the
PowerSync `global_gyms` bucket (`product_layouts` table: `product_layout_uuid`, `product_name`, edges).

**Measured unauthenticated probes (single GET each, 2026-12-16):**

- `GET https://portal.kiltergrips.com/api/grades` → **200**, grade array.
- `GET /api/climbs/all/27` → **200**, 38,753,533 bytes, **62,510 climbs**, 6.4 s (no Authorization header sent).
- `GET /api/climb-stat/all/27` → **200**, 13,679,777 bytes, **67,602 stat rows**, 4.4 s.
- `GET /api/climbs/` → 200 `{"items":[],"total":0}`; `/api/climbs/curated`, `/api/climbs/delteduuids`,
  `/api/climbs/logged` → 401; `/api/logs` → 500 without auth (implementation NPE).
- Source comments (kilter-mcp) describe the catalog as authenticated; the route answered anonymously in
  this test. Treat that as accidental/undocumented, not a contract. **Kilter ToS (updated 2026-03-09)
  says: don't access by any method other than the interface/instructions, and no extensive or automatic
  copying ("no scraping"); personal non-commercial use only.** Bulk-pulling these routes would violate
  that; Boardsesh's own production sync pulls with a donor account's token every 6 h, takes ~43–78 min
  for the catalog, and honors 429 `Retry-After`. Don't build the dataset on this route.

**PowerSync buckets** (verified live by Boardsesh): `global` carries `holds`, `hold_sets`,
`difficulty_grades`, `grade_systems`, `placement_types`, `videos`; `global_gyms` carries `gyms`, `walls`,
`products`, `product_layouts`; `global_climbs` carries `climb_beta_links`, `hold_placements`,
`mounting_holes`; user buckets carry `logs`, `climb_ratings`, `circuits`, `circuit_climbs`, etc.
**There is no `climbs` table in PowerSync** — climb metadata is the REST `/api/climbs/all/{layout}` route
above. PowerSync pulls need a Kilter account JWT; a full stream is one POST with subscriptions and ends
with `checkpoint_complete` (example: `daniloaleixo/kilter-analysis/tools/kilter_sync.py`).

### BoardLib status

- **`boardlib==0.16.0` (released 2026-10-28)** now supports the new Kilter **logbook**:
  `boardlib logbook kilter --username=<Kilter account email> --output=...`
  uses `POST idp.kiltergrips.com/realms/kilter/protocol/openid-connect/token` (password grant,
  `client_id=kilter`, scope `openid offline_access`), then `GET /api/logs` + public `GET /api/grades`.
  No database needed. Caveats per README: only logs written in the new app (late March 2026 onward);
  no benchmark/mirror info (`is_benchmark`, `is_mirror` null); same-day failed tries after a send are
  dropped; email (not old Aurora username) is required.
- **`boardlib database kilter`** only downloads the **last Aurora-era Kilter APK database** from APKPure
  (climbs up to Jan 2026) and cannot synchronize it. Kilter kept the climb UUIDs across the split, so
  `kilter_old.db` remains a valid geometry/name lookup. `boardlib images kilter` no longer works.
- BoardLib issue #78 is the migration tracker (open); #80 points to Boardsesh snapshots as a better
  catalog source. No PR/feature gives BoardLib a Kilter catalog sync as of 0.16.0.

### Other community projects (all account-bound logbook tools, not catalog dumps)

- `wmmg101/kilter-mcp` v0.2.2 (MIT): read-only MCP server for your own logbook; Keycloak + `/api/logs`,
  `/api/grades`, `/api/climbs/curated`; rate-limit aware, 60 s log cache. Useful reference for auth flow.
- `milwil-2/boardlink` v0.1.3: Python/TS normalized logbooks (Kilter via Keycloak + REST; Tension via
  Aurora; MoonBoard cookie/CSRF).
- `daniloaleixo/kilter-analysis` (Dec 2026): pulls own logbook via PowerSync `logs` table + legacy DB
  for names/grades.
- `Stevie-Ray/hangtime-climbing-boards`: daily **gym/wall location pins** via Kilter PowerSync
  (`gyms`, `walls`), not climb data.

---

## 3. Are there other newer community dumps?

No maintained independent catalogue dump was found. Findings:

- **Boardsesh snapshots are the maintained dump** (nightly + live refresh, rebuilt 2026-12-15, format
  v2, all boards). Boardsesh explicitly invites dataset use and points to the manifest in `LEGAL.md` /
  `docs/data/board-snapshots-dataset.md`.
- Legacy sources are frozen/obsolete: BoardLib `database kilter` = Jan 2026 Aurora APK (fixed);
  `psark007/Kilter-Board-Analysis` predates the 2026-03-31 reset; HuggingFace `Vilin97/KilterBoard` is an
  old static dataset; CruxCoach/etc. display Boardsesh-style catalogues rather than publishing a raw dump.

---

## 4. Recommended path and effort

### A. Refresh from Boardsesh snapshot (recommended, no account, low risk)

1. Fetch `https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json`, select
   `boardType=kilter, layoutId=1`, download its `url` (~86 MB, HTTP client auto-decompresses gzip;
   verify first bytes are `SQLite format 3` / `PRAGMA quick_check`, expected `bytes`/row counts).
   Optionally download the `grades` sibling (~18 MB) for later label experiments.
2. Save as a new file (e.g. `data/kilter1_2026-12-15.db`) and point `src/build_dataset.py` at it.
   **Code impact is minimal**: the columns it selects are unchanged, `frames` is still
   `p{placementId}r{code}`, and all 14,248 new climbs parsed with the existing 692 placements
   (verified). Keep the old DB for comparison.
3. Rebuild `data/processed`, check the new counts (~309k clean climbs, ~95k usable rows), refresh the
   fp-grouped split, retrain (existing sweeps take ~2 min/run). Expect a small data gain (+~10% usable
   rows); labels shifted on 53,874 existing stat rows, so treat old vs new metrics carefully.
4. Privacy choice: accept the loss of 3,453 old UUIDs (only 4 usable rows among the 1,187 currently in
   `climbs.parquet`; they are linked-author rows excluded by `privacyVersion 1`), or union old+new if
   you want exact continuity. Simplest is new-only.
5. Optional: add `kilter/8` (35k climbs) and/or tension layouts for cross-layout/cross-board work; use
   `v1-catalog` for hole/placement geometry. This is a larger modeling effort (new tokenizer/layout
   handling, placement remapping); budget ~1–2 weeks including training/eval.

**Effort:** ~1–2 h to download/rebuild/retrain Kilter-1 (mostly compute sifting); ~0.5 day to make a
small monthly refresh script that resolves the manifest, checks `builtAt`, and guards against 14-day URL
pruning. Storage: ~300 MB for raw gzip+SQLite (or 86 MB if you delete the decoded copy after build).

### B. Direct Kilter REST catalog (not recommended for bulk data)

Requires a Kilter account (email login). Keycloak password grant → Bearer token → resolve
`productLayoutUuid`s from PowerSync `global_gyms` → `GET /api/climbs/all/{id}` +
`GET /api/climb-stat/all/{id}` for each layout (six size variants for Original; ~400 MB JSON total,
~1 h serial), remap `climbConcat` `h{holeId}p{code}` → legacy placements, dedupe by UUID across size
variants, and reconcile deletions via `/api/climbs/delteduuids` (auth). Risks: Kilter ToS forbids
automatic scraping/access outside the app; rate limits (429 + `Retry-After`); API is undocumented and
can change; account lockout risk if scripted badly. Use only for fresh/private logbook data at low
volume with your own account, or for one-off verification — **not** as the dataset feed while Boardsesh
gives a maintained, license-friendly snapshot.

### C. BoardLib

Useful only for per-user logbooks (`boardlib logbook kilter`), not for extending the training catalogue.
`boardlib database kilter` stays at Jan 2026 and is still fine as a geometry lookup (UUIDs match new app).

---

## 5. Caveats / ToS / rate limits

- **Boardsesh snapshots:** public SQLite files explicitly welcomed for dataset use (`LEGAL.md`); still
  be a good consumer: resolve via manifest, reuse artifacts while `builtAt`/URL unchanged, prefer daily
  downloads, re-check `bytes` + `PRAGMA quick_check`, don't hammer the CDN. Hosted Boardsesh API/GraphQL
  is not a free backend for other apps (rate limits; public read API `/api/v1/`; OAuth for logbooks).
  Artifact URLs are pruned after 14 days; manifest `Cache-Control: max-age=300`. Shape 2 files have no
  `rowid`/secondary indexes — adapt queries that rely on them.
- **Privacy filter:** `privacyVersion 1` drops climbs with linked Boardsesh authors/personal data;
  don't try to reconstruct those from old dumps if you plan to redistribute. The new snapshot contains
  no user account/logbook data, only public setter/FA usernames on published climbs.
- **Kilter Grips:** Terms of Use (2026-03-09) prohibit automated/extensive copying and using methods
  other than the interface; use the official app/own account read-only at low volume. Catalog REST
  routes answered anonymously in probing, but that is undocumented and not a licence; expect 401/429
  and possible changes. The community disclaimer (kilter-mcp) is explicit: use only your own account,
  at your own discretion, keep request volume low; Keycloak has brute-force lockout protection.
- **Labels drift:** stats/labels move between snapshots (53,874 changed rows here); fixed train/val/test
  UUIDs are not possible if rows vanish (3,453 old-only); re-split or document evaluation shift.
- **Date/version snapshots:** `builtAt` 2026-12-15; manifest `generatedAt` 2026-12-16T00:24Z. Numbers in
  this report are a 2026-12-16 point-in-time measurement and will grow with nightly/live exports.

## Reference URLs

- Boardsesh snapshot manifest (current): https://snapshots.boardsesh.com/board-snapshots/v1-gzip/manifest.json
- Boardsesh snapshot docs: https://github.com/boardsesh/boardsesh/blob/main/docs/data/board-snapshots-dataset.md
- Kilter sync reverse-engineering: https://github.com/boardsesh/boardsesh/blob/main/docs/data/kilter-sync.md
- Kilter HTTP API spec: https://github.com/boardsesh/boardsesh/blob/main/docs/integrations/KILTER_HTTP_API_SPEC.md
- Boardsesh LEGAL: https://github.com/boardsesh/boardsesh/blob/main/LEGAL.md
- BoardLib: https://github.com/lemeryfertitta/BoardLib (issue #78, #80)
- kilter-mcp: https://github.com/wmmg101/kilter-mcp
- boardlink: https://github.com/milwil-2/boardlink
- hangtime-climbing-boards: https://github.com/Stevie-Ray/hangtime-climbing-boards
- Kilter terms: https://app.kiltergrips.com/terms
