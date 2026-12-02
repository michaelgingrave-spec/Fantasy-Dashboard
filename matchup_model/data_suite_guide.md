# FantasyPoints Data Suite 2.0: field guide

How to find, filter and pull data from fantasypointsdata.com. This is a reference, not a report: the
tests run on this data, and what they found, are in `matchup_model/research/ds_projection_tests/README.md`.
Mapped 2026-12-02 from the live site (menus, the filter panel, and the site's own JavaScript and data feed).

## Access

- The site needs the user's subscription sign-in. Use **Claude in Chrome**, where the user is signed in. The
  desktop app's built-in browser pane gets the paywall. Never type the credentials.
- Player IDs are **nflverse GSIS ids** (`00-0036358`): `/players/<gsis id>` and the `receiver_id` /
  `rusher_id` fields join straight to nflverse.

## Pages

| Menu | Pages (path) |
|---|---|
| Passing | `/passing/basic`, `/passing/advanced`, `/passing/depth-of-target`, `/passing/situation` |
| Rushing | `/rushing/basic`, `/rushing/advanced`, `/rushing/bell-cow` |
| Receiving | `/receiving/basic`, `/receiving/advanced`, `/receiving/alignment`, `/receiving/man-vs-zone`, `/receiving/separation-by-alignment`, `/receiving/separation-by-breaks`, `/receiving/separation-by-coverage`, `/receiving/separation-by-role`, `/receiving/separation-by-routes` |
| Team | `/team/offense`, `/team/defense`, `/team/coverage-matrix`, `/team/coach-records`, `/team/lineup-combos`, `/team/playcallers`, `/team/profile`, `/team/receiving-points-allowed` |
| Defense | `/defense/cornerbacks`, `/defense/shadow-index` |
| Matchups | `/matchups`, `/matchups/pivot`, `/matchups/results`, `/matchups/run-gap` |
| Tools | `/on-off` (team and teammates with a player on or off the field), `/play-splits` (usage before and after the play a player left), `/splits/comparison`, `/splits/custom`, `/compare`, `/chart-builder` |
| Players | `/players/<gsis id>` (game log with its own CSV chip), `/players/injury-reports`, `/players/similar` |
| Other | `/weekly-reports`, `/whats-new` (the changelog: read it when an export changes shape) |

### Top bar on every table

Season, Week(s) (regular / post), Position toggles (QB RB FB WR TE: click to add or remove), Scoring
System (PPR ...), XFP Version, Search, Highlight, League Avg, Table reset. On the right: **Player / Offense /
Defense** mode, then **Totals / Per Game / Percentile / Rank**, Light, Views.

## The filter panel (left sidebar funnel): four tabs, 138 URL parameters

Every filter is a URL parameter, so a filtered page can be opened directly. The same parameters work on the
data feed (below). Ranges come as `...Min` / `...Max` pairs. List values are comma-separated (`%2C` in a URL).

**Match** (game-level)
- game: `result`, `location`, `conferenceGame`, `divisionGame`, `internationalGame`, `neutralSite`, `starts` (starts only / non-starts)
- team: `teamConference`, `teamDivision`, `teams`, `pointsScoredBucket`, `pointsScoredMin/Max`
- opponent: `opponentConference`, `opponentDivision`, `opponents`, `pointsAllowedBucket`, `pointsAllowedMin/Max`
- betting: `favoriteStatus`, `overUnderMin/Max`
- weather: `weatherCondition`, `indoorOutdoor`, `surface`, `tempMin/Max`, `windSpeedMin/Max`, `windDirection`
- coaching: `teamHeadCoaches`, `teamOffensiveCoordinators`, `teamPlaycallers`, `teamDefensiveCoordinators`, `oppHeadCoaches`, `oppOffensiveCoordinators`, `oppPlaycallers`, `oppDefensiveCoordinators`, `coachFilterMode` (match ALL / ANY)
- injury: `injuryDesignations` (the player's game designation), `practiceStatuses`, `injuryBodyParts`

**Play** (play-level)
- offense: `half`, `quarter`, `down`, `drive`, `ydsToGoMin/Max`, `ydsToScoreMin/Max` (Yards To Goal: inside 20 = red zone, 10, 5), `formation`, `noPlayFilter`, `noHuddle`, `shotgun`, `rpo`, `trickLook`, `trickPlay`, `motion`, `motionType`, `personnel`, `qbPosition`, `playResult`, `yardsGainedMin/Max`, `likelyPass` (xPass >= 70%), `dropbackType`, `kneelDown`
- rushing: `readOption`, `scramble`, `rushLocation`, `rushConcept`, `ybcMin/Max`
- passing: `depthTargetMin/Max`, `outOfPocket`, `playAction`, `qbPressured`, `inRhythm` (2025+), `screenPass`, `aimedThrow`, `targetedRead`, `throwAccuracy`, `throwType`, `oopReason`, `passLocation`, `targetedAlignment`, `targetedSide`, `passResult`, `qbMove`, `turnoverWorthy`, `heroThrow`, `incType`, `timeToThrowMin/Max`, `timeToPressureMin/Max`
- receiving: `catchable`, `contestedTarget`, `heroCatch`, `receiverSeparation`, `targetedRoute`, `pressCoverage` (2025+), `coverageDefenderPosition`, `routeAlignment`, `routeSide`
- defense: `dbCountMin/Max`, `menInBoxMin/Max`, `blitzed`, `blitzCountMin/Max`, `passRushCountMin/Max`, `coverageScheme`, `stunt`, `middleOfField` (post-snap), `preSnapMof`
- score: `scoreStatus` (leading / tied / trailing), `scoreDiffMin/Max` (from the offense's side)
- time elapsed / remaining (game, half, quarter)

**Player** (bio): age, years of experience, rookie, height, weight, college / conference, draft round / year /
pick, and combine results (`fortyMin/Max`, `verticalMin/Max`, `broadMin/Max`, `benchMin/Max`,
`threeConeMin/Max`, `shuttleMin/Max`, `handSizeMin/Max`, `armLengthMin/Max`). Players without combine data
drop out when a combine filter is set.

**Split** (up to 3 at once): one row per player per value.
- game: Season, Week, Home/Away, Indoor/Outdoor
- injury: Game Designation, Practice Participation, Injury Type, Body Part
- team: Conference, Division, Opponent
- play: Down, Quarter, Drive of Game
- offense: Personnel, **Starting QB**
- coaching: team head coach / OC / playcaller, opponent head coach / DC
- passing: Blitzed, Play Action, Pressured, In Rhythm, Dropback Type, Pass Result, Throw Type, Passer, Throw Zone
- receiving: Separation Type, Catchable, Contested, Targeted Route, Alignment (Position), Alignment (Side), Press Coverage (2025+)
- defense: Coverage Scheme, Post-Snap Safety Look, Pre-Snap Safety Look, Coverage Disguise

Known `splits=` values: `week`, `rushConcept`, `coverageScheme`, `alignmentPosition`, `personnel`. For any
other one, tick it in the Split tab, Apply, and read the URL.

Example (checked): `receiving/advanced?seasons=2025&positions=WR&teams=CIN&scoreDiffMin=-8&scoreDiffMax=8&quarter=1%2C2%2C3`
= Bengals WRs in one-score games, quarters 1-3 (Chase 102 targets on 312 routes; team 347 dropbacks of 690).

## The data feed behind every table

`GET /api/nfl/{receiving | rushing | passing | team-stats | cornerback-stats | recsep-routes}?<the page's query
string>` returns a JSON array, one object per row. It only answers a signed-in browser session, so call it
with `fetch()` inside a fantasypointsdata.com tab (Claude in Chrome `javascript_tool`). Helpers:
`/api/nfl/players/search`, `/api/nfl/coaches`, `/api/nfl/players/bio-options`.

- **1,500-row cap** on the feed and the page. The cap applies after sorting, so a capped pull is filtered on
  the outcome. Batch weeks with `regWeeks=` (applied on the server before the cap). Rough sizes: WR+TE about
  220 rows a week, WR+TE+RB+FB about 300, RB about 70, all rushers about 100.
- Receiving rows carry about 212 fields: the bio, every `split_*` key, rates (personnel, coverage, motion,
  play action, blitz), `snaps`, `routes`, `route_market_share` (routes / team dropbacks), `targets`,
  `target_market_share`, `targets_per_route`, `yprr`, `adot`, `air_yards`, `redzone_targets`,
  `inside_10_targets`, `endzone_targets`, `endzone_tds`, `first_read_targets`, `designed_targets`,
  contested / catchable, separation, `xtd`, `xfp`, `rec_xfp`, per-game versions, and `team_total_dropbacks` /
  `team_total_plays` counted **inside the active filter** (so filtered shares need no second pull).
- Rushing rows: `attempts`, `yards`, `ryoe`, `ybc_per_att`, `yaco_per_att`, `mtf`, explosive and stuff
  rates, zone / gap splits, `inside_5_attempts` / `inside_10_attempts` / `inside_20_attempts` and their
  shares, `xtd`, `xfp`.

## Getting data to disk

1. **The site's Download CSV button** (left sidebar, `find` "Download CSV", click by ref), then
   `python -c "from matchup_model.weekly_pull import move_fresh; print(move_fresh('<dest>.csv'))"`. Exports what is
   on screen (two header rows, a footer line); `ds_features.read_weekly` parses that layout.
2. **Many filtered pulls at once**: loop `fetch()` calls in the page (sleep about 1 s between them), keep the
   rows in `window`, then save ONE CSV. Chrome blocks a second script-started download in the same tab, so
   put the text in IndexedDB, open a fresh tab on the same site, add a button that reads it and saves a Blob,
   and click the button with a real (trusted) click. Delete the IndexedDB store afterwards. A `javascript_tool`
   call times out at about 45 s, but the page keeps running the loop: poll the `window` variables.
3. The `javascript_tool` result is cut at about 1,000 characters and refuses text that looks like a query
   string (`key=value&...`), so print summaries, never rows.

## Gotchas

- The current season (`seasons=2026`) is dropped from the URL as the default.
- Data Suite 2.0 (October 2026) added columns to every export (`player_id`, `FUM`, `RYOE/ATT`, ...). Compare
  name-to-stat maps before filing a new pull.
- Press Coverage and In Rhythm exist only from 2025.
- A first visit to a page can show a tour overlay that swallows the first click ("Skip tour").
- Weekly files on disk: `data/dfs/matchup/<table>_<season>wk<N>_week.csv` (2026 single weeks 1-6, then
  `2026wk7-12` for receiving-advanced and rushing-advanced) and `<season>wk1-6/7-12/13-18` batches before
  2026. The scheduled `fantasypoints-weekly-pull` task last ran for week 6.
