# Fivefold

A daily, timed math puzzle in the spirit of Wordle-style daily games.

Each day everyone gets the same **five numbers (all under 20)** and a **target**.
Build an expression with `+ − × ÷` and brackets that uses **every number exactly once**
and equals the target. The clock starts when you press Start.

## Difficulty ladder

| Day | Level | Numbers | Target | What it takes | Solutions |
|---|---|---|---|---|---|
| Monday | Easy | 1–12 | 20–80 | + − × | 45–70 (about 55) |
| Tuesday | Easy+ | 1–15 | 25–100 | Needs × | 26–40 |
| Wednesday | Medium | 2–19 | 30–150 | Needs × | 16–24 |
| Thursday | Medium+ | 2–19 | 40–200 | Needs × | 10–15 |
| Friday | Hard | 2–19 | 60–300 | Any operation | 6–9 |
| Saturday | Hard+ | 2–19 | 100–400 | Any operation | 3–5 |
| Sunday | Fiendish | 2–19 | 100–500 | Can't be done without ÷ | 1–6 |

The generator (`engine.js`) seeds a random number generator from the date, picks five
numbers, then runs an exact-fraction solver over every possible expression to find which
targets are reachable and how many distinct expressions reach each. It keeps only targets
that need the day's operations and whose solution count falls in the day's window. Tune the ladder in `DAYS`.

## Run it

It's a static page with no build step: open `index.html` in a browser, or serve the folder
(`python3 -m http.server` from this directory). Add `#2026-12-07` to the URL to play a past day.

Stats, streaks and in-progress games are saved in the browser's localStorage.

## Sharing with friends

The `Publish Fivefold to GitHub Pages` workflow (`.github/workflows/fivefold-pages.yml`)
puts the game at https://michaelgingrave-spec.github.io/Fantasy-Dashboard/ whenever this
folder changes on `main`. One-time setup: repo Settings → Pages → Source: **GitHub Actions**.

After finishing, **Share result** opens the phone's share sheet (or copies on a computer):

```
Fivefold #3 · Wednesday (Medium)
🟨🟨🟨⬜⬜⬜⬜
✅ Solved in 1:42 · no misses
Can you beat my time?
https://michaelgingrave-spec.github.io/Fantasy-Dashboard/
```

If you host it elsewhere, change `GAME_URL` at the top of `app.js`.

## Tests

```
npm test
```

Checks the expression evaluator, that 20 weeks of generated puzzles are valid and solvable
with their stored solution, and that the number of solutions falls through the week.
