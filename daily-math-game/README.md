# Fivefold

A daily, timed math puzzle in the spirit of Wordle-style daily games.

Each day everyone gets the same **five numbers (all under 20)** and a **target**.
Build an expression with `+ − × ÷` and brackets that uses **every number exactly once**
and equals the target. The clock starts when you press Start.

## Difficulty ladder

| Day | Level | Numbers | Target | What it takes |
|---|---|---|---|---|
| Monday | Easy | 1–9 | 10–40 | Adding and subtracting is enough; hundreds of solutions |
| Tuesday | Easy+ | 1–12 | 15–60 | Needs at least one × ; still many solutions |
| Wednesday | Medium | 1–15 | 25–100 | Needs × ; fewer solutions |
| Thursday | Medium+ | 2–19 | 40–150 | Needs × ; ~20 solutions |
| Friday | Hard | 2–19 | 60–250 | Any operation; ~5 solutions |
| Saturday | Hard+ | 2–19 | 100–400 | ~1–3 solutions |
| Sunday | Fiendish | 2–19 | 100–500 | Can't be done without ÷ ; very few solutions |

The generator (`engine.js`) seeds a random number generator from the date, picks five
numbers, then runs an exact-fraction solver over every possible expression to find which
targets are reachable and how many distinct expressions reach each. It keeps only targets
that need the day's operations, then picks one from the day's rarity band (common
solutions early in the week, rare ones at the weekend). Tune the ladder in `DAYS`.

## Run it

It's a static page with no build step: open `index.html` in a browser, or serve the folder
(`python3 -m http.server` from this directory). Add `#2026-12-07` to the URL to play a past day.

Stats, streaks and in-progress games are saved in the browser's localStorage.

## Tests

```
npm test
```

Checks the expression evaluator, that 20 weeks of generated puzzles are valid and solvable
with their stored solution, and that the number of solutions falls through the week.
