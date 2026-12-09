// Run with: node --test daily-math-game/tests
const test = require('node:test');
const assert = require('node:assert');
const F = require('../engine.js');

// Turn a solution string like "(4 ÷ 3 + 13) × (19 − 7)" into player tokens.
function tokenize(str) {
  const map = { '+': '+', '−': '-', '×': '*', '÷': '/' };
  return str.match(/\d+|[()+−×÷]/g).map((s) =>
    /\d/.test(s) ? { t: 'n', v: Number(s) } : s === '(' || s === ')' ? { t: s } : { t: 'op', v: map[s] });
}
function dateKeys(n) {
  const out = [];
  for (let i = 0; i < n; i++) out.push(new Date(Date.UTC(2026, 11, 7) + i * 864e5).toISOString().slice(0, 10));
  return out;
}

test('evaluate respects precedence and brackets, exactly', () => {
  assert.deepStrictEqual(F.evaluate(tokenize('2 + 3 × 4')), { n: 14, d: 1 });
  assert.deepStrictEqual(F.evaluate(tokenize('(2 + 3) × 4')), { n: 20, d: 1 });
  assert.deepStrictEqual(F.evaluate(tokenize('8 − 3 − 2')), { n: 3, d: 1 });
  assert.deepStrictEqual(F.evaluate(tokenize('1 ÷ 3 × 3')), { n: 1, d: 1 });
  assert.strictEqual(F.evaluate(tokenize('4 ÷ (2 − 2)')), null);
  assert.strictEqual(F.evaluate(tokenize('(2 + 3')), null);
  assert.strictEqual(F.evaluate(tokenize('2 +')), null);
});

test('allowed() keeps expressions well formed', () => {
  assert.deepStrictEqual(F.allowed([]), { num: true, op: false, open: true, close: false, depth: 0 });
  const a = F.allowed(tokenize('(2 + 3'));
  assert.ok(a.op && a.close && !a.num);
});

test('same date always gives the same puzzle', () => {
  assert.deepStrictEqual(F.generate('2026-12-13'), F.generate('2026-12-13'));
});

test('20 weeks of puzzles are valid and their solutions check out', () => {
  for (const k of dateKeys(140)) {
    const p = F.generate(k);
    const cfg = F.DAYS[p.weekday];
    assert.strictEqual(p.nums.length, 5);
    for (const x of p.nums) assert.ok(x >= cfg.min && x <= cfg.max && x < 20, k);
    assert.ok(p.target >= cfg.range[0] && p.target <= cfg.range[1], k);
    const toks = tokenize(p.solution);
    const used = toks.filter((t) => t.t === 'n').map((t) => t.v).sort((a, b) => a - b);
    assert.deepStrictEqual(used, p.nums, k + ' uses every number once');
    assert.deepStrictEqual(F.evaluate(toks), { n: p.target, d: 1 }, k + ' ' + p.solution);
    // Every day past Monday needs more than adding and subtracting.
    if (p.weekday > 0) assert.ok(!F.reachable(p.nums, '+-').has(p.target + '/1'), k);
    if (p.weekday === 6) assert.ok(!F.reachable(p.nums, '+-*').has(p.target + '/1'), k + ' Sunday needs ÷');
  }
});

test('solution counts step down through the week (about 55 on Monday to 1-6 on Sunday)', () => {
  const med = Array.from({ length: 7 }, () => []);
  for (const k of dateKeys(140)) {
    const p = F.generate(k);
    const [lo, hi] = F.DAYS[p.weekday].sols;
    assert.ok(p.solutions >= lo && p.solutions <= hi, k + ' has ' + p.solutions + ' solutions');
    med[p.weekday].push(p.solutions);
  }
  const m = med.map((a) => a.sort((x, y) => x - y)[a.length >> 1]);
  for (let i = 1; i < 6; i++) assert.ok(m[i] < m[i - 1], 'medians ' + m);
  assert.ok(m[0] >= 45 && m[0] <= 70 && m[6] >= 1 && m[6] <= 6, 'medians ' + m);
});

test('weekday and puzzle number', () => {
  assert.strictEqual(F.weekdayIndex('2026-12-07'), 0);
  assert.strictEqual(F.weekdayIndex('2026-12-13'), 6);
  assert.strictEqual(F.puzzleNumber('2026-12-07'), 1);
  assert.strictEqual(F.puzzleNumber('2027-01-01'), 26);
});
