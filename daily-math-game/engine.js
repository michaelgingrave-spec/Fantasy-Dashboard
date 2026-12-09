/*
 * Fivefold puzzle engine: exact fractions, a solver, the daily generator and
 * the expression checker. No DOM code here, so it also runs under Node tests.
 */
(function (root) {
  'use strict';

  // ---------- Exact rational arithmetic ----------
  function gcd(a, b) {
    a = Math.abs(a); b = Math.abs(b);
    while (b) { const t = a % b; a = b; b = t; }
    return a;
  }
  function rat(n, d) {
    if (d === undefined) d = 1;
    if (d === 0) return null;
    if (d < 0) { n = -n; d = -d; }
    const g = gcd(n, d) || 1;
    return { n: n / g, d: d / g };
  }
  const OPS = {
    '+': (a, b) => rat(a.n * b.d + b.n * a.d, a.d * b.d),
    '-': (a, b) => rat(a.n * b.d - b.n * a.d, a.d * b.d),
    '*': (a, b) => rat(a.n * b.n, a.d * b.d),
    '/': (a, b) => (b.n === 0 ? null : rat(a.n * b.d, a.d * b.n)),
  };
  const PREC = { '+': 1, '-': 1, '*': 2, '/': 2 };
  const key = (r) => r.n + '/' + r.d;
  const ratStr = (r) => (r.d === 1 ? String(r.n) : r.n + '/' + r.d);

  // ---------- Seeded random numbers (same puzzle for everyone on a date) ----------
  function hashStr(s) {
    let h = 1779033703 ^ s.length;
    for (let i = 0; i < s.length; i++) {
      h = Math.imul(h ^ s.charCodeAt(i), 3432918353);
      h = (h << 13) | (h >>> 19);
    }
    return h >>> 0;
  }
  function mulberry32(a) {
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ---------- Solver ----------
  // For every subset of the numbers, the values it can make, how many distinct
  // expressions make each value, and one example expression tree.
  // Returns the Map for the full set: key -> { v, count, tree }.
  function reachable(nums, ops) {
    const n = nums.length;
    const full = (1 << n) - 1;
    const memo = new Array(full + 1);
    const useAdd = ops.includes('+'), useSub = ops.includes('-');
    const useMul = ops.includes('*'), useDiv = ops.includes('/');
    for (let i = 0; i < n; i++) {
      const v = rat(nums[i]);
      memo[1 << i] = new Map([[key(v), { v, count: 1, tree: { leaf: i, v, ugly: 0 } }]]);
    }
    // Keep the most natural example per value: avoid negatives, fractions,
    // and do-nothing steps like x × 1 or x ÷ 1.
    const put = (map, v, count, op, l, r) => {
      if (!v) return;
      let ugly = l.ugly + r.ugly + (v.n < 0 ? 4 : 0) + (v.d !== 1 ? 3 : 0) + (op === '/' ? 1 : 0);
      if ((op === '*' || op === '/') && (r.v.n === r.v.d || (op === '*' && l.v.n === l.v.d))) ugly += 3;
      const k = key(v);
      const e = map.get(k);
      if (!e) map.set(k, { v, count, tree: { op, l, r, v, ugly } });
      else {
        e.count += count;
        if (ugly < e.tree.ugly) e.tree = { op, l, r, v, ugly };
      }
    };
    for (let mask = 1; mask <= full; mask++) {
      if (memo[mask]) continue;
      const map = new Map();
      // Each unordered split once: sub holds the lowest set bit of mask.
      const low = mask & -mask;
      for (let sub = (mask - 1) & mask; sub > 0; sub = (sub - 1) & mask) {
        if (!(sub & low)) continue;
        const other = mask ^ sub;
        for (const A of memo[sub].values()) {
          for (const B of memo[other].values()) {
            const c = A.count * B.count;
            if (useAdd) put(map, OPS['+'](A.v, B.v), c, '+', A.tree, B.tree);
            if (useMul) put(map, OPS['*'](A.v, B.v), c, '*', A.tree, B.tree);
            if (useSub) {
              put(map, OPS['-'](A.v, B.v), c, '-', A.tree, B.tree);
              put(map, OPS['-'](B.v, A.v), c, '-', B.tree, A.tree);
            }
            if (useDiv) {
              put(map, OPS['/'](A.v, B.v), c, '/', A.tree, B.tree);
              put(map, OPS['/'](B.v, A.v), c, '/', B.tree, A.tree);
            }
          }
        }
      }
      memo[mask] = map;
    }
    return memo[full];
  }

  const SYM = { '+': '+', '-': '−', '*': '×', '/': '÷' };
  // Print a tree with only the brackets it needs.
  function treeToString(t, nums) {
    if (t.leaf !== undefined) return String(nums[t.leaf]);
    const wrap = (child, right) => {
      const s = treeToString(child, nums);
      if (child.leaf !== undefined) return s;
      const pc = PREC[child.op], pp = PREC[t.op];
      const needs = pc < pp || (right && pc === pp && (t.op === '-' || t.op === '/'));
      return needs ? '(' + s + ')' : s;
    };
    return wrap(t.l, false) + ' ' + SYM[t.op] + ' ' + wrap(t.r, true);
  }

  // ---------- Daily difficulty ladder (Monday = 0 ... Sunday = 6) ----------
  // need:  the target must be makeable with these operations
  // avoid: ...but NOT makeable with only these (forces a harder operation)
  // sols:  how many distinct expressions should hit the target (lower = harder).
  //        Roughly halves each day: ~55 on Monday down to 1-6 on Sunday.
  const DAYS = [
    { day: 'Monday',    label: 'Easy',     min: 1, max: 12, range: [20, 80],  need: '+-*',  avoid: null,  sols: [45, 70] },
    { day: 'Tuesday',   label: 'Easy+',    min: 1, max: 15, range: [25, 100], need: '+-*',  avoid: '+-',  sols: [26, 40] },
    { day: 'Wednesday', label: 'Medium',   min: 2, max: 19, range: [30, 150], need: '+-*',  avoid: '+-',  sols: [16, 24] },
    { day: 'Thursday',  label: 'Medium+',  min: 2, max: 19, range: [40, 200], need: '+-*',  avoid: '+-',  sols: [10, 15] },
    { day: 'Friday',    label: 'Hard',     min: 2, max: 19, range: [60, 300], need: '+-*/', avoid: '+-',  sols: [6, 9] },
    { day: 'Saturday',  label: 'Hard+',    min: 2, max: 19, range: [100, 400], need: '+-*/', avoid: '+-', sols: [3, 5] },
    { day: 'Sunday',    label: 'Fiendish', min: 2, max: 19, range: [100, 500], need: '+-*/', avoid: '+-*', sols: [1, 6] },
  ];

  const EPOCH = Date.UTC(2026, 11, 7); // Monday 7 December 2026 is puzzle #1

  function parseKey(dateKey) {
    const [y, m, d] = dateKey.split('-').map(Number);
    return { y, m, d };
  }
  function weekdayIndex(dateKey) {
    const { y, m, d } = parseKey(dateKey);
    return (new Date(Date.UTC(y, m - 1, d)).getUTCDay() + 6) % 7;
  }
  function puzzleNumber(dateKey) {
    const { y, m, d } = parseKey(dateKey);
    return Math.round((Date.UTC(y, m - 1, d) - EPOCH) / 86400000) + 1;
  }
  function localDateKey(date) {
    const d = date || new Date();
    const p = (x) => String(x).padStart(2, '0');
    return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate());
  }

  function generate(dateKey) {
    const w = weekdayIndex(dateKey);
    const cfg = DAYS[w];
    const rnd = mulberry32(hashStr('fivefold:' + dateKey));
    for (let attempt = 0; attempt < 200; attempt++) {
      const nums = [];
      while (nums.length < 5) {
        const x = cfg.min + Math.floor(rnd() * (cfg.max - cfg.min + 1));
        // at most two copies of any number
        if (nums.filter((y) => y === x).length < 2) nums.push(x);
      }
      nums.sort((a, b) => a - b);
      const need = reachable(nums, cfg.need);
      const avoid = cfg.avoid ? reachable(nums, cfg.avoid) : null;
      const all = cfg.need === '+-*/' ? need : reachable(nums, '+-*/');
      const cands = [];
      for (const [k, e] of need) {
        if (e.v.d !== 1) continue;
        const t = e.v.n;
        if (t < cfg.range[0] || t > cfg.range[1]) continue;
        if (avoid && avoid.has(k)) continue;
        cands.push({ target: t, count: all.get(k).count, tree: e.tree });
      }
      const fit = cands.filter((c) => c.count >= cfg.sols[0] && c.count <= cfg.sols[1]);
      if (!fit.length) continue;
      fit.sort((a, b) => a.target - b.target);
      const pick = fit[Math.floor(rnd() * fit.length)];
      return {
        date: dateKey,
        number: puzzleNumber(dateKey),
        weekday: w,
        day: cfg.day,
        label: cfg.label,
        nums,
        target: pick.target,
        solutions: pick.count,
        solution: treeToString(pick.tree, nums),
      };
    }
    throw new Error('Could not build a puzzle for ' + dateKey);
  }

  // ---------- Checking a player's expression ----------
  // tokens: { t: 'n', v } | { t: 'op', v: '+'|'-'|'*'|'/' } | { t: '(' } | { t: ')' }
  // Returns a rational, or null if the expression is incomplete or divides by 0.
  function evaluate(tokens) {
    let i = 0;
    const peek = () => tokens[i];
    function factor() {
      const tk = tokens[i++];
      if (!tk) return null;
      if (tk.t === 'n') return rat(tk.v);
      if (tk.t === '(') {
        const v = expr();
        if (!v || !tokens[i] || tokens[i].t !== ')') return null;
        i++;
        return v;
      }
      return null;
    }
    function term() {
      let v = factor();
      while (v && peek() && peek().t === 'op' && PREC[peek().v] === 2) {
        const op = tokens[i++].v;
        const r = factor();
        v = r ? OPS[op](v, r) : null;
      }
      return v;
    }
    function expr() {
      let v = term();
      while (v && peek() && peek().t === 'op' && PREC[peek().v] === 1) {
        const op = tokens[i++].v;
        const r = term();
        v = r ? OPS[op](v, r) : null;
      }
      return v;
    }
    const v = expr();
    return v && i === tokens.length ? v : null;
  }

  // Which token kinds may come next (keeps every expression well formed).
  function allowed(tokens) {
    const last = tokens[tokens.length - 1];
    let open = 0;
    for (const tk of tokens) open += tk.t === '(' ? 1 : tk.t === ')' ? -1 : 0;
    const afterValue = last && (last.t === 'n' || last.t === ')');
    return { num: !afterValue, op: !!afterValue, open: !afterValue, close: !!afterValue && open > 0, depth: open };
  }

  const api = {
    rat, OPS, ratStr, reachable, treeToString, DAYS, generate, evaluate, allowed,
    weekdayIndex, puzzleNumber, localDateKey, SYM,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Fivefold = api;
})(typeof self !== 'undefined' ? self : this);
