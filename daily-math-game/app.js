{
  const F = window.Fivefold;
  const $ = (id) => document.getElementById(id);
  const SYM = F.SYM;
  const PREFIX = 'fivefold:game:';
  const FIRST = '2026-12-07';
  // The public address friends open. Change this if you host the game somewhere else.
  const GAME_URL = 'https://michaelgingrave-spec.github.io/Fantasy-Dashboard/';

  // ---------- storage (may be missing in some browsers) ----------
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* ignore */ } },
    all() {
      const out = [];
      try {
        for (let i = 0; i < localStorage.length; i++) {
          const k = localStorage.key(i);
          if (k && k.startsWith(PREFIX)) { const v = store.get(k); if (v) out.push(v); }
        }
      } catch (e) { /* ignore */ }
      return out;
    },
  };

  const fmt = (ms) => {
    const s = Math.floor(ms / 1000);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), ss = String(s % 60).padStart(2, '0');
    return h ? h + ':' + String(m).padStart(2, '0') + ':' + ss : m + ':' + ss;
  };

  let today, dateKey, puzzle, st;
  let hotData = {};

  function chooseDate() {
    today = F.localDateKey();
    const h = location.hash.slice(1);
    dateKey = /^\d{4}-\d{2}-\d{2}$/.test(h) && h >= FIRST && h < today ? h : today;
  }

  function load() {
    chooseDate();
    puzzle = F.generate(dateKey);
    st = hotData[dateKey] || store.get(PREFIX + dateKey);
    // A save from an older version of the puzzle for this date no longer applies.
    if (st && (st.target !== puzzle.target || String(st.nums) !== String(puzzle.nums))) st = null;
    st = st || {
      nums: puzzle.nums, target: puzzle.target,
      date: dateKey, status: 'idle', tokens: [], wrong: 0, startedAt: null, elapsed: 0,
      daily: dateKey === today, weekday: puzzle.weekday,
    };
    $('pastDate').max = today; $('pastDate').min = FIRST; $('pastDate').value = dateKey === today ? '' : dateKey;
    $('todayLink').hidden = dateKey === today;
    render();
  }
  const save = () => store.set(PREFIX + dateKey, st);

  // ---------- rendering ----------
  function render() {
    const playing = st.status === 'playing', over = st.status === 'won' || st.status === 'lost';
    $('dayName').textContent = puzzle.day + ' · #' + puzzle.number;
    $('dayLabel').textContent = puzzle.label;
    $('ladder').innerHTML = Array.from({ length: 7 }, (_, i) => '<i class="' + (i <= puzzle.weekday ? 'on' : '') + '"></i>').join('');
    $('ladder').setAttribute('aria-label', 'Difficulty ' + (puzzle.weekday + 1) + ' of 7');
    $('target').textContent = puzzle.target;
    document.querySelector('.goal').classList.toggle('won', st.status === 'won');

    const used = new Set(st.tokens.filter((t) => t.t === 'n').map((t) => t.i));
    $('tiles').innerHTML = puzzle.nums.map((n, i) =>
      '<button class="tile' + (st.status === 'idle' ? ' hidden' : '') + (st.status === 'won' ? ' win' : '') +
      '" data-i="' + i + '" style="animation-delay:' + i * 90 + 'ms"' +
      (used.has(i) || !playing ? ' disabled' : '') + ' aria-label="' + (st.status === 'idle' ? 'Hidden number' : n) + '">' +
      (st.status === 'idle' ? '?' : n) + '</button>').join('');

    renderExpr();
    const a = F.allowed(st.tokens);
    for (const b of document.querySelectorAll('.key')) {
      const k = b.dataset.k;
      b.disabled = !playing || (/[-+*/]/.test(k) && !a.op) || (k === '(' && !a.open) || (k === ')' && !a.close) ||
        ((k === 'back' || k === 'clear') && !st.tokens.length);
    }
    $('playArea').hidden = !playing;
    $('startArea').hidden = st.status !== 'idle';
    $('resultArea').hidden = !over;
    if (over) renderResult();
    tick();
  }

  function renderExpr() {
    const line = $('exprLine'), val = $('exprValue');
    if (!st.tokens.length) {
      line.innerHTML = '<span class="ph">' + (st.status === 'idle' ? 'Your expression goes here' : 'Tap a number to begin') + '</span>' + (st.status === 'playing' ? '<span class="caret"></span>' : '');
      val.innerHTML = '&nbsp;'; val.className = 'value';
      return;
    }
    line.innerHTML = st.tokens.map((t) => t.t === 'n' ? '<span class="n">' + t.v + '</span>' : '<span class="o">' + (t.t === 'op' ? SYM[t.v] : t.t) + '</span>').join('') +
      (st.status === 'playing' ? '<span class="caret"></span>' : '');
    // Close any open brackets for the live preview.
    const a = F.allowed(st.tokens);
    let v = null;
    if (a.op) v = F.evaluate(st.tokens.concat(Array.from({ length: a.depth }, () => ({ t: ')' }))));
    const hit = v && v.d === 1 && v.n === puzzle.target && st.tokens.filter((t) => t.t === 'n').length === 5;
    val.textContent = v ? '= ' + F.ratStr(v) + (a.depth ? ' (brackets still open)' : '') : ' ';
    val.className = 'value' + (hit ? ' hit' : '');
  }

  function tick() {
    const ms = st.status === 'playing' ? Date.now() - st.startedAt : st.elapsed;
    $('clock').textContent = fmt(ms || 0);
    $('clock').classList.toggle('done', st.status === 'won');
    if (!$('resultArea').hidden) {
      const mid = new Date(); mid.setHours(24, 0, 0, 0);
      const left = Math.max(0, mid - Date.now()), s = Math.floor(left / 1000);
      $('countdown').textContent = [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map((x) => String(x).padStart(2, '0')).join(':');
      if (dateKey === today && F.localDateKey() !== today) load();
    }
  }

  const exprText = (tokens) => tokens.map((t) => t.t === 'n' ? t.v : t.t === 'op' ? SYM[t.v] : t.t).join(' ').replace(/\( /g, '(').replace(/ \)/g, ')');

  function renderResult() {
    const won = st.status === 'won';
    $('resultTitle').textContent = won ? 'Solved in ' + fmt(st.elapsed) : 'Better luck tomorrow';
    $('resultYours').textContent = won ? exprText(st.tokens) + ' = ' + puzzle.target : 'One way to make ' + puzzle.target + ':';
    $('resultSol').textContent = won
      ? (st.wrong ? st.wrong + ' wrong ' + (st.wrong === 1 ? 'check' : 'checks') + ' · ' : '') + puzzle.solutions + ' different ' + (puzzle.solutions === 1 ? 'solution exists' : 'solutions exist')
      : puzzle.solution + ' = ' + puzzle.target;
    $('shareBtn').textContent = canShare() ? 'Share result' : 'Copy result';
  }
  // Phones get the system share sheet (Messages, WhatsApp...); computers copy to the clipboard.
  const canShare = () => !!navigator.share && matchMedia('(pointer: coarse)').matches;

  function say(text, bad) {
    $('msg').textContent = text;
    $('msg').className = 'msg' + (bad ? ' bad' : '');
    const b = $('exprBox');
    b.classList.remove('bad');
    if (bad) { void b.offsetWidth; b.classList.add('bad'); }
  }

  // ---------- actions ----------
  function push(tk) {
    if (st.status !== 'playing') return;
    const a = F.allowed(st.tokens);
    const ok = tk.t === 'n' ? a.num && !st.tokens.some((t) => t.i === tk.i) : tk.t === 'op' ? a.op : tk.t === '(' ? a.open : a.close;
    if (!ok) return;
    st.tokens.push(tk); say(''); save(); render();
  }
  function back() { if (st.status === 'playing' && st.tokens.length) { st.tokens.pop(); say(''); save(); render(); } }
  function clear() { if (st.status === 'playing') { st.tokens = []; say(''); save(); render(); } }

  function check() {
    if (st.status !== 'playing') return;
    const count = st.tokens.filter((t) => t.t === 'n').length;
    const a = F.allowed(st.tokens);
    if (count < 5) return say('Use all five numbers (' + count + ' of 5 so far)', true);
    if (a.depth) return say('Close your brackets first', true);
    const v = F.evaluate(st.tokens);
    if (!v) return say('That expression divides by zero', true);
    if (v.d === 1 && v.n === puzzle.target) {
      st.status = 'won'; st.elapsed = Date.now() - st.startedAt; save(); say('');
      render(); return;
    }
    st.wrong++; save();
    say('That makes ' + F.ratStr(v) + ', not ' + puzzle.target, true);
  }

  function start() {
    st.status = 'playing'; st.startedAt = Date.now(); st.daily = dateKey === today; save(); render();
  }
  function giveUp() {
    st.status = 'lost'; st.elapsed = Date.now() - st.startedAt; save(); say(''); render();
  }

  function shareText() {
    const won = st.status === 'won';
    return 'Fivefold #' + puzzle.number + ' · ' + puzzle.day + ' (' + puzzle.label + ')\n' +
      '🟨'.repeat(puzzle.weekday + 1) + '⬜'.repeat(6 - puzzle.weekday) + '\n' +
      (won ? '✅ Solved in ' + fmt(st.elapsed) + (st.wrong ? ' · ' + st.wrong + ' miss' + (st.wrong === 1 ? '' : 'es') : ' · no misses') : '❌ Gave up after ' + fmt(st.elapsed)) +
      '\nCan you beat my time?\n' + GAME_URL + (dateKey === today ? '' : '#' + dateKey);
  }

  // Typing numbers: "1" then "7" picks the 17 tile; a lone "1" waits briefly in case a 1x tile is next.
  let buf = '', bufTimer = null;
  function free() { const used = new Set(st.tokens.filter((t) => t.t === 'n').map((t) => t.i)); return puzzle.nums.map((v, i) => ({ v, i })).filter((x) => !used.has(x.i)); }
  function commitBuf() {
    const m = free().find((x) => String(x.v) === buf);
    buf = ''; clearTimeout(bufTimer);
    if (m) push({ t: 'n', v: m.v, i: m.i });
  }
  function typeDigit(d) {
    const cand = buf + d, f = free();
    const exact = f.some((x) => String(x.v) === cand);
    const longer = f.some((x) => String(x.v).length > cand.length && String(x.v).startsWith(cand));
    if (!exact && !longer) { if (buf) { commitBuf(); typeDigit(d); } return; }
    buf = cand; clearTimeout(bufTimer);
    if (exact && !longer) commitBuf(); else bufTimer = setTimeout(commitBuf, 700);
  }

  // ---------- stats ----------
  function stats() {
    const recs = store.all().filter((r) => r.daily && (r.status === 'won' || r.status === 'lost'));
    const won = recs.filter((r) => r.status === 'won');
    const wonDays = new Set(won.map((r) => r.date));
    const dayMs = (k) => { const [y, m, d] = k.split('-').map(Number); return Date.UTC(y, m - 1, d); };
    const keyOf = (ms) => new Date(ms).toISOString().slice(0, 10);
    let cur = 0, ms = dayMs(today);
    if (!wonDays.has(today)) ms -= 864e5;
    while (wonDays.has(keyOf(ms))) { cur++; ms -= 864e5; }
    let best = 0, run = 0, prev = null;
    for (const k of [...wonDays].sort()) { run = prev && dayMs(k) - dayMs(prev) === 864e5 ? run + 1 : 1; best = Math.max(best, run); prev = k; }
    const byDay = Array.from({ length: 7 }, (_, w) => {
      const t = won.filter((r) => r.weekday === w).map((r) => r.elapsed);
      return t.length ? Math.min(...t) : null;
    });
    return { played: recs.length, pct: recs.length ? Math.round(100 * won.length / recs.length) : 0, cur, best, byDay };
  }
  function showStats() {
    const s = stats();
    $('figs').innerHTML = [[s.played, 'Played'], [s.pct + '%', 'Solved'], [s.cur, 'Streak'], [s.best, 'Best streak']]
      .map(([v, l]) => '<div><b>' + v + '</b><span>' + l + '</span></div>').join('');
    const max = Math.max(1, ...s.byDay.filter((x) => x !== null));
    $('bars').innerHTML = F.DAYS.map((d, i) => '<div class="bar"><span>' + d.day.slice(0, 3) + '</span><div class="track"><div class="fill" style="width:' +
      (s.byDay[i] === null ? 0 : Math.max(4, 100 * s.byDay[i] / max)) + '%"></div></div><span class="t">' + (s.byDay[i] === null ? '–' : fmt(s.byDay[i])) + '</span></div>').join('');
    $('stats').showModal();
  }

  // ---------- events ----------
  $('tiles').addEventListener('click', (e) => {
    const b = e.target.closest('.tile');
    if (b && !b.disabled) { const i = Number(b.dataset.i); push({ t: 'n', v: puzzle.nums[i], i }); }
  });
  $('keys').addEventListener('click', (e) => {
    const b = e.target.closest('.key');
    if (!b || b.disabled) return;
    const k = b.dataset.k;
    if (k === 'back') back(); else if (k === 'clear') clear(); else if (k === 'enter') check();
    else if (k === '(' || k === ')') push({ t: k }); else push({ t: 'op', v: k });
  });
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || document.querySelector('dialog[open]') || e.target.tagName === 'INPUT') return;
    const k = e.key;
    if (st.status === 'idle' && k === 'Enter') { e.preventDefault(); return start(); }
    if (st.status !== 'playing') return;
    if (/^[0-9]$/.test(k)) typeDigit(k);
    else if ('+-*/'.includes(k) && k.length === 1) push({ t: 'op', v: k });
    else if (k === 'x' || k === 'X') push({ t: 'op', v: '*' });
    else if (k === '(' || k === ')') push({ t: k });
    else if (k === 'Backspace') back();
    else if (k === 'Escape') clear();
    else if (k === 'Enter') { if (buf) commitBuf(); check(); }
    else return;
    e.preventDefault();
  });
  $('startBtn').addEventListener('click', start);
  $('giveUpBtn').addEventListener('click', () => $('confirm').showModal());
  $('confirmGiveUp').addEventListener('click', () => { $('confirm').close(); giveUp(); });
  $('helpBtn').addEventListener('click', () => $('help').showModal());
  $('statsBtn').addEventListener('click', showStats);
  for (const b of document.querySelectorAll('[data-close]')) b.addEventListener('click', () => b.closest('dialog').close());
  for (const d of document.querySelectorAll('dialog')) d.addEventListener('click', (e) => { if (e.target === d) d.close(); });
  $('shareBtn').addEventListener('click', async () => {
    const text = shareText();
    if (canShare()) {
      try { await navigator.share({ text }); return; } catch (err) { if (err && err.name === 'AbortError') return; }
    }
    try { await navigator.clipboard.writeText(text); $('shareBtn').textContent = 'Copied, paste it to a friend'; }
    catch (err) { const t = $('shareText'); t.hidden = false; t.value = text; t.select(); $('shareBtn').textContent = 'Select and copy below'; }
  });
  $('pastDate').addEventListener('change', (e) => { if (e.target.value) location.hash = e.target.value; });
  $('todayLink').addEventListener('click', (e) => { e.preventDefault(); history.replaceState(null, '', location.pathname); load(); });
  window.addEventListener('hashchange', () => { say(''); load(); });

  // Weekly ladder in the help dialog.
  $('weekList').innerHTML = F.DAYS.map((d, i) => '<li' + (i === F.weekdayIndex(F.localDateKey()) ? ' class="today"' : '') + '><span>' + d.day +
    '</span><span class="lvl" style="width:' + Math.round(100 * (i + 1) / 7) + '%"></span><span>' + d.label + '</span></li>').join('');

  function boot(data) {
    hotData = (data && data.games) || {};
    load();
    setInterval(tick, 250);
    if (!store.get('fivefold:seenHelp')) { store.set('fivefold:seenHelp', true); $('help').showModal(); }
  }
  const hot = window.claude && window.claude.hot;
  if (hot && hot.snapshot) hot.snapshot(() => ({ games: { [dateKey]: st } }));
  if (hot && hot.ready) hot.ready(boot); else boot((hot && hot.data) || {});
}
