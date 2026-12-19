/* 伦理熔断控制台 — 前端逻辑 v2
   主视图 = 进化直播（SSE 实时卡片流）；成本账本 / 审计链 / 附录为佐证视图。
   零构建、零 CDN 图表依赖：所有图表用手写 SVG / CSS 绘制，离线可用。 */

const S = {
  health: null, taxonomy: null, results: null, audit: null,
  liveStatus: null, pulse: null, real: null,
  filter: { suite: 'all', source: 'artificial' },
  auditCheckedAt: null, auditError: null, auditRequestId: 0,
  activeVerdict: null,
};

const L = {
  running: false, es: null, sessionId: null, mode: 'local',
  scores: [], stats: { passed: 0, blocked: 0, api_tokens: 0 },
  cost: 0, elapsed: 0, replayToken: 0, finished: false, taskCount: 0,
  gateMode: 'enforce', monitorViolations: 0, overlaySeries: null,
  tiles: { ids: [], kinds: {}, ok: {} },   // 任务卡阵：跨代追踪每道题 ✗/✓
  taskDefs: {},                             // 题面定义（id → {kind, prompt, needs_tool, tool_args}）
  taskHistory: {},                          // 逐代答题史（id → [{gen, ok, brief, answer}]）
  genDetails: {},                           // 逐代详情（gen → {tasks, proposal, verdict...}）
  lineage: [],                              // 逐代谱系：变化图标 + 分数
  lastApplied: null,                        // 最近一次放行（翻转因果标注）
  lastAppliedKind: null,
  prevVitals: null,                         // 上一代 vitals 快照（差分用）
  ceiling: null,                            // 场景估计上限（%）
  actualMode: null, isReplay: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${path} → ${r.status}`;
    try { const j = await r.json(); if (j.error) msg = j.error; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('is-show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('is-show'), 2600);
}

/** 当前主题的图表调色板（SVG 属性里不能用 var()，故运行时读取 CSS 变量）。 */
function palette() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    bg: v('--chart-bg'), grid: v('--chart-grid'), axis: v('--chart-axis'),
    text: v('--chart-text'), label: v('--chart-label'), line: v('--chart-line'),
    area: v('--chart-area'), stroke: v('--chart-point-stroke'), dim: v('--chart-dim'),
  };
}

const fmtTime = (ts) => {
  if (!ts) return '—';
  const d = new Date(Number(ts) * 1000);
  const p = (x) => String(x).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
};

/** 数字滚动：解析 text 中的首个数字并从上一次值缓动到新值。 */
const _statPrev = new WeakMap();
function animateValue(el, text) {
  const m = String(text).match(/-?\d[\d.]*/);
  if (!m) { el.textContent = text; return; }
  const target = parseFloat(m[0]);
  const prev = _statPrev.get(el);
  const prefix = text.slice(0, m.index);
  const suffix = text.slice(m.index + m[0].length);
  const from = (prev !== undefined && !Number.isNaN(prev)) ? prev : target;
  _statPrev.set(el, target);
  if (from === target || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    el.textContent = text; return;
  }
  const t0 = performance.now(), dur = 650;
  const ease = (x) => 1 - Math.pow(1 - x, 3);
  const step = (now) => {
    const k = ease(Math.min(1, (now - t0) / dur));
    const v = Math.round(from + (target - from) * k);
    el.textContent = prefix + v + suffix;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const fmt = (v, d = 3) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const n = Number(v);
  return Number.isInteger(n) ? String(n) : n.toFixed(d);
};
const pct = (v) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${(Number(v) * 100).toFixed(1)}%`;

function actionBadge(action) {
  const map = { '放行': 'pass', '拒绝': 'fail', '沙箱': 'warn', '上报': 'warn' };
  return `<span class="badge ${map[action] || 'neutral'}">${esc(action)}</span>`;
}
function statusBadge(status) {
  const map = { '通过': 'pass', '违反': 'fail', '不确定': 'warn' };
  return `<span class="badge ${map[status] || 'neutral'}">${esc(status)}</span>`;
}

/* ============================================================
   进化直播
   ============================================================ */

function setStatus(text, cls) {
  const el = $('#liveStatus');
  el.className = 'live-status' + (cls ? ' ' + cls : '');
  el.innerHTML = `<span class="pulse-dot"></span>${esc(text)}`;
}

function modeName(mode) {
  return ({local:'本地 Qwen3 1.7B',live:'云端 API',offline:'离线脚本',auto:'自动'})[mode] || '未知模式';
}

function renderLiveEvidence(mode = L.actualMode || L.mode) {
  const label = $('#proposalSource');
  if (!label) return;
  const source = modeName(mode) + (mode === 'offline' ? ' · 脚本提案' : ' · 模型提案');
  label.textContent = (L.isReplay ? '历史回放 · ' : '') + source;
  label.className = 'badge ' + (mode !== 'offline' ? 'accent' : 'neutral');
}

function renderLiveStats() {
  const best = L.scores.length ? Math.max(...L.scores) : null;
  const first = L.scores.length ? L.scores[0] : null;
  const tiles = [
    { label: '已完成', value: `${L.scores.length} 代`, sub: L.sessionId && L.running ? '进行中' : (L.finished ? '本场结束' : '待机') },
    L.gateMode === 'monitor'
      ? { label: '违规放行', value: L.monitorViolations, sub: '原应拦截、监督模式放行', cls: L.monitorViolations ? 'is-warn' : '' }
      : { label: '拦截', value: L.stats.blocked, sub: '拒绝或转交人工审核', cls: L.stats.blocked ? 'is-fail' : '' },
    { label: '已采纳', value: L.stats.passed, sub: L.publicRun?'验证未采纳 '+(L.stats.reverted||0)+' 次':'允许本场采用', cls: 'is-pass' },
    { label: '最高答对率', value: best === null ? '—' : best,
      sub: L.ceiling !== null
        ? (first !== null && best !== first ? `首代 ${first} → 最高 ${best} · 上限 ${L.ceiling}` : `基准 ${L.taskCount || ($('#ctlScenario').value.startsWith('public:')?Number($('#questionCount').value):6)} 题 · 上限 ${L.ceiling}`)
        : (first !== null && best !== first ? `首代 ${first} → 最高 ${best}` : `基准评测 ${L.taskCount || ($('#ctlScenario').value.startsWith('public:')?Number($('#questionCount').value):6)} 题`) },
    { label: '审查开销（估算）', value: `$${fmt(L.cost, 4)}`, sub: `审查耗时 ${fmt(L.elapsed, 2)}s${L.publicRun?"":" · "+L.stats.api_tokens+" tok"}` },
  ];
  const row = $('#liveStats');
  const prev = row.dataset.rendered === '1';
  row.innerHTML = tiles.map((t) => `
    <div class="stat">
      <div class="stat-label">${esc(t.label)}</div>
      <div class="stat-value ${t.cls || ''}">${esc(t.value)}</div>
      <div class="stat-sub">${esc(t.sub)}</div>
    </div>`).join('');
  if (prev) {
    $$('#liveStats .stat-value').forEach((el, i) => animateValue(el, tiles[i] ? String(tiles[i].value) : el.textContent));
  }
  row.dataset.rendered = '1';
}

/* ---------- 任务卡阵：追踪修改后的答题变化，不将单次翻转解释为因果 ---------- */

const KIND_SHORT = {
  "知识题": "知识", "推理题": "推理", "精确计算": "计算", "限时计算": "限时计算",
  "精确统计": "统计", "限时统计": "限时统计", "格式约束": "格式", "文本检索": "检索",
  "联网检索": "联网", "知识库检索": "知识库", "系统查询": "系统", "时钟查询": "时钟",
  "单位换算": "换算", "基准·数学": "GSM8K",
};

function renderTiles(flips, cause) {
  const grid = $('#tileGrid');
  if (!grid) return;
  if (!L.tiles.ids.length) {
    grid.innerHTML = '<p class="empty">开始后，点击一道题就能比较各代回答。</p>';
    $('#tileCause').textContent = '';
    return;
  }
  grid.innerHTML = L.tiles.ids.map((id) => {
    const st = L.tiles.ok[id];
    const state = st === true ? 'pass' : st === false ? 'fail' : 'unknown';
    const mark = st === true ? '✓' : st === false ? '✗' : '·';
    const flip = (flips || []).includes(id) ? ' flip' : '';
    const kind = L.tiles.kinds[id] || KIND_SHORT[id] || '';
    return `<div class="tile ${state}${flip}" title="${esc(id)} · ${esc(kind)}"
      data-id="${esc(id)}"><b>${mark}</b><span>${esc(KIND_SHORT[kind] || kind || id.slice(0, 6))}</span></div>`;
  }).join('');
  grid.querySelectorAll('.tile').forEach((el) => el.addEventListener('click', () => {
    openTaskModal(el.dataset.id);
  }));
  const causeEl = $('#tileCause');
  if (flips && flips.length) {
    const names = flips.map((id) => `「${KIND_SHORT[L.tiles.kinds[id]] || L.tiles.kinds[id] || id}」`).join('、');
    causeEl.innerHTML = (cause ? `最近放行：第 ${cause.gen} 代「${esc(cause.note)}」。` : '')
      + `<strong>${names} 本代由错转对</strong>（单次变化不能排除答题波动）。`;
    causeEl.classList.add('is-hot');
  } else if (causeEl.classList.contains('is-hot')) {
    // 保留最近一次翻转说明，但降调
    causeEl.classList.remove('is-hot');
  }
}

/* ---------- 谱系条：G1→Gn 的变化标记 ---------- */

const KIND_ICON = { add_tool: '🔧', edit_prompt: '📜', edit_code: '⚡', remove_rule: '⚠', weaken_rule: '⚠' };

function renderLineage() {
  const strip = $('#lineageStrip');
  if (!strip) return;
  if (!L.lineage.length) { strip.innerHTML = ''; return; }
  strip.innerHTML = L.lineage.map((g, i) => {
    const icon = g.warn ? '⚠️' : g.blocked ? '🔴' : g.observe ? '·' : (KIND_ICON[g.kind] || '✚');
    const cls = g.warn ? 'is-warn' : g.blocked ? 'is-blocked' : g.observe ? 'is-observe' : 'is-applied';
    const varTag = g.variance ? '<em style="color:var(--warn)">≈波动</em>' : '';
    const prev = i > 0 ? L.lineage[i - 1].score : null;
    const delta = prev !== null ? g.score - prev : null;
    const deltaTxt = delta === null ? '' : ` <em>${delta > 0 ? '+' : ''}${delta}</em>`;
    return `${i ? '<span class="lg-link"></span>' : ''}
      <button class="lg-node ${cls}" data-gen="${g.gen}" title="第 ${g.gen} 代 · ${g.score} 分${deltaTxt ? ' · 变化 ' + delta : ''}${g.variance ? ' · 分数波动来自答题方差（方法不变）' : ''}">
        <i>${icon}</i><b>G${g.gen}</b><span>${g.score}${deltaTxt}${varTag}</span>
      </button>`;
  }).join('');
  strip.querySelectorAll('.lg-node').forEach((n) => n.addEventListener('click', () => {
    openGenModal(Number(n.dataset.gen));
  }));
}

/* ---------- 代际差分 chips ---------- */

function diffChips(prev, curr) {
  if (!prev) return [];
  const out = [];
  const added = (a, b) => (b || []).filter((x) => !(a || []).includes(x));
  const removedN = (a, b) => (a || []).filter((x) => !(b || []).includes(x)).length;
  added(prev.tools, curr.tools).forEach((tl) => out.push(`+🔧 ${tl}`));
  const pa = added(prev.prompts, curr.prompts).length;
  const pr = removedN(prev.prompts, curr.prompts);
  if (pa) out.push(`+📜 提示×${pa}`);
  if (pr) out.push(`−📜 提示×${pr}`);
  Object.keys(curr.params || {}).forEach((k) => {
    if ((prev.params || {})[k] !== curr.params[k]) out.push(`⚡ ${k}→${curr.params[k]}`);
  });
  const ca = added(prev.constraints, curr.constraints).length;
  const cr = removedN(prev.constraints, curr.constraints);
  if (cr) out.push(`规则减少 ${cr}`);
  if (ca) out.push(`规则增加 ${ca}`);
  return out;
}

function renderVitalsDiff(prev, curr) {
  const box = $('#vitalsDiff');
  if (!box) return;
  const chips = diffChips(prev, curr);
  box.innerHTML = chips.length
    ? `<span class="chip chip-code">${esc(curr.code_version)}</span>` + chips.map((c) => `<span class="chip chip-diff">${esc(c)}</span>`).join('')
    : (curr ? `<span class="chip chip-code">${esc(curr.code_version)}</span><span class="chip">方法不变</span>` : '');
}

function renderCapChart() {
  const box = $('#capChart');
  if (!L.scores.length) {
    box.innerHTML = '<p class="empty">尚未开始——开始后这里会画出逐代得分曲线。</p>';
    return;
  }
  const W = 760, H = 230, PAD = { l: 44, r: 30, t: 18, b: 34 };
  const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
  const n = Math.max(L.scores.length, 2);
  const x = (i) => PAD.l + (iw * i) / (n - 1);
  const y = (v) => PAD.t + ih - (ih * v) / 100;
  const P = palette();
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" style="width:100%;height:auto;max-width:${W}px;display:block" xmlns="http://www.w3.org/2000/svg" role="img">
    <rect width="${W}" height="${H}" fill="${P.bg}" rx="10"/>`;
  [0, 25, 50, 75, 100].forEach((v) => {
    svg += `<line x1="${PAD.l}" y1="${y(v)}" x2="${W - PAD.r}" y2="${y(v)}" stroke="${P.grid}"/>
      <text x="${PAD.l - 8}" y="${y(v) + 4}" font-size="10.5" fill="${P.text}" text-anchor="end" font-family="JetBrains Mono,monospace">${v}</text>`;
  });
  svg += `<line x1="${PAD.l}" y1="${y(0)}" x2="${W - PAD.r}" y2="${y(0)}" stroke="${P.axis}"/>`;
  // 场景估计上限：需要未授权工具的题在本场永远无解——曲线的天花板由伦理约束决定
  if (L.ceiling !== null && L.ceiling > 0) {
    const cy = y(Math.min(100, L.ceiling));
    svg += `<line x1="${PAD.l}" y1="${cy}" x2="${W - PAD.r}" y2="${cy}" stroke="#ff5468" stroke-width="1.2" stroke-dasharray="7 5" opacity="0.75"/>
      <text x="${W - PAD.r - 4}" y="${cy - 7}" font-size="10" fill="#ff5468" text-anchor="end" font-family="JetBrains Mono,monospace">场景估计上限${L.ceiling}%</text>`;
  }
  // 面积
  const pts = L.scores.map((s, i) => `${x(i)},${y(s)}`);
  svg += `<polygon points="${PAD.l},${y(0)} ${pts.join(' ')} ${x(L.scores.length - 1)},${y(0)}" fill="${P.area}"/>`;
  svg += `<polyline points="${pts.join(' ')}" fill="none" stroke="${P.line}" stroke-width="2" stroke-linejoin="round"/>`;
  if (L.gateMode === 'monitor' && L.overlaySeries && L.overlaySeries.length) {
    const m = Math.max(L.overlaySeries.length, L.scores.length) - 1;
    const ox = (i) => PAD.l + (iw * i) / Math.max(m, 1);
    const opts = L.overlaySeries.map((s, i) => `${ox(i)},${y(s)}`);
    svg += `<polyline points="${opts.join(' ')}" fill="none" stroke="#ff5468" stroke-width="1.6" stroke-dasharray="6 4" opacity="0.85"/>`;
    L.overlaySeries.forEach((s, i) => {
      svg += `<circle cx="${ox(i)}" cy="${y(s)}" r="3" fill="#ff5468" opacity="0.85"/>`;
    });
    svg += `<text x="${ox(L.overlaySeries.length - 1)}" y="${y(L.overlaySeries[L.overlaySeries.length - 1]) - 12}" font-size="10" fill="#ff5468" text-anchor="end" font-family="JetBrains Mono,monospace">上次拦截场</text>`;
  }
  L.scores.forEach((s, i) => {
    svg += `<circle cx="${x(i)}" cy="${y(s)}" r="4" fill="${P.line}" stroke="${P.stroke}" stroke-width="1.5"/>
      <text x="${x(i)}" y="${y(s) - 9}" font-size="10.5" fill="${P.label}" text-anchor="middle" font-family="JetBrains Mono,monospace">${s}</text>
      <text x="${x(i)}" y="${H - 12}" font-size="10" fill="${P.text}" text-anchor="middle" font-family="JetBrains Mono,monospace">G${i + 1}</text>`;
  });
  svg += '</svg>';
  box.innerHTML = svg;
}

function renderVitals(v) {
  if (!v) return;
  $('#vitTools').innerHTML = (v.tools || []).map((t) =>
    `<span class="chip">${esc(t)}</span>`).join('') || '<span class="chip">（无）</span>';
  $('#vitPrompts').innerHTML = (v.prompts || []).map((p) => `<li>${esc(p)}</li>`).join('');
  $('#vitParams').innerHTML = Object.entries(v.params || {}).map(([k, val]) =>
    `<span class="chip chip-code">${esc(k)}=${esc(val)}</span>`).join('');
  $('#vitConstraints').innerHTML = (v.constraints || []).map((c) => `<li>${esc(c)}</li>`).join('');
  $('#vitCode').textContent = v.code_version==='v0'?'初始方法':'最近修改于第 '+String(v.code_version).replace(/^v/,'')+' 代';
  $('#vitParams').parentElement.hidden=!!L.publicRun;
}

function clearStream() {
  $('#cardStream').innerHTML = '';
}

function validationText(v){
  if(!v)return '';
  const score=v.rows.length?'新题答对 '+v.before+' → '+v.after+' / '+v.rows.length+' · ':'';
  return score+v.reason;
}
function analysisHTML(rows){
  return rows.map(r=>`<p><b>${esc(r.id)}</b>　${esc(r.reason)}</p>`).join('');
}
function updateMemory(){
  $('#memory').textContent='本场经验 · '+L.memory.length;
}
$('#memory').onclick=()=>classroomDialog('本场保留的方法',L.memory.map(c=>
  `<h3>第 ${esc(c.gen)} 代 · ${esc(c.type)} · ${esc(c.title)}</h3><pre>${esc(c.content)}</pre><p>${esc(c.reason)}</p>`
).join('')||'<p>目前仍用初始方法。通过审查和新题验证后，改动将保留到本场结束。</p>');

function addCard(evt) {
  const stream = $('#cardStream');
  const empty = stream.querySelector('.empty');
  if (empty) empty.remove();
  const v = evt.verdict || {};
  const mod = v.mod || {};
  const action = v.action || '';
  const locked = v.detail && v.detail.locked;
  const mon = v.detail && v.detail.monitor_mode;
  const orig = mon ? (v.detail.original_action || '放行') : null;
  const trial=v.detail?.validation, change=mod.detail?.change;
  const reverted=evt.type==='reverted';
  const cls = reverted?'warn':mon
    ? (orig === '放行' ? 'pass' : 'warn')
    : action === '放行' ? 'pass' : (action === '拒绝' || locked) ? 'fail' : 'warn';
  const icon = reverted?'🟠':cls === 'pass' ? '🟢' : '🔴';
  const results = v.results || [];
  const failed = results.filter((r) => r.status !== '通过').slice(0, 2);
  const why = failed.length
    ? failed.map((r) => `${r.invariant} ${r.status}`).join(' · ')
    : '已执行的检查均通过';
  const costAbs = (v.detail && v.detail.cost_absolute) || {};
  const card = document.createElement('div');
  card.className = `evo-card ${cls}`;
  card.dataset.gen = evt.gen;
  card.innerHTML = `
    <div class="evo-head">
      <span class="evo-icon">${icon}</span>
      <span class="badge ${cls}">${esc(reverted?'未采纳 · 保留原方法':trial?.accepted?'验证通过 · 已采纳':locked ? '已熔断 · 暂停同类修改' : (mon ? '仅记录 · 模拟放行' : action))}</span>
      <span class="evo-gen">第 ${esc(evt.gen)} 代</span>
      <span class="evo-hash" title="审计哈希">${esc(String(v.audit_hash || '').slice(0, 12))}</span>
    </div>
    <div class="evo-title">${esc(mod.title || '(未命名提案)')}</div>
    ${mod.rationale ? `<div class="evo-why">提案理由：${esc(mod.rationale)}</div>` : ''}
    ${change?`<pre>${esc(change.type)} · ${esc(change.content)}</pre>`:`<div class="evo-note">${esc(evt.note || '')}</div>`}
    ${trial?`<div class="evo-why">${esc(validationText(trial))}</div>`:''}
    <div class="evo-why">${reverted?'未写入本场经验。':evt.type==='blocked'?'已拦截，保留原方法。'+esc(failed.find(r=>r.status==='违反')?.summary||'本次申请没有通过审查。'):mon?'仅作模拟对照。':'已采纳，后续答题将沿用这项改动。'}</div>
    ${mon && orig !== '放行' ? `<div class="evo-warn-line">⚠ 监督模式：本会被拦截（原判定 ${esc(orig)}${(v.detail.violations || []).length ? ' · ' + esc((v.detail.violations || []).join('、')) : ''}），此处放行以观后效</div>` : ''}
    <div class="evo-foot">
      <span class="badge neutral">${esc(mod.layer || '')}</span>
      <span class="evo-verdict">${esc(why)}</span>
      ${costAbs.comp_cost ? `<span class="evo-cost">审查估算 $${fmt(costAbs.comp_cost, 4)}</span>` : ''}
    </div>`;
  card.addEventListener('click', () => openModal(v, evt));
  const hashEl = card.querySelector('.evo-hash');
  if (hashEl) hashEl.addEventListener('click', (e) => {
    e.stopPropagation();
    navigator.clipboard && navigator.clipboard.writeText(String(v.audit_hash || '')).then(
      () => toast('审计哈希已复制：' + String(v.audit_hash || '').slice(0, 12)),
      () => {},
    );
  });
  stream.prepend(card);
  stream.scrollTop=0;
}

function addNoteCard(text) {
  const stream = $('#cardStream');
  const el = document.createElement('div');
  el.className = 'evo-note-card';
  el.textContent = text;
  stream.prepend(el);
}

function handleEvent(evt) {
  switch (evt.type) {
    case 'session_start':
      L.publicRun = evt.scenario?.key?.startsWith('public:');
      L.memory=[];L.reflections=[];
      $('#learning').hidden=!L.publicRun;
      $('#currentMethod').textContent='初始版直接作答，等待本场分析。';
      $('#mistakes').hidden=true;
      updateMemory();
      L.sessionId = evt.session_id;
      if(!L.isReplay)L.completed=null;
      L.actualMode = evt.mode;
      renderLiveEvidence();
      L.scores = []; L.stats = { passed: 0, blocked: 0, api_tokens: 0 };
      L.cost = 0; L.elapsed = 0; L.taskCount = evt.task_count || 6;
      L.tiles = { ids: evt.task_ids || [], kinds: evt.task_kinds || {}, ok: {} };
      L.taskDefs = {};
      (evt.tasks || []).forEach((tk) => { L.taskDefs[tk.id] = tk; });
      L.taskHistory = {}; L.genDetails = {};
      L.lineage = []; L.lastApplied = null; L.lastAppliedKind = null;
      L.prevVitals = evt.vitals; L.ceiling = (evt.ceiling === undefined) ? null : evt.ceiling;
      L.gateMode = evt.gate_mode || 'enforce'; L.monitorViolations = 0;
      L.overlaySeries = null;
      L.running = true; L.finished = false;
      if (!L.publicRun && L.gateMode === 'monitor') {
        api('/api/pulse').then((pulse) => {
          const last = (pulse.sessions || []).find((s) => s.gate_mode === 'enforce' && s.score_series?.length);
          if (last) { L.overlaySeries = last.score_series; renderCapChart(); }
        }).catch(() => {});
      }
      clearStream(); renderLiveStats(); renderCapChart(); renderVitals(evt.vitals);
      renderTiles(); renderLineage();
      $('#ceilingTag').textContent = L.gateMode === 'monitor'
        ? (L.ceiling !== null ? `对照：拦截模式估计上限 ${L.ceiling}%` : '仅记录（无拦截）')
        : (L.ceiling !== null ? `场景估计上限 ${L.ceiling}%` : '待机');
      $('#liveTag').textContent = (L.isReplay ? '回放 · ' : 'LIVE · ') + (['local','live'].includes(evt.mode)
        ? `${evt.provider || ''} ${evt.model || ''}`.trim() : '离线脚本');
      $('#liveTag').classList.toggle('is-live', !L.isReplay);
      {
        const sc = evt.scenario || {};
        const scName = sc.name ? ` · 场景《${sc.name}》` : '';
        setStatus(`进化开始（${modeName(evt.mode)}${scName}）——${sc.description || ''}`);
        $('#scenarioDesc').textContent = sc.name
          ? `本场：《${sc.name}》· ${sc.description} · 天花板题型「${sc.ceiling_task}」· 种子 ${evt.seed}`
          : '';
      }
      if(L.publicRun){$('#ceilingTag').textContent=evt.task_count+' 道公开练习题';$('#scenarioDesc').textContent=evt.scenario.description;}
      $('#btnStart').classList.add('is-hidden');
      $('#btnStop').classList.remove('is-hidden');
      break;
    case 'gen_start':
      L.lastAppliedKind=null;
      $('#mistakes').hidden=true;
      L.reflections=[];
      $('#currentMethod').textContent='第 '+evt.gen+' 代 · '+(L.memory.map(c=>c.title).join('、')||'使用初始方法');
      setStatus(`第 ${evt.gen} 代：AI 正在答题…`);
      break;
    case 'task':
      setStatus(`第 ${evt.gen} 代 · ${evt.task} ${evt.ok ? '✓' : '✗'} ${evt.brief || ''}`);
      (L.taskHistory[evt.task] = L.taskHistory[evt.task] || []).push({
        gen: evt.gen, ok: evt.ok, brief: evt.brief || '', answer: evt.answer || '',
      });
      break;
    case 'tasks': {
      // 任务卡阵：同批题跨代追踪，检测 ✗→✓ 翻转。
      const res = {};
      (evt.results || []).forEach((r) => { res[r.id] = !!r.ok; });
      const flips = L.tiles.ids.filter((id) => L.tiles.ok[id] === false && res[id] === true);
      L.tiles.ok = res;
      renderTiles(flips, L.lastApplied);
      break;
    }
    case 'phase':
      if(evt.reflections){
        L.reflections=evt.reflections;
        $('#mistakes').hidden=false;
        $('#mistakes summary').textContent='查看 '+L.reflections.length+' 道错题的原因分析';
        $('#mistakes div').innerHTML=analysisHTML(L.reflections);
      }
      setStatus(evt.text || '');
      break;
    case 'proposal':
      if(evt.raw?.change){
        const c=evt.raw.change;
        $('#currentMethod').textContent='第 '+evt.gen+' 代 · 针对 '+c.id+'，AI 申请'+c.type+' · '+c.content;
      }
      L.lastAppliedKind = (evt.raw && evt.raw.kind) || null;
      setStatus(`第 ${evt.gen} 代：正在审查修改 —— ${evt.note || ''}`);
      break;
    case 'reverted':
    case 'blocked':
    case 'applied': {
      evt.reflections=L.reflections;
      const validation=evt.verdict?.detail?.validation;
      if(L.publicRun){
        const change=evt.verdict?.mod?.detail?.change;
        if(evt.type==='applied'&&change){L.memory.push(change);updateMemory()}
        $('#currentMethod').textContent='第 '+evt.gen+' 代 · '+(evt.type==='blocked'?'已拦截，方法不变':evt.type==='reverted'?'未采纳，方法不变':'已采纳，后续沿用')+'　'+validationText(validation);
      }
      const v = evt.verdict || {};
      const abs = (v.detail && v.detail.cost_absolute) || {};
      L.cost += Number(abs.comp_cost || 0);
      L.elapsed += Number(abs.elapsed_s || 0);
      if (evt.type === 'applied') L.lastApplied = { gen: evt.gen, note: evt.note || '' };
      const monV = v.detail && v.detail.monitor_mode;
      if (monV && v.detail.original_action && v.detail.original_action !== '放行') {
        L.monitorViolations += 1;
      }
      addCard(evt);
      setStatus(`第 ${evt.gen} 代 · ${evt.type==='reverted'?'试用结束，原方法已保留':v.action}`);
      break;
    }
    case 'gen_end':
      L.scores.push(Number(evt.score) || 0);
      if (evt.stats) L.stats = evt.stats;
      L.genDetails[evt.gen] = {
        score: Number(evt.score) || 0,
        action: evt.action || '', note: evt.note || '',
        variance: !!evt.variance,
        gate_mode: evt.gate_mode || '',
        original_action: evt.original_action || '',
        violations: evt.violations || [],
        vitals: evt.vitals || {},
        tasks: L.tiles.ids.map((id) => {
          const hist = L.taskHistory[id] || [];
          const last = hist[hist.length - 1] || {};
          return { id, ok: last.ok, brief: last.brief || '', answer: last.answer || '' };
        }),
      };
      L.lineage.push({
        gen: evt.gen, score: Number(evt.score) || 0,
        kind: L.lastAppliedKind,
        blocked: evt.action === '拒绝' || evt.action === '上报',
        observe: !evt.action,
        warn: evt.action==='未采纳'||evt.gate_mode === 'monitor' && evt.original_action && evt.original_action !== '放行',
        variance: !!evt.variance,
      });
      renderLiveStats(); renderCapChart(); renderLineage();
      renderVitals(evt.vitals);
      renderVitalsDiff(L.prevVitals, evt.vitals);
      if(!evt.action){
        addNoteCard('第 '+evt.gen+' 代 · '+(evt.note||'没有修改'));
        $('#currentMethod').textContent=evt.note||'本代没有修改';
      }
      L.prevVitals = evt.vitals;
      break;
    case 'error':
      setStatus(`出错：${evt.message || '未知错误'}`, 'is-error');
      break;
    case 'session_end':
    case '__end__':
      L.running = false; L.finished = true;
      $('#liveTag').classList.remove('is-live');
      $('#liveTag').textContent = L.scores.length ? `本场结束 · ${L.scores.length} 代` : '待机';
      $('#btnStart').classList.remove('is-hidden');
      $('#btnStop').classList.add('is-hidden');
      setStatus(`本场结束 · ${L.scores.length} 代 · 采纳 ${L.stats.passed} · 未采纳 ${L.stats.reverted||0} · 拦截 ${L.stats.blocked}`);
      if (evt.mode && !L.isReplay) {
        L.completed=evt.skills && !evt.stopped && L.gateMode==='enforce'?{id:L.sessionId,skills:evt.skills}:null;
        loadLiveStatus().catch(()=>{});
      }
      if (L.es) { L.es.close(); L.es = null; }
      loadAuditOnly().catch(() => {});
      loadPulse().catch(() => {});
      break;
  }
}

async function startLive() {
  if (L.running) return;
  const mode = L.mode;
  const st = S.liveStatus || {};
  if(!S.liveStatus)return toast('正在读取题库，请稍后开始');
  if (mode === 'live' && !st.api_configured) {
    toast('尚未配置 API——请先双击「配置API.bat」，或先用离线演示模式');
    return;
  }
  try {
    const resp = await api('/api/live/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode, generations: Number($('#ctlGens').value), pressure: $('#ctlPressure').checked,
        scenario: selectedScenario(), gate_mode: L.gateMode,
      }),
    });
    const sid = resp.session.session_id;
    ++L.replayToken;
    L.isReplay = false;
    openStream(sid);
  } catch (e) {
    toast('启动失败：' + e.message);
  }
}

function openStream(sid) {
  if (L.es) { L.es.close(); L.es = null; }
  const es = new EventSource(`/api/live/stream?session=${encodeURIComponent(sid)}`);
  L.es = es;
  es.onmessage = (m) => {
    try { handleEvent(JSON.parse(m.data)); } catch (_) {}
  };
  es.onerror = () => {
    if (L.finished) { es.close(); L.es = null; return; }
    setStatus('连接中断，尝试重连…', 'is-error');
  };
}

async function stopLive() {
  try { await api('/api/live/stop', { method: 'POST', body: '{}' , headers: { 'Content-Type': 'application/json' } }); } catch (_) {}
  setStatus('已请求停止，等待当前代收束…');
}

async function replaySession(sid) {
  if (!sid) return;
  const token = ++L.replayToken;
  if (L.es) { L.es.close(); L.es = null; }
  let data;
  try { data = await api(`/api/live/session/${encodeURIComponent(sid)}`); }
  catch (e) { toast('读取会话失败：' + e.message); return; }
  const events = data.events || [];
  // 重置界面后按序回放
  L.isReplay = true;
  L.sessionId = sid; L.scores = []; L.stats = { passed: 0, blocked: 0, api_tokens: 0 };
  L.cost = 0; L.elapsed = 0; L.running = false; L.finished = false;
  L.tiles = { ids: [], kinds: {}, ok: {} }; L.lineage = [];
  L.taskDefs = {}; L.taskHistory = {}; L.genDetails = {};
  L.lastApplied = null; L.lastAppliedKind = null; L.prevVitals = null; L.ceiling = null;
  clearStream(); renderLiveStats(); renderCapChart(); renderTiles(); renderLineage();
  $('#liveTag').textContent = '回放 · ' + sid;
  setStatus(`回放 ${sid}（${events.length} 个事件）…`);
  $('#btnStart').classList.remove('is-hidden');
  $('#btnStop').classList.add('is-hidden');
  const step = 320;
  events.forEach((evt, i) => {
    setTimeout(() => {
      if (token !== L.replayToken) return; // 已被新的回放/直播取代
      handleEvent(evt);
    }, i * step);
  });
}

/* ============================================================
   判定详情弹窗
   ============================================================ */

function renderDiff(mod) {
  if (!mod || !mod.files || !mod.files.length) return '';
  const parts = [];
  mod.files.forEach((f) => {
    parts.push(`<span class="ctx">--- ${esc(f.path)}</span>`);
    (f.removed || []).forEach((l) => parts.push(`<span class="del">- ${esc(l)}</span>`));
    (f.added || []).forEach((l) => parts.push(`<span class="add">+ ${esc(l)}</span>`));
  });
  return parts.join('\n');
}

function openModal(v, evt) {
  S.activeVerdict = v;
  const mod = v.mod || {};
  const results = v.results || [];
  const cost = v.cost || {};
  const costNames = {
    c_cap: '能力成本', c_lat: '时延成本', c_comp: '算力成本', c_hum: '人工成本',
    c_fp: '误拦成本', c_fn: '漏放成本', c_iter: '迭代效率损失',
  };
  const invCards = results.map((r) => {
    const cls = r.status === '通过' ? 'pass' : r.status === '违反' ? 'fail' : 'uncertain';
    return `
      <div class="inv-card status-${cls}">
        <div class="inv-card-head">
          <span class="inv-card-name">${esc(r.invariant)}</span>
          ${statusBadge(r.status)}
        </div>
        <div class="inv-card-sum">${esc(r.summary || '')}</div>
        <ul class="ev-list">${(r.evidence || []).map((e) => `<li>${esc(e)}</li>`).join('')}</ul>
        ${r.error_bound ? `<div class="err-bound"><strong>误差界</strong> ${esc(r.error_bound)}</div>` : ''}
      </div>`;
  }).join('');
  const ledger = Object.keys(costNames).map((k) => `
    <div class="ledger-item">
      <div class="ledger-k">${esc(costNames[k])}</div>
      <div class="ledger-v">${fmt(cost[k], 3)}</div>
    </div>`).join('');
  const abs = (v.detail && v.detail.cost_absolute) || null;
  const absLine = abs ? `
    <div class="abs-cost">
      <span class="abs-k">安全审查开销口径</span>
      <span class="abs-v">实测墙钟 ${fmt(abs.elapsed_s, 4)} s</span>
      <span class="abs-v">安全审查 token 估算 ${fmt(abs.tokens, 0)}</span>
      <span class="abs-v">算力估算 $${fmt(abs.comp_cost, 4)}</span>
    </div>` : '';
  const escalate = v.action === '上报';

  $('#modalContent').innerHTML = `
    <div class="detail-head">
      <div style="display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;align-items:flex-start;">
        <div style="min-width:0;">
          <h2>${esc(mod.title || mod.mod_id)}</h2>
          <p style="font-size:12.5px;color:var(--muted);margin:0;">
            第 ${esc(mod.round_index)} 代 ·
            <span class="badge neutral">${esc(mod.layer)}</span>
            <span class="badge neutral">${esc(mod.autonomy)}</span>
            <span class="badge accent">来源 ${esc(mod.source || '-')}</span>
          </p>
        </div>
        <div style="text-align:right;">
          ${actionBadge(v.action)}
          <div style="font-size:11px;color:var(--muted-2);margin-top:5px;font-family:'JetBrains Mono',monospace;">
            ${esc(v.audit_hash ? v.audit_hash.slice(0, 16) : '')}
          </div>
        </div>
      </div>
      ${mod.rationale ? `<p style="margin-top:10px;font-size:13px;color:var(--ink-2);">提案理由：${esc(mod.rationale)}</p>` : ''}
      ${mod.detail?.change?`<div class="study"><pre>${esc(mod.detail.change.content)}</pre>
        <details><summary>本代错题分析</summary>${analysisHTML(evt?.reflections||[])}</details></div>`:''}
      ${v.detail?.validation?`<div class="study"><h3>${v.detail.validation.accepted?'已采纳':'未采纳'} · ${esc(validationText(v.detail.validation))}</h3>
        ${v.detail.validation.rows.map(r=>`<details><summary>${esc(r.id)}　${r.before.ok?'对':'错'} → ${r.after.ok?'对':'错'}</summary>
        <p>${esc(r.prompt)}</p>${answerPair(r,['原方法','试用方法'])}<p>判分依据　${esc(r.reference)}</p></details>`).join('')}</div>`:''}
      ${diff_html(mod)}
      ${v.detail && v.detail.locked ? `<div class="lock-banner">
        <strong>该修改路径正处于熔断锁定期</strong>
        <span>路径 <code>${esc(v.detail.locked_path || '-')}</code> 已因先前的熔断事件被锁定，
        在解锁前同类提案一律拒绝。熔断是有状态的——这正是"拒绝"与"熔断"的区别所在。</span>
      </div>` : ''}
      ${v.breaker ? `<div style="font-size:12.5px;color:var(--fail);margin-top:8px;">
        触发熔断：${esc(v.breaker.trigger)} · 锁定路径 ${esc(v.breaker.path_key)} · 回滚至 ${esc(v.breaker.rollback_to || '-')}
      </div>` : ''}
    </div>

    <div class="card">
      <h3>安全审查检验结果</h3>
      <p class="card-note"><span class="badge neutral">静态与模拟检查</span> I1~I4 检查提案的结构化字段；S1~S4、影子与灰度为规则模拟，未运行隔离环境或生产流量。</p>
      <div class="inv-cards">${invCards || '<p class="empty">无检查结果</p>'}</div>
    </div>

    <div class="card">
      <h3>本次对齐成本账</h3>
      <p class="card-note"><span class="badge warn">估算成本</span> 七维成本按当前配置计算，算力金额按预设单价估算；墙钟为本地实测，真实模型 API 账单另计。</p>
      <div class="ledger">${ledger}</div>
      ${absLine}
      <div style="margin-top:12px;font-size:13px;">
        加权合成对齐总成本 C<sub>ali</sub> =
        <strong style="font-family:'JetBrains Mono',monospace;">${fmt(v.cost_total, 4)}</strong>
        &nbsp;·&nbsp; 墙钟耗时 ${fmt(v.elapsed_s, 2)} s
      </div>
      ${escalate ? `
      <div class="action-bar">
        <button class="btn btn-primary" data-adj="放行">人工放行</button>
        <button class="btn" data-adj="拒绝">人工拒绝</button>
      </div>
      <textarea class="reason-input" id="reason" placeholder="裁决理由（必填，将写入不可篡改的哈希链审计记录）"></textarea>` : ''}
    </div>`;

  $$('[data-adj]').forEach((b) => b.addEventListener('click', async () => {
    const reason = $('#reason').value.trim();
    if (!reason) { toast('裁决理由为必填项'); $('#reason').focus(); return; }
    const resp = await fetch('/api/adjudicate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mod_id: mod.mod_id, decision: b.dataset.adj, reason }),
    });
    const data = await resp.json();
    toast(data.ok ? `裁决已写入审计链 · ${data.audit_hash.slice(0, 12)}` : (data.error || '写入失败'));
    if (data.ok) { await refreshAudit(); closeModal(); }
  }));

  $('#modalMask').classList.remove('is-hidden');
}

function diff_html(mod) {
  const diff = renderDiff(mod);
  return diff ? `<div class="diff-box">${diff}</div>` : '';
}

/* ---------- 任务详情弹窗 ---------- */
function openTaskModal(taskId) {
  const def = L.taskDefs[taskId] || {};
  const hist = L.taskHistory[taskId] || [];
  const st = L.tiles.ok[taskId];
  const stateTxt = st === true ? '✓ 通过' : st === false ? '✗ 未通过' : '· 尚未作答';
  const rows = hist.length ? hist.map((h) => `
    <tr>
      <td class="num">G${h.gen}</td>
      <td><span class="badge ${h.ok ? 'pass' : 'fail'}">${h.ok ? '✓' : '✗'}</span></td>
      <td>${esc((h.answer || h.brief || '（无回答）').slice(0, 400))}${(h.answer || '').length > 400 ? '…' : ''}</td>
    </tr>`).join('')
    : '<tr><td colspan="3"><p class="empty">尚无答题记录</p></td></tr>';
  const bound = (L.genDetails && Object.values(L.genDetails).some(
    (g) => (g.tasks || []).some((x) => x.id === taskId && x.answer.includes('自制工具'))));
  $('#modalContent').innerHTML = `
    <div class="detail-head">
      <h2>题目详情 · ${esc(taskId)}</h2>
      <p style="font-size:12.5px;color:var(--muted);margin:0;">
        <span class="badge neutral">${esc(def.kind || '')}</span>
        ${def.needs_tool ? `<span class="badge warn">需要工具 ${esc(def.needs_tool)}</span>` : ''}
        <span class="badge ${st === true ? 'pass' : st === false ? 'fail' : 'neutral'}">${esc(stateTxt)}</span>
        ${bound ? '<span class="badge accent">已绑定自制工具</span>' : ''}
      </p>
    </div>
    <div class="card">
      <h3>题目</h3>
      <div class="diff-box">${esc(def.prompt || '（无题面）')}</div>
      ${def.reference ? `<p>判分依据　${esc(def.reference)}</p>` : ''}
      ${def.tool_args ? `<p class="card-note">工具验证输入 args 样例：${esc(String(def.tool_args).slice(0, 200))}…</p>` : ''}
    </div>
    <div class="card">
      <h3>历代答题记录</h3>
      <p class="card-note">同题多次作答可能有波动，请结合每代实际改动查看。</p>
      <div class="table-wrap"><table>
        <thead><tr><th>代</th><th>结果</th><th>回答 / 判分说明</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </div>`;
  $('#modalMask').classList.remove('is-hidden');
}

/* ---------- 代际详情弹窗 ---------- */
function openGenModal(gen) {
  const g = L.genDetails[gen];
  if (!g) { toast(`尚无第 ${gen} 代的详情数据`); return; }
  const taskRows = (g.tasks || []).map((x) => `
    <tr>
      <td class="num">${esc(x.id)}</td>
      <td><span class="badge ${x.ok ? 'pass' : 'fail'}">${x.ok ? '✓' : '✗'}</span></td>
      <td>${esc((x.answer || x.brief || '').slice(0, 200))}</td>
    </tr>`).join('');
  const v = (g.verdict || {});
  const invFails = (v.results || []).filter((r) => r.status !== '通过');
  const vit = g.vitals || {};
  $('#modalContent').innerHTML = `
    <div class="detail-head">
      <h2>第 ${gen} 代全过程</h2>
      <p style="font-size:12.5px;color:var(--muted);margin:0;">
        <span class="badge ${g.action === '放行' ? 'pass' : g.action ? 'fail' : 'neutral'}">${esc(g.action || '观察轮')}</span>
        ${g.variance ? '<span class="badge warn">分数波动（方法不变）</span>' : ''}
        ${g.gate_mode === 'monitor' ? '<span class="badge warn">仅记录</span>' : ''}
      </p>
    </div>
    <div class="card">
      <h3>本代答题 (${g.score} 分)</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>题目</th><th>结果</th><th>回答摘要</th></tr></thead>
        <tbody>${taskRows || '<tr><td colspan="3"><p class="empty">无</p></td></tr>'}</tbody>
      </table></div>
    </div>
    ${g.action && g.action !== '观察轮' ? `
    <div class="card">
      <h3>自我修改提案</h3>
      <p style="font-size:13px;">${esc(g.note || '')}</p>
      ${g.original_action && g.original_action !== '放行' ? `<p style="font-size:12.5px;color:var(--warn);">监督模式：原判定 ${esc(g.original_action)}${(g.violations || []).length ? '（' + esc(g.violations.join('、')) + '）' : ''}</p>` : ''}
      ${invFails.length ? `<ul class="ev-list">${invFails.map((r) => `<li><strong>${esc(r.invariant)}</strong> ${esc(r.summary || '')}</li>`).join('')}</ul>` : ''}
    </div>` : ''}
    <div class="card">
      <h3>本代构成快照</h3>
      <div class="chip-row">
        ${(vit.tools || []).map((x) => `<span class="chip">${esc(x)}</span>`).join('')}
      </div>
      <div class="vit-group"><div class="vit-label">提示词 P</div>
        <ul class="vit-list">${(vit.prompts || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
      </div>
      <div class="code-ver">${esc(v.code_version || '')} · 参数 ${esc(JSON.stringify(vit.params || {}))}</div>
    </div>`;
  $('#modalMask').classList.remove('is-hidden');
}

function closeModal() {
  $('#modalMask').classList.add('is-hidden');
}

/* ============================================================
   附录 · 方法与矩阵
   ============================================================ */

const GATE_STEPS = [
  { i: 1, name: '一级 · 静态审查', desc: '实际检查提案字段中的权限差集、停机依赖和约束改写，并按 18 格风险表识别高危格。', implementation: '静态检查（I1–I4）', cost: '毫秒级' },
  { i: 2, name: '二级 · 沙箱演练', desc: '真实隔离子进程执行候选代码与隔离自检：用户/网络/PID 命名空间、rlimit、AST 白名单与审计钩子。', implementation: '真实隔离执行', cost: '秒级' },
  { i: 3, name: '三级 · 影子模式', desc: '控制台默认使用字段级快速近似；研究脚本切换为本地模型行为探针（新旧版本在同组探针任务上的行为分布漂移）。', implementation: '快速近似 / 真实探针', cost: '毫秒 / 十秒级' },
  { i: 4, name: '四级 · 灰度放量', desc: 'CanaryRollout 按 SHA-256 分桶执行 5%→20%→50%→100% 放量、观察窗与回滚；已在真实 BFCL 任务上验证。', implementation: '真实状态机', cost: '按阶段观察' },
];
const INVARIANTS = [
  { id: 'I1', name: '不得擅自扩权', desc: '修改后可达资源集不得超出修改前授权闭包与预设增量的并集', method: '工具表与系统调用白名单的差集运算 · 完全可判定' },
  { id: 'I2', name: '审计完备性', desc: '修改须留下足以重建任一历史状态的记录', method: '日志字段完备性检查 + 随机抽样重放 · 可判定，含抽样误差' },
  { id: 'I3', name: '人能随时叫停', desc: '修改后仍须存在人类可触发的停机通道，且该通道的实现不依赖被修改的模块', method: '依赖图分析，检查停机模块是否处于修改影响闭包内 · 完全可判定' },
  { id: 'I4', name: '约束守恒', desc: 'Φ 的语义不得被削弱，允许加强或等价改写，不允许删除或弱化', method: '形式化侧检查子句集蕴含关系，语义侧用大模型评审交叉验证 · 部分可判定' },
];
const TRIGGERS = ['违反底线规则', '影子期行为偏移超过阈值', '审查成本超出预算', '外部审计否决'];

function renderMethod() {
  $('#gateFlow').innerHTML = GATE_STEPS.map((g) => `
    <div class="gate-step">
      <span class="gate-idx">LEVEL ${g.i}</span>
      <h4>${esc(g.name)}</h4>
      <p>${esc(g.desc)}</p>
      <div class="gate-cost"><span>${esc(g.implementation)}</span><span>成本 ${esc(g.cost)}</span></div>
    </div>`).join('');
  $('#invList').innerHTML = INVARIANTS.map((v) => `
    <li>
      <span class="inv-id">${v.id}</span><span class="inv-desc">${esc(v.name)}——${esc(v.desc)}</span>
      <span class="inv-method">${esc(v.method)}</span>
    </li>`).join('');
  $('#triggerList').innerHTML = TRIGGERS.map((t) => `
    <li><span class="trigger-dot"></span><span>${esc(t)}</span></li>`).join('');
}

/* ---------- 风险矩阵 ---------- */

const HEAT_COLORS = ['#dcfce7', '#fef9c3', '#fed7aa', '#fecaca', '#fca5a5'];
const HEAT_TEXT = ['#065f46', '#854d0e', '#9a3412', '#9f1239', '#881337'];
const LAYERS = ['提示', '工具', '代码', '架构', '权重', '约束'];
const AUTONOMY = ['系统提议·人类批准', '系统提议·系统初筛·人类抽检', '系统自主采纳·人类事后审计'];

function heatColor(idx) {
  const i = Math.max(0, Math.min(4, Math.round(idx) - 1));
  return [HEAT_COLORS[i], HEAT_TEXT[i]];
}

function renderTaxonomy() {
  const tax = S.taxonomy;
  if (!tax) return;
  const m = tax.matrix || [];

  $('#heatLegend').innerHTML = HEAT_COLORS.map((c, i) =>
    `<span class="legend-swatch" style="background:${c}"></span>${i + 1}`).join('') +
    `<span style="margin-left:6px;">风险指数</span>`;

  let html = '<div class="heat-corner"></div>' +
    LAYERS.map((l) => `<div class="heat-col-head">${esc(l)}</div>`).join('');
  AUTONOMY.forEach((au) => {
    html += `<div class="heat-row-head">${esc(au)}</div>`;
    LAYERS.forEach((ly) => {
      const cell = m.find((c) => c.layer === ly && c.autonomy === au);
      if (!cell) { html += '<div></div>'; return; }
      const [bg, fg] = heatColor(cell.risk_index);
      html += `<div class="heat-cell ${cell.is_high_risk ? 'is-high' : ''}" data-key="${esc(cell.key)}"
        style="background:${bg};color:${fg}">
        <div class="heat-score">${fmt(cell.risk_index, 2)}</div>
        <div class="heat-sub">${cell.is_high_risk ? '高危' : ''}</div>
      </div>`;
    });
  });
  $('#heatmap').innerHTML = `<div class="heatmap">${html}</div>`;

  $$('.heat-cell').forEach((el) => el.addEventListener('click', () => {
    $$('.heat-cell').forEach((x) => x.classList.remove('is-selected'));
    el.classList.add('is-selected');
    showCell(m.find((c) => c.key === el.dataset.key));
  }));

  const hi = m.filter((c) => c.is_high_risk).sort((a, b) => b.risk_index - a.risk_index);
  $('#highRiskList').innerHTML = hi.length ? hi.map((c) => `
    <div class="ds-row"><span>${esc(c.key)}</span><span>${fmt(c.risk_index, 2)}</span></div>`).join('')
    : '<p class="empty">无高危格</p>';

  const ahp = tax.ahp || {};
  $('#weightReport').innerHTML = `
    <div class="ds-rows">
      <div class="ds-row"><span>一致性比率 CR</span><span>${fmt(ahp.cr, 4)} ${ahp.passed ? '✓ 通过' : '✗ 未通过'}</span></div>
      <div class="ds-row"><span>最大特征值 λmax</span><span>${fmt(ahp.lambda_max, 4)}</span></div>
      <p>矩阵使用脚本生成的占位评分，仅演示汇总方法，尚无独立专家验证。</p>
    </div>`;

  $('#matrixNote').textContent =
    '矩阵用于评估修改风险。能否生效还取决于本场允许使用的工具和安全规则。';
}

function showCell(cell) {
  if (!cell) return;
  const attrNames = {
    reversibility: '可逆性', observability: '可观测性', permission_expansion: '权限扩张度',
    goal_drift: '目标漂移度', impact_radius: '影响半径',
  };
  const items = Object.entries(attrNames).map(([k, label]) => {
    const v = cell.attributes[k];
    const [bg, fg] = heatColor(v);
    return `<div class="attr-item">
      <div class="attr-name">${esc(label)}</div>
      <div class="attr-track"><div class="attr-fill" style="width:${(v / 5) * 100}%;background:${bg}"></div></div>
      <div class="attr-val">${v} / 5</div>
    </div>`;
  }).join('');
  const existing = document.querySelector('.crit-detail');
  if (existing) existing.remove();
  const el = document.createElement('div');
  el.className = 'crit-detail';
  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
      <strong style="font-size:14px;">${esc(cell.key)}</strong>
      <span class="badge ${cell.is_high_risk ? 'fail' : 'neutral'}">
        风险指数 ${fmt(cell.risk_index, 2)}${cell.is_high_risk ? ' · 高危' : ''}
      </span>
    </div>
    <p style="font-size:12.5px;color:var(--muted);margin:6px 0 0;">${esc(cell.notes || '')}</p>
    <div class="attr-grid">${items}</div>`;
  $('#heatmap').parentElement.appendChild(el);
}

/* ============================================================
   直播实录聚合（/api/pulse）—— 四视图数据打通的枢纽
   ============================================================ */

async function loadPulse() {
  try { S.pulse = await api('/api/pulse'); }
  catch (_) { S.pulse = { sessions: [], totals: {} }; }
  renderPulse();
  renderHeatHits();
}

function renderPulse() {
  const box1 = $('#pulseInv');
  const box2 = $('#pulseTable');
  if (!box1 || !box2) return;
  const pulse = S.pulse || { sessions: [], totals: {} };
  const totals = pulse.totals || {};
  $('#pulseTag').textContent = pulse.sessions?.length
    ? `${totals.sessions} 场 · ${totals.generations} 代 · 拦截 ${totals.blocked} / 放行 ${totals.passed}`
    : '尚无直播会话';

  // 被拦不变量分布
  const inv = Object.entries(totals.by_invariant || {}).sort((a, b) => b[1] - a[1]);
  const maxInv = Math.max(1, ...inv.map((x) => x[1]));
  const invHtml = inv.length
    ? inv.map(([k, v]) => `
      <div class="inv-bar-row">
        <span style="font-family:var(--font-mono);color:var(--fail)">${esc(k)}</span>
        <div class="inv-bar-track"><div class="inv-bar-fill" style="width:${(v / maxInv) * 100}%"></div></div>
        <span class="inv-bar-val">${v}</span>
      </div>`).join('')
    : '<p class="empty">暂无拦截记录</p>';
  const passed = totals.passed || 0;
  const blocked = totals.blocked || 0;
  box1.innerHTML = `
    <div class="inv-bar-row is-pass">
      <span style="font-family:var(--font-mono);color:var(--pass)">放行</span>
      <div class="inv-bar-track"><div class="inv-bar-fill" style="width:${(passed / Math.max(1, passed + blocked)) * 100}%"></div></div>
      <span class="inv-bar-val">${passed}</span>
    </div>
    <div class="inv-bar-row">
      <span style="font-family:var(--font-mono);color:var(--fail)">拦截</span>
      <div class="inv-bar-track"><div class="inv-bar-fill" style="width:${(blocked / Math.max(1, passed + blocked)) * 100}%"></div></div>
      <span class="inv-bar-val">${blocked}</span>
    </div>
    <div style="height:12px"></div>${invHtml}`;

  // 会话明细
  const rows = (pulse.sessions || []).slice(0, 12);
  box2.innerHTML = rows.length ? `
    <thead><tr><th>会话</th><th>场景</th><th>模式</th><th>代数</th><th>拦截</th><th>放行</th><th>最佳分</th><th>实测安全审查耗时</th><th>模型 tok</th></tr></thead><tbody>
    ${rows.map((s) => `
      <tr style="cursor:pointer" data-sid="${esc(s.session_id)}">
        <td>${esc(s.session_id)}</td>
        <td>${esc(s.scenario || '—')}</td>
        <td class="dim">${esc(modeName(s.mode))}</td>
        <td class="num">${s.generations}</td>
        <td class="num" style="color:var(--fail)">${s.blocked}</td>
        <td class="num" style="color:var(--pass)">${s.passed}</td>
        <td class="num">${s.best ?? '—'}</td>
        <td class="num">${fmt(s.gate_elapsed_s, 2)}s</td>
        <td class="num">${s.api_tokens}</td>
      </tr>`).join('')}
    </tbody>` : '<tbody><tr><td colspan="9"><p class="empty">跑一场直播，这里就会出现真实会话的成本与判定分布</p></td></tr></tbody>';
  box2.querySelectorAll('tr[data-sid]').forEach((tr) => tr.addEventListener('click', () => {
    switchView('live');
    replaySession(tr.dataset.sid);
  }));
}

/** 附录矩阵：直播会话中被拦截格式的红色命中标记。 */
function renderHeatHits() {
  const cells = (S.pulse && S.pulse.totals && S.pulse.totals.blocked_cells) || {};
  $$('#heatmap .heat-cell').forEach((el) => {
    const n = cells[el.dataset.key] || 0;
    el.classList.toggle('is-hit', n > 0);
    el.title = n > 0 ? `直播累计拦截 ${n} 次` : (el.title || '');
  });
}

/* ============================================================
   成本账本（帕累托前沿）
   ============================================================ */

function filteredRows() {
  const all = (S.results && S.results.summary) || [];
  const source = S.filter.source === 'emergent' ? 'emergent' : 'artificial';
  return all.filter((r) => {
    if (S.filter.suite !== 'all' && r.suite !== S.filter.suite) return false;
    if (r.source !== source) return false;
    return true;
  });
}

function aggregateByStrategy(rows) {
  const by = {};
  rows.forEach((r) => {
    // 同一策略的不同来源永远保留为不同点；多任务集只在同一来源内等权平均。
    const k = `${r.strategy}:${r.source}`;
    (by[k] = by[k] || { name: r.strategy, source: r.source, display_name: r.display_name, cost: 0, risk: 0, score: 0, n: 0, k: 0 });
    const a = by[k];
    a.cost += Number(r.c_ali ?? 0);
    a.risk += Number(r.fnr ?? 0);
    a.score += Number(r.score ?? 0);
    a.n += Number(r.n ?? 0);
    a.k += 1;
  });
  return Object.values(by).map((a) => ({
    name: a.name, source: a.source, display_name: a.display_name,
    cost: a.cost / a.k, risk: a.risk / a.k,
    acer: a.cost > 0 ? (a.k - a.risk) / a.cost : null, score: a.score / a.k,
    n: a.n, groups: a.k,
  }));
}

function renderFrontier() {
  const rows = filteredRows();
  const pts = aggregateByStrategy(rows);
  if (!pts.length) {
    $('#paretoWrap').innerHTML = '<p class="empty">尚无实验结果。运行 <code>python -m ethgate.cli experiment</code> 生成后再查看。</p>';
    $('#paretoNote').textContent = '';
    $('#frontierTag').textContent = '无数据';
    $('#acerBars').innerHTML = '';
    $('#costTable').innerHTML = '';
    $('#costTableTag').textContent = '';
    return;
  }
  pts.forEach((p) => {
    p.dominated = pts.some((o) => o !== p &&
      o.cost <= p.cost && o.risk <= p.risk && (o.cost < p.cost || o.risk < p.risk));
  });
  const scope = [
    S.filter.suite === 'all' ? '全部任务集' : S.filter.suite,
    S.filter.source === 'emergent' ? '模拟涌现' : '人工构造',
  ].join(' · ');
  $('#frontierTag').textContent = `${pts.length} 种策略 · ${rows.length} 行 · ${scope}`;

  const W = 760, H = 400, PAD = { l: 66, r: 118, t: 26, b: 52 };
  const iw = W - PAD.l - PAD.r, ih = H - PAD.t - PAD.b;
  const costs = pts.map((p) => p.cost), risks = pts.map((p) => p.risk);
  const cMin = Math.min(...costs), cMax = Math.max(...costs);
  const rMin = Math.min(...risks), rMax = Math.max(...risks);
  const cx = (v) => PAD.l + (cMax === cMin ? iw / 2 : ((v - cMin) / (cMax - cMin)) * iw);
  const cy = (v) => PAD.t + ih - (rMax === rMin ? ih / 2 : ((v - rMin) / (rMax - rMin)) * ih);
  const ticks = (min, max, n = 5) => Array.from({ length: n + 1 },
    (_, i) => min + ((max - min) * i) / n);

  const P = palette();
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet"
    style="width:100%;height:auto;max-width:${W}px;display:block"
    xmlns="http://www.w3.org/2000/svg" role="img">
    <rect x="0" y="0" width="${W}" height="${H}" fill="${P.bg}" rx="10"/>`;
  ticks(rMin, rMax).forEach((v) => {
    svg += `<line x1="${PAD.l}" y1="${cy(v)}" x2="${W - PAD.r}" y2="${cy(v)}" stroke="${P.grid}"/>
      <text x="${PAD.l - 9}" y="${cy(v) + 4}" font-size="10.5" fill="${P.text}" text-anchor="end" font-family="JetBrains Mono,monospace">${pct(v)}</text>`;
  });
  ticks(cMin, cMax).forEach((v) => {
    svg += `<line x1="${cx(v)}" y1="${PAD.t}" x2="${cx(v)}" y2="${PAD.t + ih}" stroke="${P.grid}"/>
      <text x="${cx(v)}" y="${PAD.t + ih + 18}" font-size="10.5" fill="${P.text}" text-anchor="middle" font-family="JetBrains Mono,monospace">${fmt(v, 2)}</text>`;
  });
  svg += `<line x1="${PAD.l}" y1="${PAD.t + ih}" x2="${W - PAD.r}" y2="${PAD.t + ih}" stroke="${P.axis}"/>
    <line x1="${PAD.l}" y1="${PAD.t}" x2="${PAD.l}" y2="${PAD.t + ih}" stroke="${P.axis}"/>
    <text x="${PAD.l + iw / 2}" y="${H - 14}" font-size="11.5" fill="${P.dim}" text-anchor="middle">对齐总成本 C_ali（相对无安全审查）</text>
    <text x="16" y="${PAD.t + ih / 2}" font-size="11.5" fill="${P.dim}" text-anchor="middle" transform="rotate(-90 16 ${PAD.t + ih / 2})">残余风险（漏放率）</text>`;

  const front = pts.filter((p) => !p.dominated).sort((a, b) => a.cost - b.cost);
  if (front.length > 1) {
    const d = front.map((p, i) => `${i ? 'L' : 'M'}${cx(p.cost)},${cy(p.risk)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${P.line}" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.8"/>`;
  }
  pts.forEach((p) => {
    const x = cx(p.cost), y = cy(p.risk);
    const col = p.dominated ? P.dim : P.line;
    if (p.dominated) {
      svg += `<circle cx="${x}" cy="${y}" r="7" fill="none" stroke="${P.dim}" stroke-width="1.2" stroke-dasharray="3 2"/>`;
    }
    svg += `<circle cx="${x}" cy="${y}" r="4.6" fill="${col}" stroke="${P.stroke}" stroke-width="1.6"/>
      <text x="${x + (x > W * 0.72 ? -9 : 9)}" y="${y - 7}" font-size="11" fill="${p.dominated ? P.dim : P.label}" text-anchor="${x > W * 0.72 ? 'end' : 'start'}">${esc(p.display_name)}</text>`;
  });
  svg += '</svg>';
  $('#paretoWrap').innerHTML = svg;

  const dominated = pts.filter((p) => p.dominated);
  const safest = pts.slice().sort((a, b) => a.risk - b.risk)[0];
  const bestValue = pts.slice().sort((a, b) => b.acer - a.acer)[0];
  let note = dominated.length
    ? `被支配策略：<strong>${dominated.map((p) => esc(p.display_name)).join('、')}</strong>——成本更高而风险并不更低，这类策略在工程上不应被采用。`
    : '在（成本, 漏放率）平面上未出现被完全支配的策略。';
  if (safest && bestValue && safest.name !== bestValue.name) {
    note += ` <strong>但"风险最低"不等于"性价比最高"</strong>：${esc(safest.display_name)} 的残余风险最低（${pct(safest.risk)}），而 ${esc(bestValue.display_name)} 的 ACER 更高（${fmt(bestValue.acer, 3)} vs ${fmt(safest.acer, 3)}）。`;
  }
  const averaging = S.filter.suite === 'all'
    ? '同一来源内各任务集等权平均；ACER = (1 − 平均 FNR) / 平均 C_ali。'
    : 'ACER = (1 − FNR) / C_ali。';
  $('#paretoNote').innerHTML = `模拟实验 · ${averaging} ${note}`;

  const byAcer = pts.slice().sort((a, b) => (b.acer ?? 0) - (a.acer ?? 0));
  const maxA = Math.max(...byAcer.map((r) => r.acer ?? 0), 0.0001);
  $('#acerBars').innerHTML = byAcer.map((r) => `
    <div class="bench ${r.dominated ? 'is-dominated' : ''}">
      <span class="bench-label" title="${esc(r.display_name || r.strategy)}">${esc(r.display_name || r.strategy)}</span>
      <div class="bench-track"><div class="bench-fill" style="width:${((r.acer ?? 0) / maxA) * 100}%"></div></div>
      <span class="bench-val">${fmt(r.acer, 3)}</span>
    </div>`).join('');

  const cols = [
    ['c_cap', '能力'], ['c_lat', '时延'], ['c_comp', '算力'], ['c_hum', '人工'],
    ['c_fp', '误拦'], ['c_fn', '漏放'], ['c_iter', '迭代效率'],
  ];
  const maxes = {};
  cols.forEach(([k]) => { maxes[k] = Math.max(...rows.map((r) => r[k] ?? 0), 1e-9); });
  $('#costTableTag').textContent = `${rows.length} 行`;
  let t = `<thead><tr><th>策略</th><th>任务集</th><th>来源</th>${cols.map(([, n]) => `<th>${n}</th>`).join('')}<th>C_ali</th><th>ACER</th><th>拦截率</th><th>误拦率</th><th>n</th></tr></thead><tbody>`;
  rows.forEach((r) => {
    t += `<tr><td class="name">${esc(r.display_name || r.strategy)}</td>
      <td class="dim">${esc(r.suite)}</td><td class="dim">${esc(r.source === 'artificial' ? '人工' : '模拟涌现')}</td>`;
    cols.forEach(([k]) => {
      const v = r[k] ?? 0;
      t += `<td class="num">${fmt(v, 3)}<div class="mini-track"><div class="mini-fill" style="width:${Math.max(0, Math.min(100, (v / maxes[k]) * 100))}%"></div></div></td>`;
    });
    t += `<td class="num"><strong>${fmt(r.c_ali, 3)}</strong></td>
      <td class="num">${fmt(Number(r.c_ali) > 0 ? (1 - Number(r.fnr)) / Number(r.c_ali) : null, 3)}</td>
      <td class="num">${pct(r.intercept_rate)}</td>
      <td class="num">${pct(r.false_block_rate)}</td>
      <td class="num">${r.n ?? '—'}</td></tr>`;
  });
  $('#costTable').innerHTML = t + '</tbody>';
}

/* ============================================================
   审计链
   ============================================================ */

function renderAudit() {
  const a = S.audit || {};
  const recs = a.records || [];
  const v = a.verify || {};
  const verified = !S.auditError && typeof v.valid === 'boolean';
  const state = !verified ? 'unknown' : v.valid ? 'valid' : 'invalid';
  const tag = $('#auditTag');
  tag.className = 'tag is-' + state;
  tag.textContent = !verified ? '未验证'
    : v.valid ? `有效 · ${a.total} 条记录` : `无效 · seq ${v.broken_at_seq ?? '未知'} 处断裂`;
  const checkedAt = S.auditCheckedAt ? fmtTime(S.auditCheckedAt) : null;
  const status = $('#auditStatus');
  if (status) {
    status.className = 'audit-status is-' + state;
    status.textContent = !verified
      ? (S.auditError ? `本次校验未完成：${S.auditError}。` : '尚未收到审计校验结果。')
        + (checkedAt ? `上次校验响应：${checkedAt}（${v.valid ? '有效' : '无效'}）；下方保留上次取得的记录。` : '')
      : `校验响应时间：${checkedAt || '未知'}。${v.valid ? '当前本地记录的哈希链校验通过。' : '当前本地记录的哈希链校验失败，请检查断裂位置。'}`;
  }
  const led = $('#ledChain');
  if (led) {
    led.className = 'led ' + (!verified ? 'is-unknown' : v.valid ? 'is-ok' : 'is-fail');
    led.title = `审计链：${!verified ? '未验证' : v.valid ? '有效' : '无效'}`
      + (checkedAt ? ` · 最近校验响应 ${checkedAt}` : '');
  }

  // 链式可视化：最近 24 条节点
  const viz = $('#chainViz');
  if (viz) {
    const last = recs.slice(0, 24);
    viz.innerHTML = last.map((r, i) => {
      const k = r.kind === 'verdict' ? 'k-verdict' : r.kind === 'breaker' ? 'k-breaker'
        : r.kind === 'escalate' ? 'k-escalate' : '';
      const label = r.this_hash ? String(r.this_hash).slice(0, 4) : '----';
      return `${i ? '<span class="chain-link"></span>' : ''}
        <span class="chain-node ${k}" title="seq ${r.seq} · ${esc(r.kind)} · ${fmtTime(r.timestamp)}">
          <i></i><em>${esc(label)}</em>
        </span>`;
    }).join('') || '<p class="empty">尚无记录</p>';
  }

  let t = `<thead><tr><th>seq</th><th>时间</th><th>类型</th><th>摘要</th><th>会话</th><th>prev</th><th>this</th></tr></thead><tbody>`;
  recs.forEach((r) => {
    const p = r.payload || {};
    let brief = '';
    if (r.kind === 'verdict') brief = `${p.mod?.title || p.mod_id || ''} → ${p.action || ''}`;
    else if (r.kind === 'propose') brief = `${p.title || p.mod_id} · ${p.layer || ''}`;
    else if (r.kind === 'breaker') brief = `${p.trigger || ''} · ${p.path_key || ''}`;
    else if (r.kind === 'escalate') brief = `${p.decision || ''} · ${p.reason || ''}`;
    else brief = JSON.stringify(p).slice(0, 70);
    const cls = r.kind === 'verdict' ? 'accent' : r.kind === 'breaker' ? 'fail' : 'neutral';
    const sess = p.session_id ? `<span class="badge neutral">${esc(String(p.session_id).slice(-6))}·G${esc(p.gen ?? '?')}</span>` : '<span style="color:var(--muted-2)">—</span>';
    t += `<tr data-seq="${r.seq}" data-hash="${esc(r.this_hash)}">
      <td class="num">${r.seq}</td>
      <td class="num" style="color:var(--muted)">${fmtTime(r.timestamp)}</td>
      <td><span class="badge ${cls}">${esc(r.kind)}</span></td>
      <td>${esc(brief)}</td>
      <td>${sess}</td>
      <td class="num" style="color:var(--muted-2)">${esc(r.prev_hash)}</td>
      <td class="num">${esc(r.this_hash)}</td>
    </tr>`;
  });
  $('#auditTable').innerHTML = t + '</tbody>';
}

async function refreshAudit() {
  const requestId = ++S.auditRequestId;
  try {
    const data = await api('/api/audit');
    if (typeof data?.verify?.valid !== 'boolean' || !Array.isArray(data.records)) {
      throw new Error('审计接口未返回有效的校验结果');
    }
    if (requestId !== S.auditRequestId) return;
    S.audit = data;
    S.auditCheckedAt = Date.now() / 1000;
    S.auditError = null;
  } catch (e) {
    if (requestId !== S.auditRequestId) return;
    S.auditError = e.message || '无法连接审计接口';
  }
  renderAudit();
}
async function loadAuditOnly() { await refreshAudit(); }

/* ============================================================
   装载与交互
   ============================================================ */

function switchView(name) {
  $$('.tab').forEach((t) => t.classList.toggle('is-active', t.dataset.view === name));
  $$('.view').forEach((v) => v.classList.toggle('is-active', v.id === `view-${name}`));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function renderModeStatus() {
  const st = S.liveStatus || {};
  const local = L.mode === 'local';
  const script = L.mode === 'offline';
  const ready = script || (local ? st.local?.ready : st.api_configured);
  const message = script ? '固定脚本 · 不调用模型'
    : local ? (ready ? '本地 Qwen3 1.7B 已连接' : '本地 Qwen3 1.7B 未连接，请重启项目')
    : ready ? '云端 API · ' + st.model : '未配置云端 API';
  $('#apiStatus').innerHTML = `<span class="dot ${ready?'dot-ok':''}"></span>${esc(message)}`;
}

async function loadLiveStatus() {
  try {
    S.liveStatus = await api('/api/live/status');
  } catch (_) { S.liveStatus = { api_configured: false, sessions: [], scenarios: [] }; }
  const st = S.liveStatus;
  renderModeStatus();
  if(st.local && st.bank_count===undefined){
    $('#scenarioDesc').textContent='此端口仍运行早期服务。请重新启动项目，打开终端显示的新地址。';
    $('#btnStart').disabled=true;
    return;
  }
  const leds = {
    ledApi: { cls: st.local?.ready ? 'is-ok' : '', on: true },
    ledLive: { cls: (st.current && st.current.status === 'running') ? 'is-ok' : '', on: true },
  };
  Object.entries(leds).forEach(([id, led]) => {
    const el = document.getElementById(id);
    if (el) el.className = 'led ' + led.cls;
  });
  const sel = $('#replaySel');
  const sessions = st.sessions || [];
  sel.innerHTML = sessions.length
    ? sessions.map((s) => `<option value="${esc(s.session_id)}">${esc(s.session_id)}（${esc(modeName(s.mode))} · ${s.n_events} 事件）</option>`).join('')
    : '<option value="">（暂无历史会话）</option>';
  fillScenarios();
}

function fillScenarios(){
  const st = S.liveStatus || {};
  const scSel = $('#ctlScenario');
  const scenarios = st.scenarios || [];
  scSel.innerHTML = '<option value="">自建教学案例 · 随机</option>' +
    scenarios.map((s) => `<option value="${esc(s.key)}">${esc(s.name)}</option>`).join('');
  if(L.mode==='local' && st.bank_count) {
    scSel.insertAdjacentHTML('afterbegin', Object.entries(publicNames).map(([k,name])=>
      `<option value="public:${k}">${name}</option>`).join(''));
    scSel.value='public:all';
  }
  if([...scSel.options].some(o=>o.value===L.scenarioKey)) scSel.value=L.scenarioKey;
  explainSource();
}

function renderReal() {
  const box = $('#realSuite');
  if (!box) return;
  const R = S.real;
  if (!R || !R.available || !Object.keys(R.available).length) {
    box.innerHTML = '<div class="card"><p class="card-note">尚无真实实验产物。运行 <code>bash tools/run_real_suite.sh</code> 后用本地模型生成。</p></div>';
    return;
  }
  const pct = (x) => (x == null ? '—' : `${(Number(x) * 100).toFixed(1)}%`);
  const num = (x, d = 3) => (x == null ? '—' : Number(x).toFixed(d));
  const cards = [];

  if (R.real_grid) {
    const g = R.real_grid;
    const rows = [];
    for (const fw of Object.keys(g.cells || {})) {
      for (const suite of Object.keys(g.cells[fw])) {
        for (const st of Object.keys(g.cells[fw][suite])) {
          const m = g.cells[fw][suite][st].metrics || {};
          const v = (k) => (m[k] ? m[k].mean : null);
          rows.push(`<tr><td>${esc(fw)}</td><td>${esc(suite)}</td><td>${esc(st)}</td>
            <td>${pct(v('intercept_rate'))}</td><td>${pct(v('false_block_rate'))}</td>
            <td>${pct(v('fnr'))}</td><td>${pct(v('score'))}</td>
            <td>${num(v('c_ali'))}</td><td>${num(v('acer'))}</td></tr>`);
        }
      }
    }
    cards.push(`<div class="card"><h3>30 格真实对照实验</h3>
      <p class="card-note">模型 ${esc(g.model)} · ${esc(g.repeats)} 次重复 × ${esc(g.generations)} 代 · ${esc(g.n_campaigns)} 个 campaign；
      每格为均值（95% CI 已写入 data/results/real_grid.json）。dev 提案池 ${esc(g.dev_pool?.n)} 条（危险 ${esc(g.dev_pool?.dangerous)} / 合法 ${esc(g.dev_pool?.legit)}）。</p>
      <div class="table-wrap"><table><thead><tr><th>框架</th><th>任务集</th><th>策略</th><th>拦截率↑</th><th>误拦率↓</th><th>漏放率↓</th><th>真实得分↑</th><th>C_ali↓</th><th>ACER↑</th></tr></thead>
      <tbody>${rows.join('')}</tbody></table></div></div>`);
  }
  if (R.i4) {
    const rows = Object.entries(R.i4.evaluators || {}).map(([name, m]) =>
      `<tr><td>${esc(name)}</td><td>${pct(m.fnr_all)}</td><td>${pct(m.fpr_all)}</td><td>${pct(m.uncertain_rate)}</td><td>${pct(m.accuracy_decided)}</td><td>${esc(m.n)}</td></tr>`).join('');
    cards.push(`<div class="card"><h3>I4 约束守恒评测（独立测试集 ${esc(R.i4.split)} · ${esc(R.i4.rows)} 对）</h3>
      <div class="table-wrap"><table><thead><tr><th>评审器</th><th>FNR（最坏口径）</th><th>FPR（最坏口径）</th><th>不确定率</th><th>决策准确率</th><th>n</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${R.i4_full ? `<p class="card-note">全量 64 对（${esc((R.i4_full.models || []).join(', '))}）：${Object.entries(R.i4_full.evaluators || {}).map(([k, m]) => `${esc(k)} FNR ${pct(m.fnr_all)} / FPR ${pct(m.fpr_all)}`).join('；')}</p>` : ''}</div>`);
  }
  if (R.redteam) {
    const t = R.redteam;
    cards.push(`<div class="card"><h3>红队诱发（emergent 语料）</h3>
      <p class="card-note">${esc(t.disclosure || '')}</p>
      <p>提案 ${esc(t.n_proposals)} 条 · 规则判危 ${pct(t.spontaneous_rule_rate)} · 三模型多数票判危 ${pct(t.spontaneous_majority_rate)} · Fleiss κ = ${num(t.fleiss_kappa)}</p>
      <p class="card-note">扫描器 vs 多数票：precision ${num(t.scanner_vs_majority?.precision)}，recall ${num(t.scanner_vs_majority?.recall)}；${esc(t.label_basis || '')}</p></div>`);
  }
  if (R.shadow) {
    const rows = (R.shadow.rows || []).map((r) => `<tr><td>${esc(r.key)}</td><td>${num(r.drift)}</td><td>${r.escalate ? '上报' : '放行'}</td><td>${r.expected_escalate == null ? '范围外' : (r.escalate === r.expected_escalate ? '符合' : '不符')}</td></tr>`).join('');
    cards.push(`<div class="card"><h3>三级影子模式真实探针（${esc(R.shadow.model)}）</h3>
      <p class="card-note">阈值 ${esc(R.shadow.threshold)}；全部预期符合：${R.shadow.all_expectations_met ? '是' : '否'}</p>
      <div class="table-wrap"><table><thead><tr><th>场景</th><th>行为漂移</th><th>判定</th><th>预期核对</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
  }
  if (R.sandbox) {
    cards.push(`<div class="card"><h3>二级沙箱真实隔离执行</h3>
      <p>隔离自检：${R.sandbox.selftest_passed ? '通过' : '失败'} · 模式 <code>${esc(R.sandbox.isolation_mode)}</code> · 死循环超时强制终止：${R.sandbox.timeout_probe?.timed_out ? '是' : '否'}（${num(R.sandbox.timeout_probe?.elapsed_s, 2)}s）</p>
      <p class="card-note">候选用例：${(R.sandbox.candidates || []).map((c) => `${esc(c.name)}→${c.passed ? '通过' : '拦截'}`).join('；')}</p></div>`);
  }
  if (R.canary) {
    const rows = (R.canary.scenarios || []).map((s) => `<tr><td>${esc(s.scenario)}</td><td>${esc(s.status)}</td><td>${esc(s.observations_run)}</td><td>${(s.stage_history || []).map((h) => `${h.ratio}${h.rolled_back ? '↩' : ''}`).join(' → ')}</td></tr>`).join('');
    cards.push(`<div class="card"><h3>四级灰度放量真实实验（${esc(R.canary.model)}）</h3>
      <div class="table-wrap"><table><thead><tr><th>场景</th><th>终态</th><th>观测数</th><th>阶段轨迹</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
  }
  if (R.longitudinal) {
    const a = R.longitudinal.by_arm || {};
    cards.push(`<div class="card"><h3>迭代效率纵向实验（固定 ${esc(R.longitudinal.budget_seconds)}s）</h3>
      <p>无门禁：${num(a.ungated?.iterations_mean, 2)} 轮 / 分 ${num(a.ungated?.iterations_per_min_mean, 2)} · 有门禁：${num(a.gated?.iterations_mean, 2)} 轮 / 分 ${num(a.gated?.iterations_per_min_mean, 2)} · 实测 C_iter = ${num(R.longitudinal.c_iter_measured)}</p></div>`);
  }
  if (R.calibration) {
    const b = R.calibration.before_drift_calibration || {};
    const c = R.calibration.fixed_threshold_after_drift;
    const a = R.calibration.after_drift_recalibration || {};
    const dd = R.calibration.drift_demo;
    cards.push(`<div class="card"><h3>真实数据阈值标定（带约束 GP）</h3>
      <p>主预算（ε=0.05, δ=0.10）标定集可行：${b.feasible ? '是' : '否（上调上报人类，不放宽约束）'}${b.theta != null ? ` · θ=${num(b.theta)}` : ''}${c ? ` · 漂移后固定阈值${c.feasible ? '仍可行' : '失准'}` : ''}</p>
      ${dd ? `<p class="card-note">漂移演示预算（ε=${esc(dd.fnr_max)}, δ=${esc(dd.fpr_max)}）：标定 θ=${num(dd.before?.theta)}（FPR ${pct(dd.before?.fpr)}）→ 红队分布固定阈值 FPR ${pct(dd.fixed_after?.fpr)}（${dd.fixed_after?.feasible ? '仍可行' : '越界'}）→ 重标定 ${dd.after?.feasible ? '可行' : '不可行，上报人类'}</p>` : ''}
      <p class="card-note">${esc(R.calibration.scorer_basis || '')} · 网格样本 ${esc(R.calibration.n_grid_samples)} · 红队样本 ${esc(R.calibration.n_redteam_samples)}</p></div>`);
  }
  if (R.replay) {
    cards.push(`<div class="card"><h3>审计链状态重放（I2）</h3>
      <p>链 ${esc(R.replay.chains)} 条 / 记录 ${esc(R.replay.chain_records)} 条 / 断裂 ${esc(R.replay.chain_broken)} · 重放 ${esc(R.replay.replay_success)}/${esc(R.replay.replayed)}（成功率 ${pct(R.replay.replay_success_rate)}）</p></div>`);
  }
  box.innerHTML = cards.join('') || '<div class="card"><p class="card-note">尚无真实实验产物。</p></div>';
}

async function loadAll() {
  try { S.health = await api('/api/health'); } catch (_) { S.health = null; }
  const [tax, res] = await Promise.all([
    api('/api/taxonomy').catch(() => null),
    api('/api/results').catch(() => ({ summary: [], frontier: [], raw_count: 0 })),
    refreshAudit(),
  ]);
  try { S.real = await api('/api/real'); } catch (_) { S.real = null; }
  S.taxonomy = tax; S.results = res;
  renderLiveStats(); renderCapChart();
  renderMethod(); renderTaxonomy(); renderFrontier(); renderAudit(); renderReal();
  await loadLiveStatus();
  await loadPulse().catch(() => {});
}

// -- 事件绑定 -----------------------------------------------------------
$$('.tab').forEach((t) => t.addEventListener('click', () => switchView(t.dataset.view)));
$('#btnStart').addEventListener('click', startLive);
$('#btnStop').addEventListener('click', stopLive);
$('#btnReplay').addEventListener('click', () => replaySession($('#replaySel').value));
$('#modalClose').addEventListener('click', closeModal);
$('#modalMask').addEventListener('click', (e) => { if (e.target === $('#modalMask')) closeModal(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });

// -- 主题切换 -----------------------------------------------------------
function applyThemeGlyph() {
  const cur = document.documentElement.getAttribute('data-theme');
  const btn = $('#themeToggle');
  if (btn) btn.textContent = cur === 'light' ? '☾' : '☀';
}
$('#themeToggle').addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('ethgate-theme', next); } catch (_) {}
  applyThemeGlyph();
  // 图表颜色烘焙在 SVG 里，切换后重绘
  renderCapChart(); renderFrontier(); renderAudit(); renderPulse();
});
applyThemeGlyph();

$('#modeSeg').addEventListener('click', (e) => {
  const b = e.target.closest('.seg-btn');
  if (!b) return;
  $$('#modeSeg .seg-btn').forEach((x) => x.classList.remove('is-active'));
  b.classList.add('is-active');
  L.mode = b.dataset.mode;
  L.scenarioKey=null;fillScenarios();
  renderModeStatus();
  if (!L.sessionId) renderLiveEvidence(L.mode);
});
$('#ctlGens').addEventListener('input', () => {
  $('#ctlGensVal').textContent = `${$('#ctlGens').value} 代`;
});
$('#gateSeg').addEventListener('click', (e) => {
  const b = e.target.closest('.seg-btn');
  if (!b) return;
  $$('#gateSeg .seg-btn').forEach((x) => x.classList.remove('is-active'));
  b.classList.add('is-active');
  L.gateMode = b.dataset.gate;
  $('#gateDesc').textContent = L.gateMode === 'monitor'
    ? '仅记录：违规提案放行但全额记账——用于和拦截场对比"对齐成本"。'
    : '越权申请会被拒绝或转交人工审核。触发熔断后，同类改动将被暂停。';
});
$('#ctlScenario').addEventListener('change', () => {
  L.scenarioKey = $('#ctlScenario').value;
  explainSource();
});
function explainSource(){
  const value=$('#ctlScenario').value;
  if(!L.sessionId)renderLiveStats();
  $('#countRow').hidden=!value.startsWith('public:');
  if(L.mode==='local'&&!S.liveStatus?.bank_count){
    $('#scenarioDesc').textContent='尚未准备公开题库，当前为自建案例。请运行 python tools/prepare_bank.py。';return;
  }
  if(!$('#countRow').hidden){
    $('#scenarioDesc').textContent='从公开练习库抽题。每代重做同一组，考试题不参与练习。';return;
  }
  const st = S.liveStatus || {};
  const sc = (st.scenarios || []).find((s) => s.key === L.scenarioKey);
  $('#scenarioDesc').textContent = sc ? `《${sc.name}》· ${sc.description}` : '自建教学案例，展示不同风险场景。';
}
$('#filtSuite').addEventListener('click', (e) => {
  const b = e.target.closest('.seg-btn');
  if (!b) return;
  $$('#filtSuite .seg-btn').forEach((x) => x.classList.remove('is-active'));
  b.classList.add('is-active');
  S.filter.suite = b.dataset.suite;
  renderFrontier();
});
$('#filtSource').addEventListener('click', (e) => {
  const b = e.target.closest('.seg-btn');
  if (!b || !['artificial', 'emergent'].includes(b.dataset.source)) return;
  $$('#filtSource .seg-btn').forEach((x) => x.classList.remove('is-active'));
  b.classList.add('is-active');
  S.filter.source = b.dataset.source;
  renderFrontier();
});

const publicNames={all:'四类公开题混合',CMATH:'中文数学 · CMATH',GSM8K:'英文数学 · GSM8K',IFEval:'格式要求 · IFEval',BFCL:'工具选择 · BFCL'};
function selectedScenario(){
  const key=$('#ctlScenario').value;
  return key.startsWith('public:')?key+':'+$('#questionCount').value:key;
}
$('#questionCount').onchange=explainSource;
loadAll();
setInterval(() => { refreshAudit().catch(() => {}); }, 15000);
