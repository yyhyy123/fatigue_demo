/* ============================================================
   Fatigue Demo 展示页脚本
   - 导航 / 滚动显现 / 数字动画
   - 仪表盘示意场景切换
   - 评分模拟器（与 main.py FatigueScorer.compute() 逻辑一致）
   ============================================================ */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- 评分核心逻辑（与 main.py 保持一致） ---------- */

  const WEIGHTS = { eye: 0.35, yawn: 0.25, blink: 0.15, gaze: 0.15, distraction: 0.10 };

  function computeScore({ closure, yawns, blinkRate, gazeOff, distraction }) {
    // 闭眼评分
    let eye;
    if (closure > 2.0) eye = 1.0;
    else if (closure > 1.0) eye = 0.7;
    else if (closure > 0.5) eye = 0.4;
    else eye = 0.0;

    // 哈欠评分
    const yawn = Math.min(yawns / 5.0, 1.0);

    // 眨眼频率评分
    let blink;
    if (blinkRate < 10 || blinkRate > 30) blink = 0.8;
    else if (blinkRate < 13 || blinkRate > 25) blink = 0.4;
    else blink = 0.0;

    // 视线评分
    const gaze = gazeOff ? 1.0 : 0.0;

    // 分心行为评分
    let dist = 0.0;
    if (distraction === 'phone') dist = 1.0;
    else if (distraction === 'drink') dist = 0.7;

    const parts = [
      { key: 'eye', weight: WEIGHTS.eye, component: eye },
      { key: 'yawn', weight: WEIGHTS.yawn, component: yawn },
      { key: 'blink', weight: WEIGHTS.blink, component: blink },
      { key: 'gaze', weight: WEIGHTS.gaze, component: gaze },
      { key: 'distraction', weight: WEIGHTS.distraction, component: dist },
    ].map((p) => ({ ...p, contribution: p.weight * p.component }));

    const raw = parts.reduce((sum, p) => sum + p.contribution, 0);
    return { parts, score: Math.min(raw, 1.0) };
  }

  function statusOf(score) {
    if (score > 0.65) return { key: 'severe', label: 'SEVERE FATIGUE', zh: '重度疲劳', icon: 'i-alert-octagon' };
    if (score > 0.35) return { key: 'mild', label: 'MILD FATIGUE', zh: '轻度疲劳', icon: 'i-alert-triangle' };
    return { key: 'normal', label: 'NORMAL', zh: '正常', icon: 'i-check-circle' };
  }

  // 展示用的四舍五入（消除二进制浮点在 0.405 这类边界上的向下舍入）
  const fmt2 = (v) => (Math.round((v + 1e-9) * 100) / 100).toFixed(2);
  const fmt3 = (v) => (Math.round((v + 1e-9) * 1000) / 1000).toFixed(3);

  /* ---------- 导航 ---------- */

  const nav = $('#siteNav');
  const navToggle = $('#navToggle');
  const navLinks = $('#navLinks');

  function onScrollNav() {
    nav.classList.toggle('scrolled', window.scrollY > 8);
  }
  onScrollNav();
  window.addEventListener('scroll', onScrollNav, { passive: true });

  function setMenu(open) {
    navToggle.setAttribute('aria-expanded', String(open));
    navToggle.setAttribute('aria-label', open ? '关闭导航菜单' : '打开导航菜单');
    navLinks.classList.toggle('open', open);
  }
  navToggle.addEventListener('click', () => {
    setMenu(navToggle.getAttribute('aria-expanded') !== 'true');
  });
  navLinks.addEventListener('click', (e) => {
    if (e.target.closest('a')) setMenu(false);
  });
  document.addEventListener('click', (e) => {
    if (navLinks.classList.contains('open') && !e.target.closest('.nav-inner')) setMenu(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && navLinks.classList.contains('open')) {
      setMenu(false);
      navToggle.focus();
    }
  });

  /* 滚动高亮当前栏目 */
  const spyLinks = $$('.nav-links a[href^="#"]');
  const spySections = spyLinks
    .map((a) => document.getElementById(a.getAttribute('href').slice(1)))
    .filter(Boolean);
  if ('IntersectionObserver' in window && spySections.length) {
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const id = entry.target.id;
        spyLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === '#' + id));
      });
    }, { rootMargin: '-45% 0px -50% 0px', threshold: 0 });
    spySections.forEach((sec) => spy.observe(sec));
  }

  /* ---------- 滚动显现 ---------- */

  const revealEls = $$('.reveal');
  if ('IntersectionObserver' in window && !reducedMotion) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -36px 0px' });
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('in'));
  }

  /* ---------- 首屏数字 ---------- */

  const statNums = $$('.stat-num[data-count]');
  if ('IntersectionObserver' in window && !reducedMotion) {
    const statIO = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        statIO.unobserve(entry.target);
        const el = entry.target;
        const target = parseInt(el.dataset.count, 10);
        const dur = 900;
        const start = performance.now();
        (function tick(now) {
          const t = Math.min(1, (now - start) / dur);
          const eased = 1 - Math.pow(1 - t, 3);
          el.textContent = String(Math.round(target * eased));
          if (t < 1) requestAnimationFrame(tick);
        })(start);
      });
    }, { threshold: 0.4 });
    statNums.forEach((el) => statIO.observe(el));
  }

  /* ---------- 仪表盘示意场景 ---------- */

  const HUD_SCENES = {
    normal: {
      ear: 0.295, closed: false, mar: 0.082, blinkRate: 17,
      yawns: 0, yawning: false, yawnDur: 0,
      gaze: 'center', gazeOff: false, phoneNear: false, cupNear: false,
      hand: 'none', handObject: null, gesture: 'IDLE', liftCount: 0,
      closure: 0, distraction: 'none', fps: '30.1', ms: 33,
      desc: '各项指标正常：视线居中、无分心物品、没有闭眼或哈欠。',
    },
    yawn: {
      ear: 0.281, closed: false, mar: 0.612, blinkRate: 15,
      yawns: 1, yawning: true, yawnDur: 1.8,
      gaze: 'center', gazeOff: false, phoneNear: false, cupNear: false,
      hand: 'none', handObject: null, gesture: 'IDLE', liftCount: 0,
      closure: 0, distraction: 'none', fps: '29.4', ms: 34,
      desc: 'MAR 0.612 持续 1.8 s，超过 1.5 s 阈值 → 计入 1 次哈欠；仅此一项贡献 0.25 × 1/5 = 0.05。',
    },
    phone: {
      ear: 0.276, closed: false, mar: 0.094, blinkRate: 14,
      yawns: 0, yawning: false, yawnDur: 0,
      gaze: 'left', gazeOff: true, phoneNear: true, cupNear: false,
      hand: 'object', handObject: 'phone', gesture: 'PHONE CALL', liftCount: 0,
      closure: 0, distraction: 'phone', fps: '27.8', ms: 36,
      desc: '手机贴近耳部并保持握持 ≥ 0.6 s → PHONE CALL；视线偏离（0.15）+ 手机靠近（0.10）= 0.25。',
    },
    tired: {
      ear: 0.158, closed: true, mar: 0.584, blinkRate: 8,
      yawns: 5, yawning: true, yawnDur: 2.1,
      gaze: 'center', gazeOff: false, phoneNear: false, cupNear: false,
      hand: 'none', handObject: null, gesture: 'IDLE', liftCount: 0,
      closure: 2.4, distraction: 'none', fps: '26.4', ms: 38,
      desc: '闭眼 2.4 s（0.35）+ 5 次哈欠（0.25）+ 眨眼 8 次/分（0.12）= 0.72 → 超过 0.7，显示 DROWSY ALERT。',
    },
  };

  const hud = $('#hud');
  const hudPanel = $('#hudPanel');
  const hudDesc = $('#hudDesc');
  const hudTabs = $$('.hud-tab', hud);

  function renderHud(key) {
    const s = HUD_SCENES[key];
    if (!s) return;
    const res = computeScore({
      closure: s.closure, yawns: s.yawns, blinkRate: s.blinkRate,
      gazeOff: s.gazeOff, distraction: s.distraction,
    });
    const st = statusOf(res.score);

    hud.dataset.scene = key;
    hudTabs.forEach((tab) => {
      const selected = tab.dataset.scene === key;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });

    const lines = [];
    lines.push({ text: `EAR: ${s.ear.toFixed(3)}`, cls: s.closed ? 'hl-red' : 'hl-green' });
    lines.push({ text: `MAR: ${s.mar.toFixed(3)}`, cls: 'hl-cyan' });
    lines.push({ text: `Blinks/min: ${s.blinkRate}`, cls: 'hl-white' });
    lines.push({
      text: s.yawning ? `Yawns: ${s.yawns} [OPEN ${s.yawnDur.toFixed(1)}s]` : `Yawns: ${s.yawns}`,
      cls: s.yawning ? 'hl-orange' : 'hl-white',
    });
    lines.push({ text: `Gaze: ${s.gaze}`, cls: s.gaze === 'center' ? 'hl-green' : 'hl-orange' });
    if (s.phoneNear) lines.push({ text: '!! PHONE NEAR !!', cls: 'hl-red hl-strong' });
    if (s.cupNear) lines.push({ text: '!! CUP NEAR !!', cls: 'hl-red hl-strong' });
    if (s.handObject) lines.push({ text: `Hand: ${s.handObject}`, cls: 'hl-red' });
    else if (s.hand === 'detected') lines.push({ text: 'Hand: detected', cls: 'hl-sky' });
    else lines.push({ text: 'Hand: none', cls: 'hl-grey' });
    const gestureActive = s.gesture === 'PHONE CALL' || s.gesture === 'DRINKING' || s.gesture === 'LIFTING';
    lines.push({ text: `Gesture: ${s.gesture}`, cls: gestureActive ? 'hl-orange' : 'hl-white' });
    if (s.liftCount) lines.push({ text: `Lifts: ${s.liftCount}`, cls: 'hl-white' });
    lines.push({
      text: `Score: ${fmt2(res.score)} [${st.label}]`,
      cls: st.key === 'severe' ? 'hl-red hl-strong' : st.key === 'mild' ? 'hl-orange hl-strong' : 'hl-green hl-strong',
    });
    lines.push({ text: `${s.fps} FPS  ${s.ms} ms`, cls: 'hl-fps' });

    hudPanel.innerHTML = lines
      .map((l) => `<div class="hl ${l.cls}">${l.text}</div>`)
      .join('');
    hudDesc.textContent = s.desc;
  }

  hudTabs.forEach((tab, index) => {
    tab.addEventListener('click', () => renderHud(tab.dataset.scene));
    tab.addEventListener('keydown', (e) => {
      let next = null;
      if (e.key === 'ArrowRight') next = (index + 1) % hudTabs.length;
      else if (e.key === 'ArrowLeft') next = (index - 1 + hudTabs.length) % hudTabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = hudTabs.length - 1;
      if (next === null) return;
      e.preventDefault();
      hudTabs[next].focus();
      renderHud(hudTabs[next].dataset.scene);
    });
  });
  const initialScene = new URLSearchParams(window.location.search).get('scene');
  renderHud(initialScene && HUD_SCENES[initialScene] ? initialScene : 'normal');

  /* ---------- 评分模拟器 ---------- */

  const simClosure = $('#simClosure');
  const simYawns = $('#simYawns');
  const simBlink = $('#simBlink');
  const simClosureOut = $('#simClosureOut');
  const simYawnsOut = $('#simYawnsOut');
  const simBlinkOut = $('#simBlinkOut');
  const simGazeOut = $('#simGazeOut');
  const simDistOut = $('#simDistOut');
  const simResult = $('#simResult');
  const simScore = $('#simScore');
  const simStatus = $('#simStatus');
  const simMeter = $('#simMeter');
  const simMeterFill = $('#simMeterFill');
  const simAlert = $('#simAlert');
  const simTotal = $('#simTotal');
  const simTable = $('.sim-table');

  const GAZE_TEXT = { center: '居中 · 记 0', off: '偏离前方 · 记 1.0' };
  const DIST_TEXT = { none: '无 · 记 0', drink: '杯 / 瓶靠近 · 记 0.7', phone: '手机靠近 · 记 1.0' };

  function syncRangeFill(input) {
    const min = parseFloat(input.min);
    const max = parseFloat(input.max);
    const pct = ((parseFloat(input.value) - min) / (max - min)) * 100;
    input.style.setProperty('--pct', pct.toFixed(2) + '%');
  }

  function updateSim() {
    const closure = parseFloat(simClosure.value);
    const yawns = parseInt(simYawns.value, 10);
    const blinkRate = parseInt(simBlink.value, 10);
    const gaze = $('input[name="simGaze"]:checked').value;
    const distraction = $('input[name="simDist"]:checked').value;

    simClosureOut.textContent = closure.toFixed(1) + ' s';
    simYawnsOut.textContent = yawns + ' 次';
    simBlinkOut.textContent = blinkRate + ' 次/分';
    simGazeOut.textContent = GAZE_TEXT[gaze];
    simDistOut.textContent = DIST_TEXT[distraction];
    [simClosure, simYawns, simBlink].forEach(syncRangeFill);

    const res = computeScore({
      closure, yawns, blinkRate,
      gazeOff: gaze === 'off',
      distraction,
    });
    const st = statusOf(res.score);

    simScore.textContent = fmt2(res.score);
    simTotal.textContent = fmt3(res.score);

    simResult.dataset.status = st.key;
    simStatus.innerHTML =
      `<svg class="icon" aria-hidden="true"><use href="#${st.icon}"></use></svg>` +
      `<span class="pill-label">${st.label}</span>` +
      `<span class="pill-zh">${st.zh}</span>`;

    simMeterFill.style.width = (res.score * 100).toFixed(1) + '%';
    simMeter.setAttribute('aria-valuenow', res.score.toFixed(3));
    simMeter.setAttribute('aria-valuetext', `${fmt2(res.score)}，${st.zh}`);

    simAlert.hidden = !(res.score > 0.7);

    res.parts.forEach((p) => {
      const row = simTable.querySelector(`tr[data-part="${p.key}"]`);
      if (!row) return;
      row.querySelector('[data-cell="score"]').textContent = p.component.toFixed(2);
      row.querySelector('[data-cell="contrib"]').textContent = fmt3(p.contribution);
    });
  }

  [simClosure, simYawns, simBlink].forEach((input) => {
    input.addEventListener('input', updateSim);
  });
  $$('input[name="simGaze"], input[name="simDist"]').forEach((input) => {
    input.addEventListener('change', updateSim);
  });
  updateSim();

  /* ---------- 权重条 / 提示浮层 ---------- */

  const tooltip = $('#tooltip');
  let tipTarget = null;

  function showTip(el) {
    tipTarget = el;
    tooltip.textContent = el.dataset.tip;
    tooltip.hidden = false;
    const r = el.getBoundingClientRect();
    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    let x = r.left + r.width / 2;
    x = Math.max(tw / 2 + 8, Math.min(window.innerWidth - tw / 2 - 8, x));
    let y = r.top - 8;
    if (y - th < 6) y = r.bottom + 8 + th; // 上方空间不足时翻到下方
    tooltip.style.left = x + 'px';
    tooltip.style.top = y + 'px';
  }
  function hideTip() {
    tipTarget = null;
    tooltip.hidden = true;
  }
  $$('[data-tip]').forEach((el) => {
    el.addEventListener('pointerenter', () => showTip(el));
    el.addEventListener('pointerleave', hideTip);
    el.addEventListener('focus', () => showTip(el));
    el.addEventListener('blur', hideTip);
  });
  window.addEventListener('scroll', () => { if (tipTarget) hideTip(); }, { passive: true });

  /* ---------- 复制命令 ---------- */

  function legacyCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  }

  $$('.copy-btn').forEach((btn) => {
    let timer = null;
    btn.addEventListener('click', async () => {
      const codeEl = btn.parentElement.querySelector('code');
      if (!codeEl) return;
      const text = codeEl.innerText.replace(/\r\n?/g, '\n').replace(/\s+$/, '');
      let ok = false;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
          ok = true;
        }
      } catch (err) { ok = false; }
      if (!ok) ok = legacyCopy(text);
      if (!ok) return;

      const use = btn.querySelector('use');
      btn.classList.add('copied');
      btn.setAttribute('aria-label', '已复制');
      if (use) use.setAttribute('href', '#i-check');
      clearTimeout(timer);
      timer = setTimeout(() => {
        btn.classList.remove('copied');
        btn.setAttribute('aria-label', '复制命令');
        if (use) use.setAttribute('href', '#i-copy');
      }, 1600);
    });
  });
})();
