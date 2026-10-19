import { MixScene } from './scene.js';
import { stepMeta, stepContent } from './steps.js';

const app = document.querySelector('#app');

async function start() {
  const response = await fetch('./src/trace.json');
  if (!response.ok) throw new Error(`无法读取演示数据：HTTP ${response.status}`);
  const trace = await response.json();
  if (trace.encoder.hash_levels.length !== 32 || trace.encoder.concatenated_hash_features.length !== 64) {
    throw new Error('数值记录不完整：应有 32 层、64 维 hash 特征。');
  }

  app.innerHTML = `
    <div class="app-shell">
      <header class="topbar">
        <div class="brand"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>
          <div><span class="eyebrow">INTERACTIVE CODE WALKTHROUGH</span><h1>MixGS <em>单个 GS 推理实验室</em></h1></div>
        </div>
        <div class="header-meta"><span class="source-pill">Rubble 配置 · 32 层 HashGrid</span><span class="example-pill">示例权重 · 非训练 checkpoint</span></div>
      </header>

      <main class="workspace">
        <aside class="step-sidebar" aria-label="计算步骤">
          <div class="sidebar-heading">推理路径 <span>01 — 12</span></div>
          <nav id="step-list" class="step-list"></nav>
          <div class="sidebar-foot"><span class="pulse-dot"></span> 从粗 GS 到细 GS<br><small>全部使用同一组可复算数字</small></div>
        </aside>

        <section class="visual-column" aria-label="三维演示">
          <div class="visual-head">
            <div><span class="section-kicker">SPATIAL VIEW</span><strong id="scene-name"></strong></div>
            <button type="button" id="reset-view" class="icon-button" aria-label="重置三维视角">重置视角 ↗</button>
          </div>
          <div class="viewport-wrap"><div id="viewport" class="viewport" role="img" aria-label="可旋转的三维 Gaussian 与 hash-grid 演示"></div>
            <div class="view-corner-tag" id="view-tag"></div>
            <div class="view-legend" id="view-legend"></div>
            <div class="view-hint">拖动旋转 · 滚轮缩放 <span id="corner-hint"></span></div>
          </div>
          <div class="scene-caption"><span class="caption-rule"></span><p id="scene-caption-text"></p></div>
        </section>

        <section class="calculation-column" aria-labelledby="step-title">
          <div class="calc-top"><span id="step-index" class="step-index"></span><span id="step-tag" class="step-tag"></span></div>
          <h2 id="step-title"></h2><p id="step-lead" class="step-lead"></p>
          <div id="calculation" class="calculation" aria-live="polite"></div>
        </section>
      </main>

      <footer class="transport" aria-label="演示控制">
        <div class="transport-left"><button type="button" id="previous" class="transport-button">← 上一步</button>
          <button type="button" id="play" class="play-button" aria-pressed="false">▶ 播放</button>
          <button type="button" id="next" class="transport-button">下一步 →</button></div>
        <div class="transport-progress"><div class="progress-label"><span id="progress-name"></span><span id="progress-count"></span></div>
          <input id="progress-range" type="range" min="0" max="11" value="0" aria-label="选择计算步骤" />
          <div class="progress-track"><div id="progress-fill"></div></div>
        </div>
        <div class="transport-keyboard">键盘 <kbd>←</kbd> <kbd>→</kbd> 切换</div>
      </footer>
    </div>`;

  const list = document.querySelector('#step-list');
  list.innerHTML = stepMeta.map((item, i) => `
    <button type="button" class="step-nav" data-step="${i}" aria-label="第 ${i+1} 步：${item.title}">
      <span class="step-number">${String(i+1).padStart(2, '0')}</span>
      <span class="step-nav-label">${item.title}</span>
      <span class="step-nav-line" aria-hidden="true"></span>
    </button>`).join('');

  let current = 0;
  let selectedCorner = 0;
  let timer = null;
  const scene = new MixScene(document.querySelector('#viewport'), trace, (corner) => selectCorner(corner));

  function selectCorner(corner) {
    selectedCorner = corner;
    scene.renderStep(current, selectedCorner, false);
    document.querySelector('#calculation').innerHTML = stepContent(current, trace, selectedCorner);
  }

  function pause() {
    if (timer) clearInterval(timer);
    timer = null;
    const button = document.querySelector('#play');
    button.textContent = '▶ 播放';
    button.setAttribute('aria-pressed', 'false');
  }

  function go(index, fromPlayback = false) {
    current = Math.min(stepMeta.length - 1, Math.max(0, index));
    selectedCorner = 0;
    const item = stepMeta[current];
    document.querySelector('#step-title').textContent = item.title;
    document.querySelector('#step-lead').textContent = item.lead;
    document.querySelector('#step-index').textContent = `${String(current+1).padStart(2, '0')} / ${stepMeta.length}`;
    document.querySelector('#step-tag').textContent = item.tag;
    document.querySelector('#scene-name').textContent = item.scene;
    document.querySelector('#view-tag').textContent = item.tag;
    document.querySelector('#progress-name').textContent = item.title;
    document.querySelector('#progress-count').textContent = `${current+1} / ${stepMeta.length}`;
    document.querySelector('#scene-caption-text').textContent = current >= 9 ?
      '为了观察细 GS 与原粗 GS 的相对位置，椭球半径和 offset 位移仅在 3D 视图中放大 22 倍。' :
      current === 3 || current === 4 ? '立方体显示当前层的一个网格单元；角点球体的大小反映插值权重。' :
      current >= 5 && current <= 8 ? '柱子的高度表示该维数值；实际计算数值见右侧面板。' :
      '3D 视图用于观察空间关系；右侧数值保留原始单位。';
    document.querySelector('#view-legend').innerHTML = current === 3 || current === 4 ?
      '<span><i class="legend-dot white"></i>查询点</span><span><i class="legend-dot orange"></i>角点 / 权重</span><span><i class="legend-dot mint"></i>选中角点</span>' :
      current >= 5 && current <= 8 ?
      '<span><i class="legend-dot mint"></i>正值</span><span><i class="legend-dot red"></i>负值</span><span><i class="legend-dot muted"></i>零</span>' :
      `<span><i class="legend-dot orange"></i>原粗 GS</span>${current >= 9 ? '<span><i class="legend-dot mint"></i>生成的细 GS</span>' : ''}`;
    document.querySelector('#corner-hint').textContent = current === 3 || current === 4 ? '· 点击角点查看贡献' : '';
    document.querySelector('#calculation').innerHTML = stepContent(current, trace, selectedCorner);
    document.querySelectorAll('.step-nav').forEach((button, i) => {
      button.classList.toggle('active', i === current);
      if (i === current) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    document.querySelector('#previous').disabled = current === 0;
    document.querySelector('#next').disabled = current === stepMeta.length - 1;
    document.querySelector('#progress-range').value = current;
    document.querySelector('#progress-fill').style.width = `${100 * current / (stepMeta.length - 1)}%`;
    document.querySelector('#calculation').scrollTop = 0;
    scene.renderStep(current, selectedCorner);
    if (!fromPlayback) pause();
  }

  list.addEventListener('click', (event) => {
    const button = event.target.closest('[data-step]');
    if (button) go(Number(button.dataset.step));
  });
  document.querySelector('#calculation').addEventListener('click', (event) => {
    const button = event.target.closest('[data-corner]');
    if (button) selectCorner(Number(button.dataset.corner));
  });
  document.querySelector('#previous').addEventListener('click', () => go(current - 1));
  document.querySelector('#next').addEventListener('click', () => go(current + 1));
  document.querySelector('#reset-view').addEventListener('click', () => scene.resetView());
  document.querySelector('#progress-range').addEventListener('input', (event) => go(Number(event.target.value)));
  document.querySelector('#play').addEventListener('click', () => {
    if (timer) return pause();
    if (current === stepMeta.length - 1) go(0);
    const button = document.querySelector('#play');
    button.textContent = 'Ⅱ 暂停';
    button.setAttribute('aria-pressed', 'true');
    timer = setInterval(() => {
      if (current === stepMeta.length - 1) return pause();
      go(current + 1, true);
    }, 2800);
  });
  document.addEventListener('keydown', (event) => {
    if (event.target instanceof HTMLElement && ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) return;
    if (event.key === 'ArrowRight') go(current + 1);
    if (event.key === 'ArrowLeft') go(current - 1);
  });
  go(0);
}

start().catch((error) => {
  console.error(error);
  app.innerHTML = `<main class="error-screen"><h1>演示无法启动</h1><p>${error.message}</p>
    <p>请在 visual-demo 目录运行 <code>npm install</code> 和 <code>npm run dev</code>，再打开本地地址。</p></main>`;
});
