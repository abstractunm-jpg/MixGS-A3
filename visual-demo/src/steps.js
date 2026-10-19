export const stepMeta = [
  { title: '粗 GS 输入', tag: 'INPUT', scene: '椭球 / 世界坐标', lead: '先看一个通过可见性筛选的粗 Gaussian。这里展示的是模型储存的原始参数。' },
  { title: '激活原始属性', tag: 'ACTIVATION', scene: '椭球 / 世界坐标', lead: '缩放取指数，旋转归一化，不透明度取 sigmoid；中心与 offset 保持原值。' },
  { title: '中心归一化', tag: 'HASH INPUT', scene: '归一化边界立方体', lead: '粗 GS 的 xyz 是 hash-grid 的输入，先映射到 [0,1]³。' },
  { title: '第 0 层：八角点插值', tag: 'HASH 00 / 31', scene: '网格单元 / 点击角点', lead: '第 0 层是密集表：找到单元格、计算 smoothstep，再把八个 embedding 加权求和。' },
  { title: '第 31 层：哈希插值', tag: 'HASH 31 / 31', scene: '网格单元 / 点击角点', lead: '最高分辨率层使用哈希表；插值方法与第 0 层相同，只有查表索引不同。' },
  { title: '拼接 64 维空间特征', tag: 'ENCODER OUTPUT', scene: '64 维特征柱', lead: '32 层 × 每层 2 维 = 64 维。此示例中只有首末层的查询值非零。' },
  { title: '空间分支线性投影', tag: '64 → 32', scene: '32 维空间输出', lead: '空间 MLP 首层是 Linear(64,32)，没有紧随其后的 ReLU。' },
  { title: '视角与粗 GS 条件', tag: '10 → 32', scene: '32 维条件输出', lead: '视角平移、粗缩放和粗旋转组成 10 维条件向量，再过 Linear 与 ReLU。' },
  { title: '门控融合与隐藏层', tag: 'FUSION', scene: '32 维隐藏值', lead: '条件分支形成逐通道门值，与空间分支相乘；随后经过一层 Linear 与 ReLU。' },
  { title: '四个属性输出头', tag: 'DECODER HEADS', scene: '生成的细 GS', lead: '颜色、旋转、缩放、不透明度四个头读取同一个 32 维隐藏向量。' },
  { title: '组装细 GS', tag: 'FINE GAUSSIAN', scene: '粗 GS + 细 GS', lead: '将原粗 GS 的中心加 offset，激活颜色、归一化旋转、限制缩放。' },
  { title: '协方差与最终渲染输入', tag: 'RENDER INPUT', scene: '两个 GS / 放大显示', lead: '细 GS 生成后，原粗 GS 仍保留；二者一起送入光栅化器。' },
];

export const fmt = (number, digits = 6) =>
  Math.abs(number) < 1e-5 && number !== 0 ? Number(number).toExponential(3) : Number(number).toFixed(digits);
export const vector = (values, digits = 6) => `(${values.map((v) => fmt(v, digits)).join(', ')})`;

const equation = (label, formula, substitution, result) => `
  <div class="equation">
    <span class="equation-label">${label}</span>
    <div class="equation-formula">${formula}</div>
    <div class="equation-substitution">${substitution}</div>
    <div class="equation-result">${result}</div>
  </div>`;

const callout = (content) => `<p class="callout">${content}</p>`;
const param = (name, value) => `<div class="param"><span>${name}</span><strong>${value}</strong></div>`;

function hashDetails(trace, level, selectedCorner) {
  const data = trace.encoder.hash_levels[level];
  const selected = data.corners[selectedCorner];
  const bit = selected.bits_xyz.join('');
  const coordinate = data.grid_base.map((base, i) => base + data.fraction[i]);
  const factor = selected.bits_xyz.map((b, i) => b ? `S<sub>${'xyz'[i]}</sub>` : `(1−S<sub>${'xyz'[i]}</sub>)`).join(' · ');
  const rows = data.corners.map((corner, i) => `
    <button type="button" class="corner-row ${i === selectedCorner ? 'selected' : ''}"
      data-corner="${i}" aria-pressed="${i === selectedCorner}">
      <span class="corner-bit">${corner.bits_xyz.join('')}</span>
      <span>${corner.local_table_index}</span>
      <span>${fmt(corner.weight)}</span>
      <span>${vector(corner.embedding, 3)}</span>
    </button>`).join('');
  return `
    ${equation('层分辨率', `s<sub>${level}</sub> = 32 · r<sup>${level}</sup> − 1`,
      `r = (2048 / 32)<sup>1/31</sup> = ${fmt(trace.encoder.per_level_scale, 9)}`,
      `s = ${fmt(data.scale)}；单轴分辨率 R = ${data.resolution}`)}
    ${equation('落入哪个单元格', `p = u · s；g = ⌊p⌋；f = p − g`,
      `p = ${vector(coordinate)}；g = ${vector(data.grid_base, 0)}`,
      `f = ${vector(data.fraction)}`)}
    ${equation('平滑插值系数', `S(f) = f²(3−2f)`, `f = ${vector(data.fraction)}`,
      `S = ${vector(data.smooth_fraction)}`)}
    <div class="minor-heading">八个角点 <span>点击一行或 3D 球体检查贡献</span></div>
    <div class="corner-table" role="group" aria-label="第 ${level} 层八角点">
      <div class="corner-head"><span>角点</span><span>表索引</span><span>权重</span><span>embedding</span></div>
      ${rows}
    </div>
    ${equation(`角点 ${bit} 的计算`, `w<sub>${bit}</sub> = ${factor}`,
      `w = ${fmt(selected.weight)}；e = ${vector(selected.embedding)}`,
      `w · e = ${vector(selected.weighted_embedding, 8)}`)}
    ${level === 31 ? callout(`哈希表有 ${data.table_size.toLocaleString()} 行。本角点网格坐标 ${vector(selected.grid, 0)}，异或哈希后取模得到局部索引 ${selected.local_table_index}；加本层起始偏移 ${data.table_offset.toLocaleString()}，全局索引是 ${selected.global_table_index.toLocaleString()}。`) :
      callout(`第 0 层是密集表：index = x + 32y + 32²z。角点 ${bit} 的网格坐标为 ${vector(selected.grid, 0)}，局部索引为 ${selected.local_table_index}。`)}
    ${equation('八角点求和', `e<sup>(${level})</sup> = Σ<sub>b∈{0,1}³</sub> w<sub>b</sub> E[g+b]`,
      `8 个权重之和 = ${fmt(data.corners.reduce((sum, c) => sum + c.weight, 0))}`,
      `该层输出 ${vector(data.output, 9)}`)}
    ${callout('示例网络参数：本层八个查询点的 embedding 如表所列；第 1～30 层的查询值均设为 (0,0)。实际 checkpoint 的表值由训练得到。')}`;
}

function levelRows(trace) {
  return trace.encoder.hash_levels.map(({ level, output }) => `
    <div class="level-row ${level === 0 || level === 31 ? 'active' : ''}">
      <span>L${String(level).padStart(2, '0')}</span>
      <span>${fmt(output[0], 6)}</span><span>${fmt(output[1], 6)}</span>
    </div>`).join('');
}

export function stepContent(index, trace, selectedCorner) {
  const raw = trace.coarse_raw;
  const decoder = trace.decoder;
  const fine = trace.fine_gaussian;
  const coarse = trace.original_coarse_gaussian;
  const h0 = decoder.hidden_relu_32[0];
  const h1 = decoder.hidden_relu_32[1];
  switch (index) {
    case 0:
      return `
        <div class="param-list">
          ${param('中心 xyz', vector(raw.xyz, 2))}
          ${param('offset', vector(raw.offset, 2))}
          ${param('原始 log-scale', vector(raw.raw_scaling))}
          ${param('原始四元数 wxyz', vector(raw.raw_rotation, 0))}
          ${param('原始 opacity logit', fmt(raw.raw_opacity))}
          ${param('视角矩阵末行平移', vector(raw.pose_translation, 2))}
        </div>
        ${callout('已假设这个 GS 通过 prefilter_voxel。中心与粗属性会进入网络；offset 不进解码器，而是在最后移动新 GS 中心。')}`;
    case 1:
      return `
        ${equation('缩放', 'scale = exp(raw_scale)', `exp${vector(raw.raw_scaling)}`, vector(coarse.scale, 3))}
        ${equation('旋转', 'q = raw_q / ‖raw_q‖', `‖(1,0,0,0)‖ = 1`, vector(coarse.quaternion_wxyz, 0))}
        ${equation('不透明度', 'α = σ(raw_α) = 1 / (1 + e<sup>−raw_α</sup>)',
          `raw_α = ln(4) = ${fmt(raw.raw_opacity)}`, `α = ${fmt(coarse.opacity)}`)}
        ${callout('网络使用“已激活”的粗 GS 缩放与旋转。原始粗 GS 也会留到最后参与渲染。')}`;
    case 2:
      return `
        ${equation('边界归一化', 'u = (xyz + B) / (2B)',
          `B = 202.19；xyz = ${vector(raw.xyz, 2)}；2B = 404.38`,
          `u = ${vector(trace.encoder.normalized_xyz, 9)}`)}
        <div class="param-list">
          ${param('u<sub>x</sub>', '212.19 / 404.38 = ' + fmt(trace.encoder.normalized_xyz[0], 9))}
          ${param('u<sub>y</sub>', '204.19 / 404.38 = ' + fmt(trace.encoder.normalized_xyz[1], 9))}
          ${param('u<sub>z</sub>', '207.19 / 404.38 = ' + fmt(trace.encoder.normalized_xyz[2], 9))}
        </div>
        ${callout('3D 立方体表示归一化坐标范围；白点对应原粗 GS 中心。')}`;
    case 3:
      return hashDetails(trace, 0, selectedCorner);
    case 4:
      return hashDetails(trace, 31, selectedCorner);
    case 5:
      return `
        ${equation('特征维度', 'E = concat(e⁽⁰⁾, e⁽¹⁾, …, e⁽³¹⁾)',
          '32 层 × 每层 2 维', 'E ∈ ℝ⁶⁴')}
        ${equation('本例非零分量', '[E₀,E₁,E₆₂,E₆₃] = [e⁽⁰⁾,e⁽³¹⁾]',
          `${vector(trace.encoder.hash_levels[0].output, 9)} 与 ${vector(trace.encoder.hash_levels[31].output, 9)}`,
          `[${[0,1,62,63].map((i) => fmt(trace.encoder.concatenated_hash_features[i], 9)).join(', ')}]`)}
        <div class="minor-heading">全部 32 层输出 <span>每层两列</span></div>
        <div class="level-list"><div class="level-row heading"><span>层</span><span>通道 0</span><span>通道 1</span></div>${levelRows(trace)}</div>
        ${callout('柱状图沿水平方向依次绘制 64 维；红色表示负值，淡柱表示零。')}`;
    case 6:
      return `
        ${equation('空间线性层', 'a = Wₛ E + bₛ；Linear(64,32)',
          '只有 W[0,0]=1、W[0,62]=2、W[1,1]=−1、W[1,63]=1；其余为 0',
          `a = (${fmt(decoder.spatial_linear_32[0], 9)}, ${fmt(decoder.spatial_linear_32[1], 9)}, 0 × 30)`)}
        ${equation('第 0 通道', 'a₀ = E₀ + 2E₆₂',
          `${fmt(trace.encoder.concatenated_hash_features[0], 9)} + 2 × ${fmt(trace.encoder.concatenated_hash_features[62], 9)}`,
          fmt(decoder.spatial_linear_32[0], 9))}
        ${equation('第 1 通道', 'a₁ = −E₁ + E₆₃',
          `−(${fmt(trace.encoder.concatenated_hash_features[1], 9)}) + (${fmt(trace.encoder.concatenated_hash_features[63], 9)})`,
          fmt(decoder.spatial_linear_32[1], 9))}`;
    case 7:
      return `
        ${equation('十维条件向量', 'c = [视角 t₃, 粗 scale₃, 粗 q₄]',
          `${vector(raw.pose_translation, 2)} + ${vector(coarse.scale, 2)} + ${vector(coarse.quaternion_wxyz, 0)}`,
          `[${decoder.condition_input_10.map((v) => fmt(v, 2)).join(', ')}]`)}
        ${equation('Linear(10,32) + ReLU', 'z = ReLU(Wc + b)',
          'z₀ = −0.25(−2) + 1(0.10) = 0.60；z₁ = 0.4(1) + 0.1(1) = 0.50',
          `z = (${fmt(decoder.condition_relu_32[0])}, ${fmt(decoder.condition_relu_32[1])}, 0 × 30)`)}
        ${callout('这一步说明为什么同一个粗 GS 在不同相机视角下可能生成不同的细 GS 属性。')}`;
    case 8:
      return `
        ${equation('计算门值', 'g = 2σ(z) − 1',
          'g₀ = 2σ(0.6)−1；g₁ = 2σ(0.5)−1',
          `g = (${fmt(decoder.gate_32[0], 9)}, ${fmt(decoder.gate_32[1], 9)}, 0 × 30)`)}
        ${equation('逐通道融合', 'm = a ⊙ g',
          `${fmt(decoder.spatial_linear_32[0], 9)} × ${fmt(decoder.gate_32[0], 9)}；${fmt(decoder.spatial_linear_32[1], 9)} × ${fmt(decoder.gate_32[1], 9)}`,
          `m = (${fmt(decoder.gated_32[0], 9)}, ${fmt(decoder.gated_32[1], 9)}, 0 × 30)`)}
        ${equation('小 MLP', 'h = ReLU(Wₜm + bₜ)',
          '本例 Wₜ 的前两个对角元素为 1，其余为 0',
          `h = (${fmt(h0, 9)}, ${fmt(h1, 9)}, 0 × 30)`)}
        ${callout('空间支路输出不是直接送到四个头；它先被视角与粗 GS 条件逐通道调制。')}`;
    case 9:
      return `
        ${equation('颜色头：3 维 logit', '[0.1+2h₀, −0.2−2h₁, 0.3+h₀−h₁]',
          `h₀=${fmt(h0, 9)}；h₁=${fmt(h1, 9)}`, vector(decoder.color_logits, 9))}
        ${equation('旋转头：4 维增量', '[0, 0.5h₀, 0.5h₁, 0]', '', vector(decoder.delta_rotation, 9))}
        ${equation('缩放头：3 维绝对值', '[0.05+0.1h₀, 0.03+0.1h₁, 0.01]', '', vector(decoder.predicted_scaling, 9))}
        ${equation('不透明度头：1 维', 'α = σ(0.5+h₀+h₁)',
          `logit=${fmt(decoder.opacity_logit, 9)}`, fmt(decoder.predicted_opacity, 9))}
        ${callout('颜色的 sigmoid 在渲染器里执行；不透明度的 sigmoid 已在解码器头内部执行。缩放头输出绝对尺寸，不是粗缩放的差值。')}`;
    case 10:
      return `
        ${equation('细 GS 中心', 'xyz<sub>fine</sub> = xyz<sub>coarse</sub> + offset',
          `${vector(raw.xyz, 2)} + ${vector(raw.offset, 2)}`, vector(fine.xyz, 2))}
        ${equation('颜色', 'rgb = σ(color logits)', vector(decoder.color_logits, 9), vector(fine.rgb, 9))}
        ${equation('缩放', 's = max(predicted scale, 0.0005)',
          vector(decoder.predicted_scaling, 9), vector(fine.scale, 9))}
        ${equation('旋转', 'q = normalize(q<sub>coarse</sub> + Δq)',
          `${vector(coarse.quaternion_wxyz, 0)} + ${vector(decoder.delta_rotation, 9)}`,
          vector(fine.quaternion_wxyz, 9))}
        ${equation('不透明度', 'α = σ(0.5+h₀+h₁)', '', fmt(fine.opacity, 9))}
        ${callout('3D 椭球大小与 offset 位移都放大 22 倍以方便观察；上面的属性数值没有放大。')}`;
    case 11:
      return `
        ${equation('空间协方差', 'Σ = R(q) · diag(sₓ²,sᵧ²,s𝓏²) · R(q)ᵀ',
          `细 GS 缩放 = ${vector(fine.scale, 9)}`,
          `<div class="matrix">${fine.covariance.map((row) => `<span>${row.map((v) => fmt(v, 9)).join('　')}</span>`).join('')}</div>`)}
        <div class="minor-heading">光栅化器收到的顺序</div>
        <div class="result-pair">
          <div><span class="pair-index">01 / 细 GS</span><strong>${vector(fine.xyz, 2)}</strong><small>opacity ${fmt(fine.opacity)} · scale ${vector(fine.scale, 5)}</small></div>
          <div><span class="pair-index">02 / 原粗 GS</span><strong>${vector(coarse.xyz, 2)}</strong><small>opacity ${fmt(coarse.opacity)} · scale ${vector(coarse.scale, 3)}</small></div>
        </div>
        ${callout('render_mix 把新生成的细 GS 排在前面，再拼接原粗 GS。此处只演示属性生成与送入光栅化器前的数据，未计算某个像素的 alpha 合成。')}`;
    default:
      return '';
  }
}
