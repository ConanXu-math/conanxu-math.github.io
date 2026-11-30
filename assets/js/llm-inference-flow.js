const promptPositions = 'p₁ … p₃₄';
const promptTokenCount = 34;
const reply = '梯度下降沿梯度的反方向更新参数。';
const batchInstructions = {
  load: 'ldr w8, [x0, w1, uxtw #2]',
  storeToken: 'str w8, [x2, w3, uxtw #2]',
  storePosition: 'str x5, [x4, w3, uxtw #3]',
  ret: 'ret',
};

const overviewEdges = {
  requestStage: ['requestLink'],
  hostStage: [],
  transferStage: ['transferLink'],
  computeStage: [],
  streamStage: ['returnLink'],
  finishStage: ['returnLink'],
};

const overviewSteps = [
  {
    stage: 'requestStage',
    title: '发送请求',
    detail: '客户端把「解释梯度下降算法」放进 JSON，发送到模型 API。',
  },
  {
    stage: 'requestStage',
    title: 'CPU 读取请求字节',
    detail: 'HTTP 服务从主存的接收缓冲区解析 JSON，取出这句提示词。',
    host: 'E8 A7 A3 E9 87 8A …\n句子共 24 个 UTF-8 字节',
  },
  {
    stage: 'hostStage',
    title: '套用模板并转换为 Token IDs',
    detail: 'Qwen 的聊天模板添加系统消息、角色标记和助手回答开头，Tokenizer 得到 34 个输入 Token。',
    host: 'input_ids[24] = 104136\n「解释」的 int32 字节为 C8 96 01 00',
  },
  {
    stage: 'hostStage',
    title: '调度 GPU 批次',
    detail: 'Scheduler 按 Token 预算、执行中的请求和可用缓存块选出这轮要计算的位置。',
  },
  {
    stage: 'hostStage',
    title: 'CPU 装填批次输入',
    detail: '用本机编译的 C 函数演示一次装填。LDR 从 x0 + 96 读出 104136，两条 STR 将 ID 和位置分别写到 x2 + 8 和 x4 + 16。',
    host: [
      `b8615808  ${batchInstructions.load}`,
      `b8235848  ${batchInstructions.storeToken}`,
      `f8235885  ${batchInstructions.storePosition}`,
      `d65f03c0  ${batchInstructions.ret}`,
    ].join('\n'),
  },
  {
    stage: 'transferStage',
    title: '批次输入经 PCIe 进入显存',
    detail: '执行进程在 CUDA Stream 上安排主机到设备的复制。GPU 经 PCIe 收到本轮的 Token IDs、序列位置和 Attention 元数据。',
    input: promptPositions,
  },
  {
    stage: 'computeStage',
    title: 'Prefill 处理输入',
    detail: 'GPU 使用显存中的模型权重处理输入，为各层写入输入位置的 Key 和 Value，并采样得到 y₁。',
    input: promptPositions,
    sample: 'y₁',
    cachePositions: promptTokenCount,
    cacheItems: [promptPositions],
    writesCache: true,
  },
  {
    stage: 'streamStage',
    title: '首个 Token 返回服务端',
    detail: 'y₁ 的 ID 返回主机，服务端开始增量解码。KV Cache 此时只包含输入位置。',
    cachePositions: promptTokenCount,
    cacheItems: [promptPositions],
    received: '等待可显示的文本片段',
  },
  {
    stage: 'computeStage',
    title: '第一轮 Decode',
    detail: 'GPU 输入 y₁，读取前 34 个位置的缓存，向位置 34 写入 y₁ 的 Key 和 Value，再采样得到 y₂。',
    input: 'y₁',
    sample: 'y₂',
    cachePositions: promptTokenCount + 1,
    cacheItems: [promptPositions, 'y₁'],
    readsCache: true,
    writesCache: true,
    received: '等待可显示的文本片段',
  },
  {
    stage: 'computeStage',
    title: '第二轮 Decode',
    detail: 'GPU 输入 y₂，读取输入位置和 y₁ 的缓存，向位置 35 写入 y₂ 的 Key 和 Value，再采样得到 y₃。',
    input: 'y₂',
    sample: 'y₃',
    cachePositions: promptTokenCount + 2,
    cacheItems: [promptPositions, 'y₁', 'y₂'],
    readsCache: true,
    writesCache: true,
    received: '等待可显示的文本片段',
  },
  {
    stage: 'streamStage',
    title: '继续生成并显示文本',
    detail: '经过更多轮 Decode 后，服务端把新增文字封装成 SSE 事件。客户端将文字接在已有回答后面。',
    cachePositions: `${promptTokenCount} + k`,
    cacheItems: [promptPositions, 'y₁', 'y₂', '…', 'yₖ'],
    received: '梯度下降',
  },
  {
    stage: 'finishStage',
    title: '请求结束',
    detail: '客户端收齐回答。调度器移除这条请求，KV Cache 管理器释放它对显存块的引用。',
    received: reply,
    finished: true,
  },
];

const tokenStops = {
  waiting: { label: '等待分词', address: '分词完成后，从 input_ids[24] 开始追踪' },
  request: { node: 'tokenRam', label: '主存 · 请求数组', address: 'input_ids[24] · x0 + 96' },
  register: { node: 'tokenRegister', label: 'CPU 寄存器 · w8', address: 'w8 = 104136' },
  batch: { node: 'tokenBatch', label: '主存 · 批次缓冲区', address: 'batch_tokens[2] · x2 + 8' },
  bus: { node: 'tokenBus', label: 'PCIe · 传输中', address: 'DMA 传输 C8 96 01 00' },
  device: { node: 'tokenDevice', label: 'GPU 显存 · 输入缓冲区', address: 'GPU input_ids[2] = 104136' },
  used: { node: 'tokenDevice', label: '追踪终点 · GPU 显存', address: '本轮 input_ids[2] 已用于 Embedding' },
};

const cacheWritePath = {
  nodes: ['gpuSm', 'gpuL2', 'gpuKv'],
  edges: ['l2Sm', 'kvAccess'],
  reverseEdges: ['l2Sm'],
  focus: 'gpuKv',
};

const hardwareSteps = [
  {
    title: '从 SSD 读取权重',
    detail: '模型启动时，加载器访问 safetensors 中的权重。以文件内存映射为例，所需文件页进入主存的页缓存。',
    hardwarePath: 'SSD → 主存页缓存',
    diagram: { nodes: ['weightSsd', 'weightPages'], edges: ['weightRead'], focus: 'weightPages' },
    values: [['来源', 'SSD 的 safetensors 文件'], ['数据', 'BF16 权重'], ['目的地', '主存页缓存']],
  },
  {
    title: '把权重送入显存',
    detail: '加载器安排主机到设备的复制。权重进入 GPU 显存，此后的请求共用这份权重。',
    hardwarePath: '主存 → PCIe → GPU 显存',
    diagram: {
      nodes: ['weightPages', 'cudaStream', 'tokenBus', 'tokenDevice'],
      edges: ['weightTransfer', 'copyCommand', 'tokenArrival'],
      focus: 'tokenDevice',
    },
    values: [['传输方向', '主存 → 显存'], ['写入位置', 'GPU 显存权重区'], ['权重数据量', '约 15.22 GB']],
  },
  {
    title: 'CPU 读取这句请求',
    detail: '请求字节进入主存。CPU 解析 JSON，再运行聊天模板和 Tokenizer，形成供调度使用的整数数组。',
    tokenPosition: 'request',
    tokenEdges: ['tokenizerWrite'],
    hardwarePath: '请求 JSON → Tokenizer → 主存请求数组',
    diagram: { nodes: ['requestJson', 'requestTokenizer', 'tokenRam'], edges: ['jsonTokenizer', 'tokenizerWrite'] },
    values: [['输入字节', 'E8 A7 A3 E9 87 8A …'], ['完整输入', `${promptTokenCount} 个 Token`], ['「解释」的 ID', '104136']],
  },
  {
    title: 'CPU 取出 LDR 指令',
    detail: 'PC 提供第一条指令的地址。取指单元读取指令字，L1I 命中时可从片上的指令缓存取得它。',
    tokenPosition: 'request',
    hardwarePath: 'PC → L1I → 译码器',
    diagram: { nodes: ['instructionPc', 'instructionCache', 'instructionDecoder'], edges: ['pcFetch', 'instructionDecode'] },
    values: [['指令', batchInstructions.load], ['指令地址', '函数首地址 + 0x0'], ['读取字节', '08 58 61 B8']],
  },
  {
    title: '译码并计算读取地址',
    detail: '译码得到基址寄存器 x0、索引 w1 和目标 w8。32 位元素占四个字节，索引 24 左移两位得到 96。',
    tokenPosition: 'request',
    hardwarePath: '译码器 → 地址生成单元 → D-TLB',
    diagram: { nodes: ['instructionDecoder', 'instructionAddress', 'instructionTlb'], edges: ['addressGenerate', 'addressTranslate'] },
    values: [['指令', batchInstructions.load], ['有效地址', 'x0 + 96'], ['索引寄存器', 'w1 = 24'], ['地址翻译', 'D-TLB 与页表']],
  },
  {
    title: '把 Token ID 读入 w8',
    detail: 'CPU 按计算出的地址取回四个字节。数据可由 L1D 返回，未命中时继续访问更低层缓存或主存。',
    tokenPosition: 'register',
    tokenEdges: ['tokenLoad'],
    hardwarePath: 'L1D → 寄存器 w8',
    diagram: { nodes: ['instructionTlb', 'cpuL1d', 'tokenRegister'], edges: ['translatedLoad', 'tokenLoad'] },
    values: [['指令', batchInstructions.load], ['读取地址', 'x0 + 96'], ['读入值', 'w8 = 104136'], ['读取字节', 'C8 96 01 00']],
  },
  {
    title: 'STR 写入 Token ID',
    detail: '第一条 STR 使用批次下标 2 和四字节元素大小算出地址。w8 的值经存储缓冲和缓存写入批次的 Token 数组。',
    tokenPosition: 'batch',
    tokenEdges: ['registerStore', 'tokenStore'],
    hardwarePath: 'w8 → 存储缓冲 → 批次缓冲区',
    diagram: { nodes: ['tokenRegister', 'cpuStoreBuffer', 'tokenBatch'], edges: ['registerStore', 'tokenStore'] },
    values: [
      ['指令', batchInstructions.storeToken], ['写入地址', 'x2 + 8'], ['写入值', '104136'],
      ['写入字节', 'C8 96 01 00'], ['机器码字节', '48 58 23 B8'],
    ],
  },
  {
    title: 'STR 写入序列位置',
    detail: '第二条 STR 写入八字节整数。批次下标仍是 2，序列位置来自 x5。',
    tokenPosition: 'batch',
    hardwarePath: 'x5 → 存储缓冲 → 位置缓冲区',
    diagram: { nodes: ['positionRegister', 'cpuStoreBuffer', 'positionBuffer'], edges: ['positionRegisterStore', 'positionStore'] },
    values: [
      ['指令', batchInstructions.storePosition], ['写入地址', 'x4 + 16'], ['写入值', '24'],
      ['写入字节', '18 00 00 00 00 00 00 00'], ['机器码字节', '85 58 23 F8'],
    ],
  },
  {
    title: 'RET 返回调用方',
    detail: 'CPU 取出并执行最后一条指令，接着从链接寄存器 x30 指定的返回地址继续执行。',
    tokenPosition: 'batch',
    hardwarePath: '链接寄存器 x30 → PC',
    diagram: { nodes: ['instructionLink', 'instructionPc'], edges: ['returnAddress'] },
    values: [['指令', batchInstructions.ret], ['返回地址', 'x30'], ['程序计数器', 'PC ← x30'], ['机器码字节', 'C0 03 5F D6']],
  },
  {
    title: '批次输入经过 PCIe',
    detail: '执行进程在 CUDA Stream 提交复制，复制引擎从页锁定主存读取批次数据，经 PCIe 发送。',
    tokenPosition: 'bus',
    tokenEdges: ['tokenTransfer'],
    hardwarePath: '页锁定主存 → PCIe',
    diagram: {
      nodes: ['tokenBatch', 'positionBuffer', 'cudaStream', 'tokenBus'],
      edges: ['tokenTransfer', 'positionTransfer', 'copyCommand'],
    },
    values: [['主存数据', 'Token IDs、序列位置与索引'], ['跟踪的字节', 'C8 96 01 00']],
  },
  {
    title: '到达 GPU 输入缓冲区',
    detail: '复制引擎把批次数据写入设备输入缓冲区。本轮的 GPU Kernel 可以从显存读取这个 Token ID。',
    tokenPosition: 'device',
    tokenEdges: ['tokenArrival'],
    hardwarePath: 'PCIe → GPU 输入缓冲区',
    diagram: { nodes: ['tokenBus', 'tokenDevice'], edges: ['tokenArrival'] },
    values: [['Token ID', '104136'], ['序列位置', '24'], ['显存输入缓冲区', 'input_ids[2]']],
  },
  {
    title: 'GPU 读取权重和输入',
    detail: 'Kernel 在 SM 上执行。读入 Token ID 后，Embedding 计算按这个整数找到权重表中的行，数据可经 L2 送到 SM。',
    tokenPosition: 'used',
    hardwarePath: '显存 → GPU L2 → SM',
    diagram: { nodes: ['tokenDevice', 'gpuL2', 'gpuSm'], edges: ['gpuFetch', 'l2Sm'], focus: 'gpuL2' },
    values: [['Token ID', '104136'], ['Embedding 权重', '第 104136 行'], ['一行的 BF16 数据', '3584 × 2 = 7168 字节']],
  },
  {
    title: 'SM 执行矩阵计算',
    detail: '典型分块 Kernel 把参与计算的数据放入共享内存或寄存器，计算单元执行乘加，部分和保存在寄存器中。',
    tokenPosition: 'used',
    hardwarePath: '共享内存 → 寄存器 → 计算单元 → 寄存器',
    diagram: {
      nodes: ['gpuSm', 'gpuShared', 'gpuRegister', 'gpuCompute'],
      edges: ['smRegisters', 'smCompute'],
      twoWayEdges: ['smCompute'],
      focus: 'gpuRegister',
    },
    values: [['乘加输入', '激活值与权重分块'], ['部分结果', '寄存器里的累加值']],
  },
  {
    title: 'Prefill 写入输入的 KV Cache',
    detail: '各层算出的 Key 和 Value 写入相应的显存缓存。完整输入处理完后，采样器可以选出第一枚输出 Token。',
    tokenPosition: 'used',
    hardwarePath: 'SM → GPU L2 → 显存中的 KV Cache',
    diagram: cacheWritePath,
    values: [['KV Cache', `${promptTokenCount} 个位置`], ['本轮写入', promptPositions], ['采样', 'y₁']],
  },
  {
    title: 'Decode 读取历史 KV',
    detail: '第一轮 Decode 送入 y₁。Attention Kernel 按块表读取历史位置的 Key 和 Value，供当前位置计算。',
    tokenPosition: 'used',
    hardwarePath: '显存中的 KV Cache → GPU L2 → SM',
    diagram: {
      nodes: ['gpuKv', 'gpuL2', 'gpuSm'],
      edges: ['kvAccess', 'l2Sm'],
      reverseEdges: ['kvAccess'],
      focus: 'gpuL2',
    },
    values: [['本轮输入', 'y₁'], ['读取历史', `${promptTokenCount} 个位置`]],
  },
  {
    title: 'Decode 写入当前位置',
    detail: '当前 Token y₁ 的 Key 和 Value 写回显存中的位置 34。模型继续用这一轮的结果采样 y₂。',
    tokenPosition: 'used',
    hardwarePath: 'SM → GPU L2 → 显存中的新增 KV',
    diagram: cacheWritePath,
    values: [['写入位置', '34，对应 y₁'], ['KV Cache', `${promptTokenCount + 1} 个位置`], ['采样', 'y₂']],
  },
  {
    title: '第二轮 Decode 继续写入',
    detail: 'Kernel 读出包含 y₁ 的历史缓存，计算 y₂ 的 Key 和 Value 后将它们写回显存，随后采样 y₃。',
    tokenPosition: 'used',
    hardwarePath: '显存中的历史 KV → SM → 显存中的新增 KV',
    diagram: { ...cacheWritePath, reverseEdges: [], twoWayEdges: ['l2Sm', 'kvAccess'] },
    values: [['写入位置', '35，对应 y₂'], ['KV Cache', `${promptTokenCount + 2} 个位置`], ['采样', 'y₃']],
  },
  {
    title: '采样结果经 PCIe 返回主存',
    detail: '这一步跟踪 y₃ 的 ID。复制完成后，CPU 可以使用主存中的输出缓冲区做增量文本解码。',
    tokenPosition: 'used',
    hardwarePath: '显存中的输出缓冲区 → PCIe → 主存',
    diagram: {
      nodes: ['tokenDevice', 'tokenBus', 'hostOutput'],
      edges: ['tokenArrival', 'outputCopy'],
      reverseEdges: ['tokenArrival'],
      focus: 'hostOutput',
    },
    values: [['读取位置', 'GPU 显存输出缓冲区'], ['传输方向', '显存 → 主存'], ['传输数据', 'y₃ 的 Token ID']],
  },
];

function highlightDiagram(diagram, path) {
  const svg = diagram.querySelector('.mermaid-diagram[data-rendered-theme] > .mermaid > svg');
  if (!svg) return;

  for (const element of svg.querySelectorAll('.inference-active')) {
    element.classList.remove('inference-active', 'inference-reverse', 'inference-two-way',
      'inference-current-token', 'inference-token-edge');
  }
  if (!path) return svg;

  for (const name of path.nodes) {
    for (const node of svg.querySelectorAll(`:is(.node, .cluster).${name}`)) {
      node.classList.add('inference-active');
      if (name === path.tokenNode) node.classList.add('inference-current-token');
    }
  }
  // Mermaid 为连线 ID 加上图的 ID 前缀。
  for (const edgeId of path.edges ?? []) {
    const edge = svg.getElementById(`${svg.id}-${edgeId}`);
    edge.classList.add('inference-active');
    if (path.tokenEdges?.includes(edgeId)) edge.classList.add('inference-token-edge');
    if (path.reverseEdges?.includes(edgeId)) edge.classList.add('inference-reverse');
    if (path.twoWayEdges?.includes(edgeId)) edge.classList.add('inference-two-way');
  }
  return svg;
}

function mountPlayer(flow, steps, { renderValues, renderDiagrams, stepInterval }) {
  const controls = flow.querySelector('[data-inference-controls]');
  const readout = flow.querySelector('[data-inference-readout]');
  const next = flow.querySelector('[data-inference-next]');
  const play = flow.querySelector('[data-inference-play]');
  const meter = flow.querySelector('[data-inference-meter]');
  const progress = flow.querySelector('[data-inference-progress]');
  const title = flow.querySelector('[data-inference-title]');
  const detail = flow.querySelector('[data-inference-detail]');
  const lastStepIndex = steps.length - 1;
  let stepIndex = 0;
  let playbackTimer = null;

  function redrawDiagrams() {
    renderDiagrams(steps[stepIndex]);
  }

  function renderStep() {
    const step = steps[stepIndex];
    const playing = playbackTimer !== null;
    meter.value = stepIndex + 1;
    progress.textContent = `${stepIndex + 1} / ${steps.length}`;
    title.textContent = step.title;
    detail.textContent = step.detail;
    renderValues(step);
    next.disabled = stepIndex === lastStepIndex;
    play.textContent = playing ? '暂停' : next.disabled ? '重播' : '播放';
    flow.dataset.playing = String(playing);
    redrawDiagrams();
  }

  function stopPlayback() {
    window.clearInterval(playbackTimer);
    playbackTimer = null;
  }

  function advance() {
    stepIndex += 1;
    if (stepIndex === lastStepIndex) stopPlayback();
    renderStep();
  }

  next.addEventListener('click', () => {
    stopPlayback();
    advance();
  });

  play.addEventListener('click', () => {
    if (playbackTimer !== null) {
      stopPlayback();
    } else {
      if (stepIndex === lastStepIndex) stepIndex = 0;
      playbackTimer = window.setInterval(advance, stepInterval);
    }
    renderStep();
  });

  // 主题切换时，Mermaid 会替换图形，重绘完成后恢复当前步骤的高亮。
  new MutationObserver(redrawDiagrams).observe(flow, {
    subtree: true,
    attributes: true,
    attributeFilter: ['data-rendered-theme'],
  });

  meter.max = steps.length;
  renderStep();
  controls.hidden = false;
  readout.hidden = false;
}

function mountOverview(flow) {
  const diagram = flow.querySelector('[data-inference-diagram]');
  const hostRow = flow.querySelector('[data-inference-host-row]');
  const host = flow.querySelector('[data-inference-host]');
  const input = flow.querySelector('[data-inference-input]');
  const sample = flow.querySelector('[data-inference-sample]');
  const cache = flow.querySelector('[data-inference-cache]');
  const cacheItems = flow.querySelector('[data-inference-cache-items]');
  const received = flow.querySelector('[data-inference-reply]');

  function renderValues(step) {
    const positions = step.cacheItems ?? [];
    hostRow.hidden = step.host === undefined;
    host.textContent = step.host ?? '';
    input.parentElement.hidden = step.input === undefined;
    input.textContent = step.input ?? '';
    sample.parentElement.hidden = step.sample === undefined;
    sample.textContent = step.sample ?? '';
    cache.textContent = step.finished ? '请求的缓存引用已释放' : `已写入 ${step.cachePositions ?? '0'} 个位置`;
    received.parentElement.hidden = step.received === undefined;
    received.textContent = step.received ?? '';
    cacheItems.replaceChildren(...positions.map((position, index) => {
      const item = document.createElement('li');
      item.textContent = position;
      const isNew = step.writesCache && index === positions.length - 1;
      if (isNew || step.readsCache) {
        const action = document.createElement('span');
        action.className = 'inference-flow__cache-action';
        action.textContent = isNew ? '写入' : '读取';
        item.classList.add(isNew ? 'is-new' : 'is-read');
        item.append(action);
      }
      return item;
    }));
  }

  mountPlayer(flow, overviewSteps, {
    renderValues,
    renderDiagrams: ({ stage }) => highlightDiagram(diagram, { nodes: [stage], edges: overviewEdges[stage] }),
    stepInterval: 1800,
  });
}

function mountHardware(flow) {
  const values = flow.querySelector('[data-hardware-values]');
  const hardwarePath = flow.querySelector('[data-hardware-path]');
  const route = flow.querySelector('[data-inference-diagram="tokenRoute"]');
  const viewport = route.querySelector('[data-token-viewport]');
  const board = route.querySelector('[data-token-board]');
  const regionTitles = Array.from(board.querySelectorAll('[data-hardware-region-title]'));
  const scrollHint = route.querySelector('[data-token-scroll-hint]');
  const zoom = route.querySelector('[data-token-zoom]');
  const rail = route.querySelector('[data-token-rail]');
  const marker = route.querySelector('[data-token-marker]');
  const location = route.querySelector('[data-token-location]');
  const address = route.querySelector('[data-token-address]');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let diagramWidth = 0;
  let diagramSvg;
  let zoomed = false;
  let tokenNode;
  let focusNode;

  function renderValues(step) {
    const stop = tokenStops[step.tokenPosition ?? 'waiting'];
    location.textContent = stop.label;
    address.textContent = stop.address;
    hardwarePath.textContent = step.hardwarePath;
    values.replaceChildren(...step.values.map(([name, value]) => {
      const field = document.createElement('div');
      const label = document.createElement('dt');
      const entry = document.createElement('dd');
      const code = document.createElement('code');
      label.textContent = name;
      code.textContent = value;
      entry.append(code);
      field.append(label, entry);
      return field;
    }));
  }

  function positionRegionTitles() {
    if (!diagramSvg?.isConnected) {
      for (const title of regionTitles) title.hidden = true;
      delete board.dataset.regionTitlesReady;
      return;
    }

    const boardBox = board.getBoundingClientRect();
    for (const title of regionTitles) {
      const region = diagramSvg.querySelector(`.cluster[id$="-${title.dataset.hardwareRegionTitle}"] > rect`);
      const rect = region.getBoundingClientRect();
      title.style.left = `${rect.left + rect.width / 2 - boardBox.left}px`;
      const edge = title.dataset.hardwareRegionTitle === 'RAM' ? rect.bottom : rect.top;
      title.style.top = `${edge - boardBox.top}px`;
      title.hidden = false;
    }
    board.dataset.regionTitlesReady = 'true';
  }

  function positionDiagram(animate) {
    const canZoom = diagramWidth > viewport.clientWidth;
    if (!canZoom) zoomed = false;
    board.style.minWidth = zoomed ? `${diagramWidth}px` : '';
    zoom.hidden = !canZoom;
    zoom.textContent = zoomed ? '返回全图' : '放大查看';
    scrollHint.hidden = !zoomed;
    positionRegionTitles();
    if (tokenNode?.isConnected) {
      const nodeBox = tokenNode.getBoundingClientRect();
      const x = nodeBox.left + nodeBox.width / 2 - rail.getBoundingClientRect().left;
      marker.classList.toggle('is-moving', animate && !marker.hidden);
      marker.style.setProperty('--token-marker-x', `${x}px`);
      marker.hidden = false;
    } else {
      marker.hidden = true;
    }

    if (!zoomed || !focusNode?.isConnected) return;
    const focusBox = focusNode.getBoundingClientRect();
    const viewportBox = viewport.getBoundingClientRect();
    if (focusBox.left < viewportBox.left + 4 || focusBox.right > viewportBox.right - 4) {
      viewport.scrollTo({
        left: viewport.scrollLeft + focusBox.left + (focusBox.width - viewportBox.width) / 2 - viewportBox.left,
        behavior: animate && !reducedMotion.matches ? 'smooth' : 'auto',
      });
    }
  }

  function renderDiagrams(step) {
    const stop = tokenStops[step.tokenPosition ?? 'waiting'];
    const nodes = stop.node ? [...step.diagram.nodes, stop.node] : step.diagram.nodes;
    diagramSvg = highlightDiagram(route, { ...step.diagram, nodes, tokenNode: stop.node, tokenEdges: step.tokenEdges });
    if (diagramSvg) diagramWidth = Math.ceil(diagramSvg.viewBox.baseVal.width);
    tokenNode = stop.node ? diagramSvg?.querySelector(`.node.${stop.node}`) : null;
    const focus = stop.node && step.tokenPosition !== 'used' ? stop.node : step.diagram.focus;
    const previous = focusNode;
    focusNode = diagramSvg?.querySelector(`.node.${focus}`);
    positionDiagram(previous?.isConnected && previous !== focusNode);
  }

  zoom.addEventListener('click', () => {
    zoomed = !zoomed;
    positionDiagram(false);
  });
  new ResizeObserver(() => positionDiagram(false)).observe(viewport);
  mountPlayer(flow, hardwareSteps, { renderValues, renderDiagrams, stepInterval: 1000 });
}

mountOverview(document.querySelector('[data-inference-flow]'));
mountHardware(document.querySelector('[data-inference-hardware]'));
