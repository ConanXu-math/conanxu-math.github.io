const peak = 989;
const bandwidth = 3.35;
const knee = peak / bandwidth;
const byId = id => document.getElementById(id);
const show = (id, value) => { byId(id).value = value; };
const percentage = value => (100 * value).toFixed(1) + '%';
const decimal = (value, digits) => value > 0 && value < 0.5 * 10 ** -digits
  ? value.toExponential(2) : value.toFixed(digits);

function interactive(id, draw) {
  const figure = byId(id);
  const fields = [...figure.querySelectorAll('input,select')];
  const refresh = () => {
    const invalid = fields.find(field => !field.validity.valid);
    if (invalid) {
      figure.querySelectorAll('output').forEach(output => { output.value = '—'; });
      figure.querySelector('.infra-stack')?.setAttribute('hidden', '');
      return;
    }
    figure.querySelector('.infra-stack')?.removeAttribute('hidden');
    draw(Object.fromEntries(fields.map(field => [field.name, Number(field.value)])), figure);
  };
  fields.forEach(field => { field.required = true; });
  figure.addEventListener('input', refresh);
  refresh();
}

function presets(id, property, convert) {
  const figure = byId(id);
  const slider = figure.querySelector('input');
  for (const button of figure.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      slider.value = convert(Number(button.dataset[property]));
      slider.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
}

function splitBar(figure, fraction) {
  const [first, second] = figure.querySelectorAll('.infra-stack i');
  first.style.flex = fraction;
  second.style.flex = 1 - fraction;
}

interactive('roof-chart', ({power}, figure) => {
  const raw = 10 ** power;
  const intensity = Math.abs(raw - knee) < 0.005 ? knee : Number(raw.toFixed(2));
  const speed = Math.min(peak, intensity * bandwidth);
  show('intensity', intensity.toFixed(2) + ' FLOP/Byte');
  show('performance', speed.toFixed(2) + ' TFLOPS');
  show('utilization', (100 * speed / peak).toFixed(2) + '%');
  show('bound', intensity === knee ? '转折点' : intensity < knee ? '显存带宽' : '计算能力');
  const x = 55 + 110 * Math.log10(intensity);
  const y = 235 - 67 * Math.log10(speed);
  const dot = figure.querySelector('circle');
  dot.setAttribute('cx', x);
  dot.setAttribute('cy', y);
  figure.querySelector('.infra-guide').setAttribute('d', 'M55 ' + y + 'H' + x + 'V208');
});
presets('roof-chart', 'intensity', Math.log10);

function cell(text, className) {
  const item = document.createElement('span');
  item.textContent = text;
  item.className = className;
  return item;
}

interactive('tiles', ({tile}, figure) => {
  const positions = [4 + tile - 1, (tile - 1) * 4 + 2, 6];
  figure.querySelectorAll('.infra-matrix').forEach((matrix, i) => {
    matrix.replaceChildren(...Array.from({length: 16}, (_, k) =>
      cell('', k === positions[i] ? 'infra-color-' + i : '')));
  });
  show('product', 'k = ' + tile + '　A[2,' + tile + '] × B[' + tile + ',3]');
});

interactive('training-cost', ({params, tokens, gpus, mfu}, figure) => {
  const flops = 6 * params * 1e9 * tokens * 1e12;
  const hours = flops / (peak * 1e12 * mfu / 100 * 3600);
  show('flops', flops.toExponential(2));
  show('hours', decimal(hours / 1e6, 2));
  show('days', decimal(hours / (24 * gpus), 1));
  splitBar(figure, mfu / 100);
});

interactive('zero', ({group}, figure) => {
  const p = 2 ** group;
  show('group-size', p + ' 块 GPU');
  const bytes = [16, 4 + 12 / p, 2 + 14 / p, 16 / p];
  figure.querySelectorAll('.infra-bars > div').forEach((row, i) => {
    const gb = 7.5 * bytes[i];
    row.querySelector('meter').value = gb;
    row.querySelector('output').value = gb.toFixed(3) + ' GB';
  });
});

function timeline(grid, rows, width, label) {
  grid.style.setProperty('--columns', width);
  grid.classList.toggle('infra-dense', width > 16);
  grid.classList.toggle('infra-wide', width > 27);
  grid.replaceChildren(...rows.flatMap((row, i) => [
    cell(label + (i + 1), 'infra-axis'),
    ...Array.from({length: width}, (_, j) => {
      const value = row[j];
      if (value === undefined) return cell('', '');
      const name = label === 'S' ? value + 1 : 'ABCD'[value];
      return cell(name, 'infra-color-' + value % 4);
    })
  ]));
}

interactive('pipeline', ({stages, batches}, figure) => {
  const steps = stages + batches - 1;
  show('stages', stages);
  show('batches', batches);
  show('steps', steps);
  show('bubble', percentage((stages - 1) / steps));
  show('busy', percentage(batches / steps));
  const rows = Array.from({length: stages}, (_, i) =>
    Array.from({length: steps}, (_, j) => j >= i && j < i + batches ? j - i : undefined));
  timeline(figure.querySelector('.infra-slots'), rows, steps, 'S');
});

interactive('decode', ({step}, figure) => {
  const cached = step === 0 ? 0 : 5 + step;
  const count = 6 + step;
  show('decode-step', step === 0 ? 'Prefill' : 'Decode ' + step);
  const tokens = Array.from({length: count + 1}, (_, i) =>
    cell(i < 6 ? 'T' + (i + 1) : 'Y' + (i - 5),
      'infra-color-' + (i < cached ? 0 : i < count ? 1 : 2)));
  figure.querySelector('.infra-tokens').replaceChildren(...tokens);
  byId('decode-info').textContent = '复用 ' + cached + ' 个位置，本轮写入 ' + (count - cached)
    + ' 个位置，缓存共 ' + count + ' 个 Token。Y' + (step + 1) + ' 将在下一轮写入。';
});

interactive('kv', ({layers, heads, dim, length, requests, bytes}) => {
  const token = 2 * layers * heads * dim * bytes;
  const request = token * length / 2 ** 30;
  show('per-token', decimal(token / 1024, 1) + ' KiB');
  show('per-request', decimal(request, 2) + ' GiB');
  show('kv-total', decimal(request * requests, 2) + ' GiB');
});

interactive('batching', ({duration}, figure) => {
  show('a-length', duration + ' 步');
  const lengths = [duration, 8, 5, 3];
  const fixed = [[], []];
  const continuous = [[], []];
  lengths.forEach((length, i) => {
    const steps = Array(length).fill(i);
    const available = continuous[0].length <= continuous[1].length ? 0 : 1;
    continuous[available].push(...steps);
    const row = fixed[i % 2];
    if (i >= 2) row.length = Math.max(lengths[0], lengths[1]);
    row.push(...steps);
  });
  const end = rows => Math.max(...rows.map(row => row.length));
  const grids = figure.querySelectorAll('.infra-slots');
  timeline(grids[0], fixed, end(fixed), '位');
  timeline(grids[1], continuous, end(fixed), '位');
  show('static-time', end(fixed) + ' 步');
  show('continuous-time', end(continuous) + ' 步');
});

interactive('serving-cost', ({price, gpus, rate}) => {
  show('hour-price', decimal(price * gpus, 2) + ' 美元');
  show('million-price', decimal(1e6 * price * gpus / (3600 * rate), 3) + ' 美元');
});

interactive('tail', ({count, probability}, figure) => {
  const fast = (1 - probability / 100) ** count;
  show('devices', count);
  show('slow-rate', probability.toFixed(1) + '%');
  show('slow', percentage(1 - fast));
  show('fast', percentage(fast));
  splitBar(figure, 1 - fast);
});

interactive('prefill', ({fresh}, figure) => {
  const compute = 1000 * 2 * 70e9 * fresh / (8 * peak * 1e12);
  const memory = 17.5 / bandwidth;
  const lower = Math.max(compute, memory);
  show('fresh', fresh + ' Token');
  show('compute', compute.toFixed(3) + ' ms');
  show('memory', memory.toFixed(3) + ' ms');
  figure.querySelectorAll('meter').forEach((meter, i) => {
    meter.max = lower;
    meter.value = i === 0 ? compute : memory;
  });
  byId('prefill-info').textContent = '当前下界为 ' + lower.toFixed(3) + ' ms，由'
    + (compute > memory ? '计算能力' : '显存带宽') + '决定。只计参数相关运算和一次权重读取。';
});
presets('prefill', 'tokens', Number);
