const cloud = Array.from({ length: 156 }, (_, index) => {
  const angle = index * Math.PI * (3 - Math.sqrt(5));
  const radius = Math.sqrt(-2 * Math.log(1 - (index + .5) / 156));
  return [radius * Math.cos(angle), radius * Math.sin(angle)];
});

const noiseMean = [-1.32, 0];
const targetX = 1.28;
const noiseScale = .39;
const mixtureScale = .23;
const separation = .88;
const integrationSteps = 100;

function move(point, direction, length) {
  return [point[0] + length * direction[0], point[1] + length * direction[1]];
}

function difference(to, from) {
  return [to[0] - from[0], to[1] - from[1]];
}

function segment(context, from, to) {
  context.beginPath();
  context.moveTo(...from);
  context.lineTo(...to);
  context.stroke();
}

function probabilityPlane(context, width, height, color) {
  const scale = Math.min((width - 22) / 5.7, (height - 30) / 3.3);
  const project = point => [width / 2 + scale * point[0], height / 2 - scale * point[1]];
  context.strokeStyle = color;
  context.lineWidth = .85;

  for (const x of [-2, -1, 0, 1, 2]) {
    segment(context, project([x, -1.58]), project([x, 1.58]));
  }
  for (const y of [-1, 0, 1]) {
    segment(context, project([-2.74, y]), project([2.74, y]));
  }
  return project;
}

function contour(context, project, map, color, dashed = false) {
  context.save();
  context.strokeStyle = color;
  context.globalAlpha = dashed ? .78 : .48;
  context.lineWidth = 1.35;
  if (dashed) context.setLineDash([5, 4]);
  context.beginPath();
  context.moveTo(...project(map([1.85, 0])));
  for (let index = 1; index <= 64; index += 1) {
    const angle = index * 2 * Math.PI / 64;
    context.lineTo(...project(map([1.85 * Math.cos(angle), 1.85 * Math.sin(angle)])));
  }
  context.closePath();
  context.stroke();
  context.restore();
}

function particles(context, project, points, color, radius = 2, opacity = .62) {
  context.save();
  context.fillStyle = color;
  context.globalAlpha = opacity;
  context.beginPath();
  for (const point of points) {
    const [x, y] = project(point);
    context.moveTo(x + radius, y);
    context.arc(x, y, radius, 0, 2 * Math.PI);
  }
  context.fill();
  context.restore();
}

function label(context, text, point, dx, dy, color, paper) {
  context.save();
  context.textBaseline = 'middle';
  context.textAlign = 'center';
  context.fillStyle = color;
  context.strokeStyle = paper;
  context.lineWidth = 3.5;
  context.lineJoin = 'round';
  context.strokeText(text, point[0] + dx, point[1] + dy);
  context.fillText(text, point[0] + dx, point[1] + dy);
  context.restore();
}

function arrow(context, from, to, color, dashed = false) {
  const [dx, dy] = difference(to, from);
  const length = Math.hypot(dx, dy);
  if (length < 2) return;

  const size = Math.min(7, length * .36);
  const head = [to[0] - size * dx / length, to[1] - size * dy / length];
  const side = [-size * dy / length / 2, size * dx / length / 2];
  context.save();
  context.lineWidth = dashed ? 1.7 : 2;
  context.strokeStyle = color;
  context.fillStyle = color;
  if (dashed) context.setLineDash([5, 4]);
  segment(context, from, head);
  context.beginPath();
  context.moveTo(...to);
  context.lineTo(...move(head, side, 1));
  context.lineTo(...move(head, side, -1));
  context.closePath();
  context.fill();
  context.restore();
}

const warpAngle = .58;
const cos = Math.cos(warpAngle);
const sin = Math.sin(warpAngle);
const otMean = [1.29, .08];
const otInitial = point => move([-1.30, -.1], point, .32);

function otTarget([x, y]) {
  const along = 1.6 * (cos * x + sin * y);
  const across = .53 * (-sin * x + cos * y);
  return move(otMean, [cos * along - sin * across, sin * along + cos * across], .32);
}

function drawCouplings(context, project, time, colors) {
  const positions = cloud.map(point => {
    const start = otInitial(point);
    return move(start, difference(otTarget(point), start), time);
  });
  const selected = 114;
  const start = otInitial(cloud[selected]);
  const end = otTarget(cloud[selected]);
  contour(context, project, otInitial, colors.ink);
  contour(context, project, otTarget, colors.teal, true);
  arrow(context, project(start), project(end), colors.ink, true);
  particles(context, project, positions, colors.blue);
  particles(context, project, [start], colors.ink, 3.1, 1);
  particles(context, project, [end], colors.teal, 3.1, 1);
  particles(context, project, [positions[selected]], colors.blue, 4.6, 1);
  label(context, 'x₀', project(start), 0, -13, colors.ink, colors.paper);
  label(context, 'T(x₀)', project(end), 0, -13, colors.teal, colors.paper);
  if (time > .1 && time < .9) label(context, 'xₜ', project(positions[selected]), 0, 14, colors.blue, colors.paper);
}

function marginalVelocity(point, time) {
  const leftWeight = 1 - time;
  const variance = (leftWeight * noiseScale) ** 2 + (time * mixtureScale) ** 2;
  const posteriorTargetY = separation * Math.tanh(time * separation * point[1] / variance);
  const slope = (time * mixtureScale ** 2 - leftWeight * noiseScale ** 2) / variance;
  const meanX = leftWeight * noiseMean[0] + time * targetX;
  return [
    targetX - noiseMean[0] + slope * (point[0] - meanX),
    posteriorTargetY + slope * (point[1] - time * posteriorTargetY)
  ];
}

const matchingFrames = [cloud.map(point => move(noiseMean, point, noiseScale))];
for (let index = 0; index < integrationSteps; index += 1) {
  const time = index / integrationSteps;
  const step = 1 / integrationSteps;
  const points = matchingFrames[index].map(point => {
    const middle = move(point, marginalVelocity(point, time), step / 2);
    return move(point, marginalVelocity(middle, time + step / 2), step);
  });
  matchingFrames.push(points);
}

function drawMatching(context, project, time, colors) {
  const frame = matchingFrames[Math.round(time * integrationSteps)];
  contour(context, project, point => move(noiseMean, point, noiseScale), colors.ink);
  for (const height of [-separation, separation]) {
    contour(context, project, point => move([targetX, height], point, mixtureScale), colors.teal, true);
  }
  particles(context, project, frame, colors.blue);
  for (const index of [39, 72, 110, 132]) {
    const position = frame[index];
    const tip = move(position, marginalVelocity(position, time), .18);
    arrow(context, project(position), project(tip), colors.teal);
    if (index === 110) {
      particles(context, project, [position], colors.blue, 4, 1);
      label(context, 'vₜ(xₜ)', project(tip), 0, -13, colors.teal, colors.paper);
    }
  }
}

const sourceCenter = [-1.1, -.5];
const displacement = [2, 1];
const flowTerm = [1.4 * 9 / 10, 0];
const potentialTerm = difference(displacement, flowTerm);
const flowCenter = move(sourceCenter, flowTerm, 1);
const targetCenter = move(flowCenter, potentialTerm, 1);

function drawCompensation(context, project, time, colors) {
  const center = move(sourceCenter, displacement, time);
  contour(context, project, point => move(sourceCenter, point, .31), colors.ink);
  contour(context, project, point => move(targetCenter, point, .31), colors.teal, true);
  particles(context, project, cloud.map(point => move(center, point, .31)), colors.sum, 2, .48);

  const source = project(sourceCenter);
  const intermediate = project(flowCenter);
  const target = project(targetCenter);
  arrow(context, source, target, colors.sum, true);
  arrow(context, source, intermediate, colors.blue);
  arrow(context, intermediate, target, colors.teal);
  particles(context, project, [center], colors.sum, 4.2, 1);
  label(context, '0.9b', project(move(sourceCenter, flowTerm, .55)), 0, 15, colors.blue, colors.paper);
  label(context, '∇h/10', project(move(flowCenter, potentialTerm, .52)), 15, 13, colors.teal, colors.paper);
  label(context, 'g', project(move(sourceCenter, displacement, .56)), -11, -12, colors.sum, colors.paper);
}

const drawByFigure = {
  coupling: drawCouplings,
  matching: drawMatching,
  compensation: drawCompensation
};
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

function prepareCanvas(figure, canvas, context) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width === 0 || height === 0) return null;
  const pixels = window.devicePixelRatio;
  const backingWidth = Math.round(width * pixels);
  const backingHeight = Math.round(height * pixels);
  if (canvas.width !== backingWidth) canvas.width = backingWidth;
  if (canvas.height !== backingHeight) canvas.height = backingHeight;

  context.setTransform(pixels, 0, 0, pixels, 0, 0);
  context.clearRect(0, 0, width, height);
  context.font = '12px Roboto, system-ui, sans-serif';
  const styles = getComputedStyle(figure);
  const colors = {
    blue: styles.getPropertyValue('--plot-blue').trim(),
    teal: styles.getPropertyValue('--plot-teal').trim(),
    grid: styles.getPropertyValue('--plot-grid').trim(),
    ink: styles.getPropertyValue('--plot-ink').trim(),
    sum: styles.getPropertyValue('--plot-sum').trim(),
    paper: styles.getPropertyValue('--global-bg-color').trim()
  };
  return { width, height, colors };
}

for (const figure of document.querySelectorAll('[data-distillation-figure]')) {
  const draw = drawByFigure[figure.dataset.distillationFigure];
  const canvas = figure.querySelector('canvas');
  const context = canvas.getContext('2d');
  if (!context) throw new Error('当前浏览器无法绘制这张图。');

  const slider = figure.querySelector('input[type="range"]');
  const play = figure.querySelector('button');
  const playText = play.textContent;
  const current = figure.querySelector('.distillation-current');
  let frame = null;

  function render() {
    const surface = prepareCanvas(figure, canvas, context);
    if (!surface) return;
    const { width, height, colors } = surface;
    const time = Number(slider.value);
    const project = probabilityPlane(context, width, height, colors.grid);
    draw(context, project, time, colors);
    current.value = time.toFixed(2);
  }

  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = playText;
  }

  function startPlayback() {
    if (Number(slider.value) >= 1) slider.value = '0';
    const start = Number(slider.value);
    let startTime;
    play.textContent = '暂停';
    render();

    function advance(timestamp) {
      if (startTime === undefined) startTime = timestamp;
      const time = Math.min(1, start + (timestamp - startTime) / 5100);
      const previousValue = slider.value;
      slider.value = String(time);
      if (previousValue !== slider.value) render();
      if (time === 1) pause();
      else frame = requestAnimationFrame(advance);
    }

    frame = requestAnimationFrame(advance);
  }

  const firstView = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.intersectionRatio >= .48)) {
      firstView.disconnect();
      if (!reducedMotion.matches) startPlayback();
    }
  }, { threshold: .48 });
  if (!reducedMotion.matches) firstView.observe(figure);

  play.addEventListener('click', () => {
    firstView.disconnect();
    if (frame !== null) pause();
    else startPlayback();
  });
  slider.addEventListener('input', () => {
    firstView.disconnect();
    pause();
    render();
  });
  reducedMotion.addEventListener('change', event => {
    if (event.matches) pause();
  });
  new ResizeObserver(render).observe(canvas);
  new MutationObserver(render).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme']
  });
  document.fonts.ready.then(render);
}
