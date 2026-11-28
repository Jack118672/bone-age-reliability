import { createExperiment, runExperiment, exportSummary } from './demo-math.mjs';

const $ = selector => document.querySelector(selector);
const targets = [.80, .90, .95];
const sizes = [12, 40, 100, 300, 600, 1000];
const experiment = createExperiment(29);
let result;
let activeMethod = 'pooled';
const percent = value => value === null ? 'Unavailable' : (100 * value).toFixed(1) + '%';
const points = value => value === null ? 'Unavailable' : (100 * value).toFixed(1) + ' pp';
const width = value => Number.isFinite(value) ? value.toFixed(1) + ' mo' : 'Infinite';
const names = { pooled: 'Pooled calibration', groupwise: 'Within each group' };

function drawPlot() {
  if (!result) return;
  const svg = $('#interval-plot');
  const measured = Math.round(svg.parentElement.getBoundingClientRect().width);
  const w = Math.max(220, measured);
  const h = 335, left = 29, right = w - 16, top = 25;
  const x = value => left + Math.min(240, Math.max(0, value)) / 240 * (right - left);
  const rows = result.methods[activeMethod].rows.slice(0, 10);
  const tickValues = w < 420 ? [0, 80, 160, 240] : [0, 40, 80, 120, 160, 200, 240];
  let html = '<title>Ten synthetic prediction intervals</title><desc>Circles are predictions and diamonds are reference values. Colors and row labels identify hypothetical groups A and B. All values are invented. The axis displays zero to 240 synthetic months.</desc>';
  tickValues.forEach(value => {
    html += '<line x1="' + x(value) + '" x2="' + x(value) + '" y1="12" y2="279" stroke="#dbe6e1" stroke-width="1"/>';
    html += '<text x="' + x(value) + '" y="307" text-anchor="middle" font-size="14" fill="#526b6d">' + value + '</text>';
  });
  rows.forEach((row, index) => {
    const y = top + index * 26, color = row.group === 'A' ? '#176459' : '#bd573e';
    const lo = x(row.lower), hi = x(row.upper), pred = x(row.prediction), ref = x(row.reference);
    html += '<text x="7" y="' + (y + 5) + '" font-size="14" font-weight="600" fill="' + color + '">' + row.group + '</text>';
    html += '<line x1="' + lo + '" x2="' + hi + '" y1="' + y + '" y2="' + y + '" stroke="' + color + '" stroke-width="8" stroke-opacity=".16" stroke-linecap="round"/>';
    html += '<line x1="' + lo + '" x2="' + hi + '" y1="' + y + '" y2="' + y + '" stroke="' + color + '" stroke-width="2"' + (Number.isFinite(row.radius) ? '' : ' stroke-dasharray="4 4"') + '/>';
    if (Number.isFinite(row.radius)) {
      html += '<path d="M' + lo + ' ' + (y - 5) + 'v10M' + hi + ' ' + (y - 5) + 'v10" fill="none" stroke="' + color + '" stroke-width="1.5"/>';
    } else {
      html += '<text x="' + (right + 9) + '" y="' + (y + 5) + '" font-size="16" text-anchor="middle" fill="' + color + '">∞</text>';
    }
    html += '<circle cx="' + pred + '" cy="' + y + '" r="4.5" fill="white" stroke="' + color + '" stroke-width="2"/>';
    html += '<path d="M' + ref + ' ' + (y - 5) + 'l4 5-4 5-4-5z" fill="#10272d"/>';
  });
  html += '<line x1="' + left + '" x2="' + right + '" y1="286" y2="286" stroke="#8da59b"/>';
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  svg.innerHTML = html;
}

function update() {
  const target = targets[Number($('#target').value)];
  const n = sizes[Number($('#sample-size').value)];
  activeMethod = $('input[name="method"]:checked').value;
  result = runExperiment(experiment, n, target);
  const selected = result.methods[activeMethod];
  const metric = selected.summary;
  $('#target-value').textContent = Math.round(target * 100) + '%';
  $('#sample-value').textContent = n.toLocaleString();
  $('#target').setAttribute('aria-valuetext', Math.round(target * 100) + ' percent');
  $('#sample-size').setAttribute('aria-valuetext', n + ' calibration examples');
  $('#calibration-counts').textContent = 'This sample: ' + selected.model.groups.A.n + ' in group A; ' + selected.model.groups.B.n + ' in group B.';
  $('#method-title').textContent = names[activeMethod];
  $('#metric-deviation').innerHTML = (100 * metric.maxDeviation).toFixed(1) + '<span class="unit">pp</span>';
  $('#metric-coverage').innerHTML = (100 * metric.coverage).toFixed(1) + '<span class="unit">%</span>';
  $('#metric-width').innerHTML = Number.isFinite(metric.width) ? metric.width.toFixed(1) + '<span class="unit">mo</span>' : 'Infinite';
  $('#metric-width').classList.toggle('is-infinite', !Number.isFinite(metric.width));
  const quantiles = activeMethod === 'pooled' ? [selected.model.all] : [selected.model.groups.A, selected.model.groups.B];
  const infinite = quantiles.some(q => !Number.isFinite(q.radius));
  $('#radius-status').textContent = infinite ? 'Unbounded interval' : 'Finite interval radii';
  $('#radius-status').classList.toggle('is-infinite', infinite);
  const note = $('#finite-note');
  note.classList.toggle('is-infinite', infinite);
  if (activeMethod === 'pooled') {
    const q = selected.model.all;
    note.textContent = infinite
      ? 'Rank ' + q.rank + ' exceeds the ' + q.n + ' available calibration errors. The finite-sample rule returns an infinite radius. Wide coverage here does not mean a useful prediction.'
      : 'Pooled radius: ' + q.radius.toFixed(1) + ' synthetic months. It is error number ' + q.rank + ' out of ' + q.n + ' sorted calibration errors. pp means percentage points.';
  } else {
    const descriptions = ['A', 'B'].map(group => {
      const q = selected.model.groups[group];
      return 'Group ' + group + ': ' + (Number.isFinite(q.radius) ? q.radius.toFixed(1) + ' months' : 'infinite radius') + ' (rank ' + q.rank + ', n = ' + q.n + ')';
    });
    note.textContent = descriptions.join('. ') + '. ' + (infinite ? 'At least one group has too few calibration errors for a finite radius.' : 'Each group uses its own calibration errors. pp means percentage points.');
  }
  $('#comparison-body').innerHTML = ['pooled', 'groupwise'].map(method => {
    const s = result.methods[method].summary;
    return '<tr class="' + (method === activeMethod ? 'is-selected' : '') + '"><th scope="row">' + names[method] + (method === activeMethod ? '<span class="current-label">shown above</span>' : '') + '</th><td>' + percent(s.groups.A.coverage) + '</td><td>' + percent(s.groups.B.coverage) + '</td><td class="primary-cell">' + points(s.maxDeviation) + '</td><td>' + width(s.width) + '</td></tr>';
  }).join('');
  const delta = result.pairedDeviationDifference * 100;
  const signed = (delta < 0 ? '−' : delta > 0 ? '+' : '') + Math.abs(delta).toFixed(1);
  $('#paired-interpretation').textContent = 'Paired difference in worst group deviation: ' + signed + ' percentage points (within-group minus pooled). A negative value means closer agreement with the nominal target in the worst group. These are synthetic results.';
  $('#gap-note').textContent = 'Secondary between-group coverage gaps: pooled ' + points(result.methods.pooled.summary.betweenGroupGap) + '; within-group ' + points(result.methods.groupwise.summary.betweenGroupGap) + '. Check interval width alongside coverage.';
  if (!$('#json-fallback').hidden) {
    $('#summary-json').value = exportSummary(result);
    setExportStatus('The displayed synthetic JSON now matches the current settings. Select the text to copy it.');
  }
  $('#lab-results').setAttribute('aria-busy', 'false');
  drawPlot();
}

function setExportStatus(message) {
  const status = $('#export-status');
  status.hidden = false;
  status.textContent = message;
}

$('#target').addEventListener('input', update);
$('#sample-size').addEventListener('input', update);
document.querySelectorAll('input[name="method"]').forEach(input => input.addEventListener('change', update));
$('#reset-demo').addEventListener('click', () => {
  $('#target').value = 1;
  $('#sample-size').value = 3;
  $('input[name="method"][value="pooled"]').checked = true;
  update();
});
$('#download-demo').addEventListener('click', () => {
  const blob = new Blob([exportSummary(result)], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'bone-age-synthetic-demo-summary.json';
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setExportStatus('Synthetic JSON download prepared. If your browser does not save it, choose Copy summary JSON.');
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$('#copy-summary').addEventListener('click', async () => {
  const value = exportSummary(result);
  const button = $('#copy-summary');
  const field = $('#summary-json');
  $('#json-fallback').hidden = false;
  field.value = value;
  button.setAttribute('aria-expanded', 'true');
  field.focus();
  field.select();
  button.textContent = 'Preparing copy…';
  setExportStatus('Preparing clipboard copy. The exact synthetic JSON is selected below and can also be copied manually.');
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(value);
    $('#json-fallback').hidden = true;
    button.setAttribute('aria-expanded', 'false');
    button.focus({ preventScroll: true });
    button.textContent = 'Copied JSON';
    setExportStatus('Synthetic summary JSON copied to clipboard.');
  } catch {
    $('#json-fallback').hidden = false;
    button.setAttribute('aria-expanded', 'true');
    field.focus();
    field.select();
    button.textContent = 'JSON shown below';
    setExportStatus('Clipboard access is unavailable. The exact synthetic summary is displayed and selected below for manual copying.');
  }
  setTimeout(() => { button.textContent = 'Copy summary JSON'; }, 2400);
});
document.querySelectorAll('[data-copy]').forEach(button => button.addEventListener('click', async () => {
  const value = document.getElementById(button.dataset.copy).textContent.trim();
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(value);
    button.textContent = 'Copied';
    $('#copy-status').textContent = 'Setup commands copied to clipboard.';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById(button.dataset.copy));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = 'Select and copy';
    $('#copy-status').textContent = 'Clipboard access is unavailable. The commands are selected; use your browser copy command.';
  }
  setTimeout(() => { button.textContent = 'Copy commands'; }, 2400);
}));
if ('ResizeObserver' in window) new ResizeObserver(drawPlot).observe($('.interval-chart'));
else window.addEventListener('resize', drawPlot);
update();
