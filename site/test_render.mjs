// Exercise the built page and its load-error state without a browser or new dependency.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const code = await readFile(new URL('./poster.js', import.meta.url), 'utf8');
const data = JSON.parse(await readFile(new URL('./dist/project-data.json', import.meta.url), 'utf8'));
const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
async function render(payload, failure=false, phone=false, pageWidth=0) {
  const elements = new Map();
  const document = {
    querySelector(selector) {
      if (!elements.has(selector)) elements.set(selector, {
        innerHTML:'', events:{}, attributes:{}, hidden:true,
        addEventListener(name, callback){this.events[name]=callback;},
        setAttribute(name, value){this.attributes[name]=value;}, focus(){},
        // The diagram region reports the page width; the canvas reports the size the markup gave it.
        clientWidth: selector === '.graph-scroll' ? pageWidth : undefined,
        get style() {
          if (!this._style) {
            const size = /graph-canvas" style="width:(\d+)px;height:(\d+)px"/.exec(elements.get('#poster')?.innerHTML ?? '');
            this._style = selector === '.graph-canvas' && size ? {width:`${size[1]}px`, height:`${size[2]}px`} : {};
          }
          return this._style;
        },
      });
      return elements.get(selector);
    },
    querySelectorAll() { return []; },
  };
  const matchMedia = () => ({matches:phone, addEventListener(){}});
  await new AsyncFunction('document','matchMedia','fetch','setInterval',code)(
    document, matchMedia, async () => ({ok:!failure, status:failure?503:200, json:async()=>payload}), () => {});
  return {html:elements.get('#poster').innerHTML, elements};
}
const {html, elements} = await render(data);
assert.ok(!html.includes('could not load'), 'Valid built registry must render');

// The page holds five sections and nothing that the presentation standard removed.
for (const id of ['latest', 'roadmap', 'system', 'robot', 'terms']) assert.ok(html.includes(`id="${id}"`), `Missing section ${id}`);
for (const removed of ['id="findings"', 'id="recordings"', 'id="notebook"', 'Change history', 'Earlier work',
  'class="eyebrow"', 'diagram-note', 'class="subtle"', 'status-pill', 'major-stage', '<small', '<details']) {
  assert.ok(!html.includes(removed), `Removed content returned: ${removed}`);
}
// The stylesheet keeps the page free of cards: no shadows, side tabs, pill badges or grey panels.
const css = await readFile(new URL('./poster.css', import.meta.url), 'utf8');
for (const card of [/box-shadow/, /border-left\s*:/, /border-radius\s*:\s*999px/, /--panel/, /linear-gradient/]) {
  assert.ok(!card.test(css), `Card style returned in poster.css: ${card}`);
}
// Laptop widths: the diagram scales to the page width and clips both axes; the full width leaves it unscaled.
{
  const {elements: laptop} = await render(data, false, false, 900);
  const canvas = laptop.get('.graph-canvas').style, scroll = laptop.get('.graph-scroll').style;
  const width = parseFloat(canvas.width), height = parseFloat(canvas.height);
  assert.ok(width > 900, `The wide canvas (${width}px) must exceed the 900px test page`);
  assert.equal(canvas.transform, `scale(${900 / width})`);
  assert.equal(scroll.overflow, 'hidden');
  assert.equal(scroll.height, `${Math.ceil(height * 900 / width)}px`);
  const {elements: wide} = await render(data, false, false, 1400);
  assert.equal(wide.get('.graph-canvas').style.transform, '');
  assert.equal(wide.get('.graph-scroll').style.overflow, '');
}
const words = html.replace(/<svg[\s\S]*?<\/svg>/g, ' ').replace(/<[^>]+>/g, ' ').split(/\s+/).filter(Boolean).length;
assert.ok(words <= 650, `The page shows ${words} words; keep it short (docs/PROJECT_SITE.md)`);

// Latest progress: number, text and every video with its caption, all expanded.
const latest = data.latest;
assert.ok(html.includes(`${latest.metric.value}<span> / ${latest.metric.total}</span>`));
assert.ok(html.includes(latest.title) && html.includes(latest.next));
for (const id of latest.media_ids) {
  const item = data.media.find((m) => m.id === id);
  assert.ok(html.includes(`src="${item.url}"`), `Latest video ${id} must render`);
  assert.ok(html.includes(`<figcaption>${item.caption}</figcaption>`), `Latest video ${id} needs its caption`);
}

// Roadmap: each step, one current step, each accomplishment.
for (const step of data.roadmap) assert.ok(html.includes(`id="step-${step.id}"`) && html.includes(step.title));
assert.equal((html.match(/We are here/g) || []).length, 1, 'Exactly one current step');
for (const item of data.accomplishments) assert.ok(html.includes(item.text));

// System diagram: each box selects, shows its sentence, source and connections in text, and lights its arrows.
const title = (id) => data.nodes.find((n) => n.id === id).title;
for (const node of data.nodes) {
  elements.get('#graph').events.click({target:{closest:()=>({dataset:{node:node.id}})}});
  const panel = elements.get('#detail').innerHTML;
  assert.ok(panel.includes(node.text) && panel.includes(node.source_url));
  for (const [a,b] of data.edges) {
    if (b === node.id) assert.ok(panel.split('Needed by:')[0].includes(title(a)), `${node.id} must name its input ${a}`);
    if (a === node.id) assert.ok(panel.split('Needed by:')[1].includes(title(b)), `${node.id} must name its output ${b}`);
  }
  assert.ok(elements.get('#graph').innerHTML.includes(`data-node="${node.id}" aria-pressed="true"`));
  for (const [a,b] of data.edges.filter(([a,b])=>a===node.id||b===node.id)) {
    assert.ok(elements.get('#graph').innerHTML.includes(`class="edge active" data-edge="${a}:${b}"`));
  }
}

// On a phone the diagram turns on its side and fits a 390-pixel screen without scrolling.
const {html:phone} = await render(data, false, true);
const canvas = phone.match(/graph-canvas" style="width:(\d+)px/);
assert.ok(canvas && Number(canvas[1]) <= 358, `Phone diagram is ${canvas?.[1]} px wide`);
for (const node of data.nodes) assert.ok(phone.includes(`data-node="${node.id}"`));

const diagramTitles = [
  'Scan the area', 'Locate the robot', 'Find a route', 'Follow the route',
  'Measure body motion', 'Prepare motion readings', 'Control the legs', 'Send motor commands', 'Move the joints',
];
const diagramConnections = [
  ['Scan the area', 'Locate the robot'], ['Locate the robot', 'Find a route'],
  ['Find a route', 'Follow the route'], ['Locate the robot', 'Follow the route'],
  ['Follow the route', 'Control the legs'], ['Measure body motion', 'Prepare motion readings'],
  ['Prepare motion readings', 'Control the legs'], ['Control the legs', 'Send motor commands'],
  ['Send motor commands', 'Control the legs'],
  ['Send motor commands', 'Move the joints'], ['Move the joints', 'Send motor commands'],
];
function checkDiagram(markup, titles, connections, layout) {
  const boxes = new Map([...markup.matchAll(/<button\b[^>]*\sdata-node="([^"]+)"[^>]*>([\s\S]*?)<\/button>/g)]
    .map(([, id, label]) => [id, label.replace(/<[^>]*>/g, '').trim()]));
  assert.deepEqual([...boxes.values()].sort(), [...titles].sort(), `${layout} diagram titles`);
  const markers = new Set([...markup.matchAll(/<marker\b((?:[^>"']|"[^"]*"|'[^']*')*)>/g)]
    .map(([, attrs]) => [...attrs.matchAll(/([\w:-]+)\s*=\s*(["'])(.*?)\2/g)].find(([, name]) => name === 'id')?.[3]));
  const paths = markup.matchAll(/<path\b([^>]*\sdata-edge="([^":]+):([^"]+)"[^>]*)>/g);
  const pairs = [...paths].map(([, attrs, from, to]) => {
    const marker = attrs.match(/\smarker-end\s*=\s*(["'])url\(#([^)'"]+)\)\1/)?.[2];
    assert.ok(marker && markers.has(marker), `${layout} connection needs a defined arrowhead marker`);
    return [boxes.get(from), boxes.get(to)];
  });
  assert.deepEqual(pairs.sort(), [...connections].sort(), `${layout} diagram directed connections`);
}
checkDiagram(html, diagramTitles, diagramConnections, 'Laptop');
checkDiagram(phone, diagramTitles, diagramConnections, 'Phone');
const selectedNode = data.nodes.find(node => node.title === 'Control the legs');
for (let seed = 1; seed <= 20; seed++) {
  let state = seed;
  const next = () => (state = (Math.imul(1664525, state) + 1013904223) >>> 0);
  const cells = Array.from({length: 12}, (_, i) => i);
  const nodes = Array.from({length: 2 + next() % 7}, (_, i) => {
    const [cell] = cells.splice(next() % cells.length, 1);
    return {...selectedNode, id: i ? `generated-${seed}-${i}` : selectedNode.id,
      title: `Seed ${seed} node ${i}`, column: cell % 4, row: Math.floor(cell / 4)};
  });
  const links = nodes.flatMap((from, i) => nodes.flatMap((to, j) =>
    i !== j && (i + j === 1 || next() % 3 === 0) ? [[from, to]] : []));
  const titles = nodes.map(node => node.title), connections = links.map(pair => pair.map(node => node.title));
  const payload = {...data, nodes, edges: links.map(pair => pair.map(node => node.id))};
  for (const narrow of [false, true]) {
    checkDiagram((await render(payload, false, narrow)).html, titles, connections, `Seed ${seed} ${narrow ? 'phone' : 'laptop'}`);
  }
}

// Robot and terms.
const cad = data.media.find((m) => m.id === data.robot.media_id);
assert.ok(html.includes(`src="${cad.url}"`) && html.includes(data.robot.caption));
for (const term of data.glossary) assert.ok(html.includes(`<dt>${term.term}</dt>`));

assert.ok(!/(?:href|src|poster)="(?:undefined|null)"|>undefined</.test(html), 'No missing field may become a link or displayed value');
const unsafe = structuredClone(data);
unsafe.latest.title = '<script>bad()</script>';
const {html:escaped} = await render(unsafe);
assert.ok(escaped.includes('&lt;script&gt;bad()&lt;/script&gt;'));
assert.ok(!escaped.includes('<script>bad()</script>'));
assert.ok((await render(data,true)).html.includes('could not load'));
console.log(`Five sections, ${words} words, videos, roadmap, system diagram, escaping and load-error state verified`);
