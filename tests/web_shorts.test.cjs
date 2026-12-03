const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const {settingsFrom,batchLabel,busy} = require('../apps/web/static/shorts.js');
const ui = require('../apps/web/static/ui.js');

test('batch settings retain only included shot overrides and contain no generation fields',()=>{
  const values={player_names:'  Judd Trump  ',preset:'classic',video_zoom:'1.25',video_y:'.5',title_y:'120',name_size:'92',shot_size:'72',line_spacing:'16',background:'#000000',name_color:'#FFD700',shot_color:'#FFFFFF'};
  const settings=settingsFrom(values,{1:' Mark Allen ',2:'Excluded',3:' '},[{shot_id:1},{shot_id:3}]);
  assert.equal(settings.player_names,'Judd Trump');
  assert.deepEqual(settings.shot_names,{1:'Mark Allen'});
  assert.equal(settings.video_zoom,1.25);
  assert.equal(settings.title_y,120);
  assert.equal(Object.hasOwn(settings,'voiceover'),false);
  assert.equal(Object.hasOwn(settings,'description'),false);
});

test('active batches block duplicates and stopped batches offer resume',()=>{
  assert.equal(batchLabel(null),'Create Shorts');
  assert.equal(batchLabel({status:'failed'}),'Resume Shorts');
  assert.equal(batchLabel({status:'interrupted'}),'Resume Shorts');
  assert.equal(busy({status:'queued'}),true);
  assert.equal(busy({status:'rendering'}),true);
  assert.equal(busy({status:'completed'}),false);
});

test('Best Shots can inspect a match with no included shots and stays separate from rendering', async () => {
  class Element {
    nodes = new Map();
    listeners = new Map();
    classList = {add() {}, toggle() {}};
    setAttribute() {}
    showModal() { this.open = true; }
    querySelector(selector) {
      if (!this.nodes.has(selector)) this.nodes.set(selector, new Element());
      return this.nodes.get(selector);
    }
    addEventListener(name, listener) { this.listeners.set(name, listener); }
  }
  const dialog = new Element();
  const document = {createElement: () => dialog, body: {appendChild() {}}};
  const window = {document, snookerUI: ui};
  const replies = [
    {ok: false, detail: 'Include at least one live shot in the editor first'},
    {ok: true, shots: [{shot_id: 120, cue_strike: 5060.04, reasons: ['Thin safety <brown>']}], analyzed_shots: 167},
    {ok: true, shots: [], analyzed_shots: 167},
  ];
  const requests = [];
  runInNewContext(readFileSync(require.resolve('../apps/web/static/shorts.js'), 'utf8'), {
    document, window, AbortController,
    fetch(url, options) {
      requests.push([url, options?.method]);
      const reply = replies.shift();
      return {ok: reply.ok, json: async () => reply};
    },
  });
  await window.snookerShorts.open('match/one');
  const button = dialog.querySelector('#shorts-find-best');
  const best = dialog.querySelector('#shorts-best-list');
  const status = dialog.querySelector('#shorts-best-status');
  const detection = button.listeners.get('click')();
  assert.equal(button.disabled, true);
  assert.match(status.textContent, /Analyzing shots/);
  await detection;
  assert.equal(button.disabled, false);
  assert.equal(best.hidden, false);
  assert.match(best.innerHTML, /Shot 120.*1:24:20.*Thin safety &lt;brown&gt;/);
  assert.equal(status.textContent, '167 shots checked');
  assert.equal(dialog.querySelector('#shorts-settings').disabled, true);
  await button.listeners.get('click')();
  assert.equal(best.hidden, true);
  assert.equal(status.textContent, 'No shots met the highlight threshold.');
  assert.deepEqual(requests, [
    ['/api/jobs/match%2Fone/shorts', undefined],
    ['/api/jobs/match%2Fone/shorts/best-shots?limit=5', undefined],
    ['/api/jobs/match%2Fone/shorts/best-shots?limit=5', undefined],
  ]);
});
