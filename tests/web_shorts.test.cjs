const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const {settingsFrom,batchLabel,busy} = require('../apps/web/static/shorts.js');
const ui = require('../apps/web/static/ui.js');

const values = {player_names:'  Judd Trump  ',preset:'classic',video_zoom:'1.25',video_y:'.5',title_y:'120',name_size:'92',shot_size:'72',line_spacing:'16',background:'#000000',name_color:'#FFD700',shot_color:'#FFFFFF'};

test('batch settings retain only included shot overrides and contain no generation fields',()=>{
  const settings=settingsFrom(values,{1:' Mark Allen ',2:'Excluded',3:' '},[{shot_id:1},{shot_id:3}]);
  assert.equal(settings.player_names,'Judd Trump');
  assert.deepEqual(settings.shot_names,{1:'Mark Allen'});
  assert.equal(settings.video_zoom,1.25);
  assert.equal(settings.title_y,120);
  assert.equal(Object.hasOwn(settings,'voiceover'),false);
  assert.equal(Object.hasOwn(settings,'description'),false);
});

test('overlay fields preserve the default footer and explicit blank', () => {
  const defaults = settingsFrom(values, {}, []);
  assert.equal(defaults.top_text, '');
  assert.equal(defaults.bottom_text, 'Snooker 2026');
  const overrides = settingsFrom({...values, top_text:'  Match point  ', bottom_text:' '}, {}, []);
  assert.equal(overrides.top_text, 'Match point');
  assert.equal(overrides.bottom_text, '');
});

test('active batches block duplicates and stopped batches offer resume',()=>{
  assert.equal(batchLabel(null),'Create Shorts');
  assert.equal(batchLabel({status:'failed'}),'Resume Shorts');
  assert.equal(batchLabel({status:'interrupted'}),'Resume Shorts');
  assert.equal(busy({status:'queued'}),true);
  assert.equal(busy({status:'rendering'}),true);
  assert.equal(busy({status:'completed'}),false);
});

function dialogHarness(fetch) {
  class Element {
    nodes = new Map();
    listeners = new Map();
    classList = {add() {}, toggle() {}};
    value = '';
    paused = true;
    play() { this.paused = false; return Promise.resolve(); }
    pause() { this.paused = true; }
    load() {}
    setAttribute() {}
    removeAttribute(name) { delete this[name]; }
    scrollIntoView() {}
    showModal() { this.open = true; }
    querySelectorAll() { return []; }
    querySelector(selector) {
      if (!this.nodes.has(selector)) this.nodes.set(selector, new Element());
      return this.nodes.get(selector);
    }
    addEventListener(name, listener) { this.listeners.set(name, listener); }
  }
  const dialog = new Element();
  const document = {createElement: () => dialog, body: {appendChild() {}}};
  const window = {document, snookerUI: ui};
  let publishedImages = 0;
  runInNewContext(readFileSync(require.resolve('../apps/web/static/shorts.js'), 'utf8'), {
    document, window, AbortController, fetch,
    setTimeout() {}, clearTimeout() {},
    URL: {createObjectURL() { publishedImages++; return 'mock-image'; }},
  });
  return {window, dialog, publishedImages: () => publishedImages};
}

test('Best Shots plays the bounded source even when there are no included shots', async () => {
  const replies = [
    {ok: false, detail: 'Include at least one live shot in the editor first'},
    {ok: true, shots: [{
      shot_id: 120, cue_strike: 5060.04, clip_start: 5058, clip_end: 5063,
      preview_start: 5058, preview_end: 5070, reasons: ['Thin safety <brown>'],
    }], analyzed_shots: 167},
    {ok: true, shots: [], analyzed_shots: 167},
  ];
  const requests = [];
  const {window, dialog} = dialogHarness((url, options) => {
    requests.push([url, options?.method]);
    const reply = replies.shift();
    return {ok: reply.ok, json: async () => reply};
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
  best.listeners.get('click')({target:{closest: () => ({dataset:{bestPlay:'120'}})}});
  const video = dialog.querySelector('#shorts-preview-video');
  assert.equal(video.src, '/api/jobs/match%2Fone/video#t=5058,5070');
  assert.equal(video.currentTime, 5058);
  assert.equal(video.paused, false);
  video.currentTime = 5070.12;
  video.listeners.get('timeupdate')();
  assert.equal(video.currentTime, 5070);
  assert.equal(video.paused, true);
  video.listeners.get('play')();
  assert.equal(video.currentTime, 5058);
  await button.listeners.get('click')();
  assert.equal(best.hidden, true);
  assert.equal(status.textContent, 'No shots met the highlight threshold.');
  assert.deepEqual(requests, [
    ['/api/jobs/match%2Fone/shorts', undefined],
    ['/api/jobs/match%2Fone/shorts/best-shots?limit=5', undefined],
    ['/api/jobs/match%2Fone/shorts/best-shots?limit=5', undefined],
  ]);
  dialog.listeners.get('close')();
  assert.equal(video.hidden, true);
  assert.equal(video.paused, true);
  assert.equal(video.src, undefined);
});

test('rendered playback ignores stale stills and unrendered shots play the source', async () => {
  let finishLayout;
  const pending = new Promise((resolve) => { finishLayout = resolve; });
  const requests = [];
  const {window, dialog, publishedImages} = dialogHarness((url, options) => {
    requests.push({url, options});
    if (url.endsWith('/preview')) return pending;
    return {ok:true, json: async () => ({
      presets:{classic:{label:'Classic'}}, defaults:{...values, bottom_text:'Snooker 2026'},
      shots:[{shot_id:1, start:15, end:20}, {shot_id:2, start:80, end:87}],
      batch:{
        batch_id:'batch', status:'rendering', total:2, completed:1,
        settings:values, clips:[{shot_id:1, title:'Opening red', duration:5}],
      },
    })};
  });
  await window.snookerShorts.open('match');
  const video = dialog.querySelector('#shorts-preview-video');
  const rendered = dialog.querySelector('#shorts-files');
  const select = dialog.querySelector('[name="preview_shot"]');
  const pressPlay = dialog.querySelector('#shorts-play-preview').listeners.get('click');
  assert.equal(video.src, undefined);
  assert.equal(dialog.querySelector('[name="bottom_text"]').value, '');
  assert.equal(JSON.parse(requests[1].options.body).settings.bottom_text, '');
  assert.match(rendered.innerHTML, /data-short-play="1".*Opening red.*<a download href="\/api\/jobs\/match\/shorts\/batch\/clips\/1"/);
  select.value = '1';
  pressPlay();
  assert.equal(video.src, '/api/jobs/match/shorts/batch/clips/1?inline=true');
  assert.equal(requests[1].options.signal.aborted, true);
  finishLayout({ok:true, blob: async () => new Blob()});
  await new Promise(setImmediate);
  assert.equal(publishedImages(), 0);
  assert.equal(video.hidden, false);
  select.value = '2';
  pressPlay();
  assert.equal(video.src, '/api/jobs/match/video#t=80,87');
  assert.equal(video.currentTime, 80);
  assert.equal(requests.length, 2);
});
