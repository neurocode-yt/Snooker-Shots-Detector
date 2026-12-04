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
  assert.equal(Object.hasOwn(settings,'player_id'),false);
});

test('one-player settings retain overrides only for that player', () => {
  const settings = settingsFrom(
    {...values, player_id:'right'},
    {1:'Left override', 2:'Right override', 3:'Unassigned'},
    [{shot_id:1, player_id:'left'}, {shot_id:2, player_id:'right'}, {shot_id:3, player_id:null}],
  );
  assert.equal(settings.player_id, 'right');
  assert.deepEqual(settings.shot_names, {2:'Right override'});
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
    reportValidity() { return true; }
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

const players = [{id:'left', name:'Alex <Lee>'}, {id:'right', name:'Bill Tan'}];
const playerShots = [
  {shot_id:1, start:15, end:20, player_id:'left'},
  {shot_id:2, start:80, end:87, player_id:'right'},
  {shot_id:3, start:100, end:105, player_id:null},
];
const response = (payload) => ({ok:true, json:async () => payload});

test('player choice updates available shots, refreshes Best Shots, and scopes export', async () => {
  let finishBest;
  const pending = new Promise((resolve) => { finishBest = resolve; });
  const requests = [];
  const {window, dialog} = dialogHarness((url, options) => {
    requests.push({url, options});
    if (url.endsWith('/preview')) return {ok:true, blob:async () => new Blob()};
    if (url.endsWith('limit=5')) return pending;
    if (url.endsWith('player_id=right')) return response({
      shots:[{shot_id:2, cue_strike:81, reasons:['Right shot'], player_id:'right'}],
      analyzed_shots:3,
    });
    if (options?.method === 'POST') return response({batch_id:'right-batch', status:'queued', clips:[]});
    return response({
      presets:{classic:{label:'Classic'}}, defaults:values, batch:null, players, shots:playerShots,
    });
  });
  await window.snookerShorts.open('match');
  const filter = dialog.querySelector('[name="player_id"]');
  const name = dialog.querySelector('[name="player_names"]');
  const select = dialog.querySelector('[name="preview_shot"]');
  const find = dialog.querySelector('#shorts-find-best').listeners.get('click');
  assert.match(filter.innerHTML, /All players.*Alex &lt;Lee&gt;.*Bill Tan/);
  assert.equal(name.value, 'Alex <Lee> vs Bill Tan');
  assert.match(select.innerHTML, /Shot 01.*Alex &lt;Lee&gt;.*Shot 02.*Bill Tan.*Shot 03/);
  const scanning = find();
  filter.value = 'right';
  filter.listeners.get('change')();
  assert.equal(requests.filter((request) => request.url.includes('best-shots')).length, 1);
  assert.equal(name.value, 'Bill Tan');
  assert.match(select.innerHTML, /Shot 02/);
  assert.doesNotMatch(select.innerHTML, /Shot 01|Shot 03/);
  finishBest(response({shots:[{shot_id:1, cue_strike:16, reasons:['Stale left shot']}], analyzed_shots:3}));
  await scanning;
  const best = dialog.querySelector('#shorts-best-list');
  assert.match(best.innerHTML, /Shot 2.*Right shot/);
  assert.doesNotMatch(best.innerHTML, /Stale left shot/);
  name.value = 'Custom title';
  await dialog.querySelector('#shorts-form').listeners.get('submit')({preventDefault() {}});
  const posted = JSON.parse(requests.at(-1).options.body);
  assert.equal(posted.player_id, 'right');
  assert.equal(posted.player_names, 'Custom title');
});

test('filtering rendered clips preserves playback and All players includes unassigned clips', async () => {
  const batch = {
    batch_id:'batch', status:'rendering', total:3, completed:3, settings:values,
    clips:playerShots.map((shot) => ({...shot, title:`Ready shot ${shot.shot_id}`, duration:5})),
  };
  const {window, dialog} = dialogHarness((url) => {
    if (url.endsWith('/preview')) return {ok:true, blob:async () => new Blob()};
    if (url.endsWith('/pause')) return response({
      ...batch, status:'paused', clips:batch.clips.map((clip) => ({...clip, player_id:null})),
    });
    return response({
      presets:{classic:{label:'Classic'}}, defaults:values, players, shots:playerShots, batch,
    });
  });
  await window.snookerShorts.open('match');
  const filter = dialog.querySelector('[name="player_id"]');
  const files = dialog.querySelector('#shorts-files');
  const name = dialog.querySelector('[name="player_names"]');
  files.listeners.get('click')({target:{closest:() => ({dataset:{shortPlay:'1'}})}});
  filter.value = 'right';
  filter.listeners.get('change')();
  assert.match(files.innerHTML, /Ready shot 2/);
  assert.doesNotMatch(files.innerHTML, /Ready shot [13]/);
  assert.equal(name.value, values.player_names);
  assert.equal(dialog.querySelector('#shorts-preview-video').src, '/api/jobs/match/shorts/batch/clips/1?inline=true');
  await dialog.querySelector('#shorts-pause').listeners.get('click')();
  assert.match(files.innerHTML, /Ready shot 2/);
  filter.value = '';
  filter.listeners.get('change')();
  assert.match(files.innerHTML, /Ready shot 3/);
});

test('a sealed player selection defaults to its player and resumes with the original settings', async () => {
  const batch = {
    batch_id:'sealed', status:'paused', total:1, completed:0, clips:[],
    settings:{...values, player_id:'right'},
  };
  const {window, dialog} = dialogHarness((url, options) => {
    if (url.endsWith('/preview')) return {ok:true, blob:async () => new Blob()};
    if (options?.method === 'POST') {
      assert.equal(url, '/api/jobs/match/shorts/sealed/resume');
      assert.equal(options.body, undefined);
      return response({...batch, status:'queued'});
    }
    return response({
      presets:{classic:{label:'Classic'}}, defaults:values, players, shots:[playerShots[1]], batch,
    });
  });
  await window.snookerShorts.open('match');
  const filter = dialog.querySelector('[name="player_id"]');
  const start = dialog.querySelector('#shorts-start');
  assert.equal(filter.value, 'right');
  assert.equal(start.textContent, 'Resume Shorts');
  filter.value = 'left';
  filter.listeners.get('change')();
  assert.equal(start.disabled, false);
  await dialog.querySelector('#shorts-form').listeners.get('submit')({preventDefault() {}});
  assert.equal(start.textContent, 'Rendering Shorts…');
});
