// Run with Node from a vllm-omni checkout. The captured WAVs have a 44-byte PCM header.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const ctx = vm.createContext({ URL, btoa });
for (const profile of ['common', 'personaplex_native']) {
  vm.runInContext(fs.readFileSync('examples/online_serving/realtime_web/app/static/profiles/'+profile+'.js','utf8'), ctx);
}
for (const name of fs.readdirSync(__dirname).filter(name=>name.startsWith('browser'))) {
  const base = __dirname + '/' + name + '/';
  const profile = ctx.OmniRealtimeProfiles['personaplex-native']();
  const pcm = fs.readFileSync(base+'assistant.wav').subarray(44);
  const rows = new Map();
  for (const line of fs.readFileSync(base+'events.jsonl','utf8').trim().split('\n')) {
    const e = JSON.parse(line);
    if (e.direction !== 'server') continue;
    if (e.type === 'response.created') e.response = {id:e.response_id};
    if (e.type === 'response.output_audio.delta') {
      e.delta = pcm.subarray(2*e.offset_samples,2*(e.offset_samples+e.samples)).toString('base64');
      e.sample_rate_hz = 24000;
    }
    const a = profile.mapEvent(e);
    if (a.kind === 'text' && a.text) rows.set(a.transcriptId, (rows.get(a.transcriptId)||'')+a.text);
  }
  const expected = fs.readFileSync(base+'display.txt','utf8').split('ASSISTANT').map(x=>x.trim()).filter(Boolean);
  assert.deepEqual([...rows.values()].map(x=>x.trim()), expected);
  assert.equal([...rows.values()].join(''),fs.readFileSync(base+'caption.txt','utf8'));
  console.log(name, rows.size, 'caption rows matched');
}
