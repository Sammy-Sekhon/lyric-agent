import test from 'node:test';
import assert from 'node:assert/strict';
import {YouTubePlayer} from '../static/youtube-player.mjs';
import {activeLineId} from '../static/music-player.mjs';

class Host{constructor(){this.children=[];this.hidden=true;this.ownerDocument={createElement:()=>({})};}replaceChildren(...c){this.children=c;}}
function fakeYT({error,playError}={}){
  const made=[];
  class Player{
    constructor(mount,options){this.options=options;this.time=0;this.state=-1;this.destroyed=false;made.push(this);
      queueMicrotask(()=>error?options.events.onError({data:error}):options.events.onReady({}));}
    getCurrentTime(){return this.time;}getPlayerState(){return this.state;}getDuration(){return 205;}
    playVideo(){this.state=1;queueMicrotask(()=>playError?this.options.events.onError({data:playError}):this.options.events.onStateChange({data:1}));}
    pauseVideo(){this.state=2;}seekTo(s){this.time=s;}destroy(){this.destroyed=true;}mute(){this.muted=true;}unMute(){this.muted=false;}
  }
  return {YT:{Player},made};
}
function setup(options){const {YT,made}=fakeYT(options);const timers=[];const host=new Host();const errors=[];
  const p=new YouTubePlayer(host,()=>{},e=>errors.push(e),{load:async()=>YT,every:(f)=>{timers.push(f);return timers.length;},stop:()=>{},origin:'http://127.0.0.1:8765'});
  return {p,made,host,timers,errors};}
const music={id:'abcdefghijk',duration:200,title:'T',channel:'C'};

test('loads the embed on the privacy host without autoplay and uses the player duration',async()=>{
  const {p,made,host}=setup();const t=await p.select(music);
  assert.deepEqual(t,{id:'abcdefghijk',provider:'youtube',duration:205});
  assert.equal(made[0].options.host,'https://www.youtube-nocookie.com');
  assert.equal(made[0].options.playerVars.origin,'http://127.0.0.1:8765');
  assert.equal(made[0].options.playerVars.autoplay,undefined);
  assert.equal(host.hidden,false);assert.equal(p.snapshot().playing,false);
});
test('player clock drives snapshot; toggle and clamped seek use the embed API',async()=>{
  const {p,made}=setup();await p.select(music);const yt=made[0];
  yt.time=42.5;assert.equal(p.snapshot().seconds,42.5);
  await p.toggle();assert.equal(p.snapshot().playing,true);await p.toggle();assert.equal(p.snapshot().playing,false);
  p.seek(999);assert.equal(yt.time,205);p.seek(-3);assert.equal(yt.time,0);
});
test('reselecting the same video reuses it; a new video destroys the old one',async()=>{
  const {p,made}=setup();await p.select(music);await p.select(music);assert.equal(made.length,1);
  await p.select({...music,id:'ZYXWVUTSRQP'});assert.equal(made.length,2);assert.equal(made[0].destroyed,true);
});
test('concurrent requests for the same video share one load',async()=>{
  const {p,made}=setup();const [a,b]=await Promise.all([p.select(music),p.select(music)]);assert.equal(made.length,1);assert.deepEqual(a,b);
});
test('embedding refusals reject with a clear message and clear state',async()=>{
  const {p,host}=setup({error:150});await assert.rejects(p.select(music),e=>e.code===150&&/does not allow/.test(e.message));
  assert.equal(p.track,null);assert.equal(host.hidden,true);assert.equal(p.loading,false);
});
test('invalid IDs are refused before loading the API',async()=>{
  const {p,made}=setup();await assert.rejects(p.select({id:'../../x'}),/valid YouTube/);assert.equal(made.length,0);
});
test('highlighting requires the same provider and video',()=>{
  const lines=[{id:'a',start:2,end:7}];const link={provider:'youtube',id:'abcdefghijk'};
  assert.equal(activeLineId(lines,3,link,'abcdefghijk','youtube'),'a');
  assert.equal(activeLineId(lines,3,link,'abcdefghijk','local_audio'),null);
  assert.equal(activeLineId(lines,3,link,'ZYXWVUTSRQP','youtube'),null);
  const withAlt={...link,alternates:[{id:'ZYXWVUTSRQP'}]};
  assert.equal(activeLineId(lines,3,withAlt,'ZYXWVUTSRQP','youtube'),'a');
  assert.equal(activeLineId(lines,3,{provider:'local_audio',id:'h',alternates:[{id:'x'}]},'x','local_audio'),null);
});
test('probe detects owner blocks that only appear once playback starts',async()=>{
  const {p,made}=setup({playError:150});await p.select(music);
  assert.deepEqual(await p.probe(),{playable:false,code:150});
  assert.equal(made[0].muted,false);assert.equal(made[0].time,0);
});
test('probe confirms playable videos, then pauses, rewinds and unmutes',async()=>{
  const {p,made}=setup();await p.select(music);
  assert.deepEqual(await p.probe(),{playable:true,code:null});
  assert.equal(made[0].state,2);assert.equal(made[0].time,0);assert.equal(made[0].muted,false);
});
test('play starts playback and onEnded fires when video state reaches 0',async()=>{
  const {YT,made}=fakeYT();const host=new Host();const ended=[];
  const p=new YouTubePlayer(host,()=>{},()=>{},{load:async()=>YT,every:()=>1,stop:()=>{},origin:'http://127.0.0.1:8765',onEnded:t=>ended.push(t)});
  await p.select(music);
  await p.play();
  assert.equal(p.snapshot().playing,true);
  made[0].state=0;made[0].options.events.onStateChange({data:0});
  assert.equal(ended.length,1);assert.equal(ended[0].id,music.id);
});
