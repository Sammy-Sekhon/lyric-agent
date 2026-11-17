import test from 'node:test';
import assert from 'node:assert/strict';
import {LocalPlayer,activeLineId} from '../static/music-player.mjs';
class Audio extends EventTarget{
  constructor(){super();this.currentTime=0;this.duration=120;this.paused=true;this.ended=false;this.src='';this.plays=0;}
  load(){if(this.src)queueMicrotask(()=>this.dispatchEvent(new Event('loadedmetadata')));}
  async play(){this.plays++;this.paused=false;this.dispatchEvent(new Event('play'));}
  pause(){this.paused=true;this.dispatchEvent(new Event('pause'));}
  removeAttribute(){this.src='';}
}
function setup(){const audio=new Audio();const revoked=[];const p=new LocalPlayer(audio,()=>{},()=>{},{createObjectURL:()=> 'blob:test',revokeObjectURL:u=>revoked.push(u)});return {p,audio,revoked};}
const file=()=>new Blob(['actual audio bytes for hash test'],{type:'audio/mpeg'});
test('local selection fingerprints file without autoplay',async()=>{const {p,audio}=setup();const track=await p.select(file());assert.match(track.id,/^[a-f0-9]{64}$/);assert.equal(track.provider,'local_audio');assert.equal(track.duration,120);assert.equal(audio.plays,0);assert.equal(p.snapshot().playing,false);});
test('actual audio clock drives state and seek clamps to duration',async()=>{const {p,audio}=setup();await p.select(file());audio.currentTime=42;assert.equal(p.snapshot().seconds,42);p.seek(300);assert.equal(audio.currentTime,120);p.seek(-9);assert.equal(audio.currentTime,0);await p.toggle();assert.equal(p.snapshot().playing,true);await p.toggle();assert.equal(p.snapshot().playing,false);});
test('replacing and clearing files releases object URLs',async()=>{const {p,revoked}=setup();await p.select(file());await p.select(file());assert.equal(revoked.length,1);p.clear();assert.equal(revoked.length,2);assert.equal(p.track,null);});
test('invalid duration fails and clears playback state',async()=>{const {p,audio,revoked}=setup();audio.duration=Infinity;await assert.rejects(p.select(file()),/two hours/);assert.equal(p.track,null);assert.equal(p.loading,false);assert.equal(revoked.length,1);});
test('empty and oversized files fail before object URL creation',async()=>{const {p}=setup();await assert.rejects(p.select(new Blob([])),/nonempty/);await assert.rejects(p.select({size:201*1024*1024}),/200 MB/);});
test('only the exact local file can drive highlighting, including seek boundaries',()=>{const lines=[{id:'a',start:2,end:7},{id:'b',start:7,end:12}];const link={id:'hash',provider:'local_audio'};assert.equal(activeLineId(lines,7,link,'hash'),'b');assert.equal(activeLineId(lines,7,link,'other'),null);assert.equal(activeLineId(lines,7,{id:'hash',provider:'apple_music'},'hash'),null);assert.equal(activeLineId(lines,12,link,'hash'),null);assert.equal(activeLineId(lines,NaN,link,'hash'),null);});
test('same file yields stable fingerprint and different bytes yield different identity',async()=>{const {p}=setup();const a=await p.select(file());const b=await p.select(file());const c=await p.select(new Blob(['different']));assert.equal(a.id,b.id);assert.notEqual(a.id,c.id);});
