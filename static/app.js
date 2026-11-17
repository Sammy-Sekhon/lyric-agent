import {LocalPlayer,activeLineId} from './music-player.mjs';
const $=id=>document.getElementById(id);
let track=null,selectedLyrics=null,artifact=null,running=false,choosing=false,searching=false,currentActive=null,languages={};
const time=t=>`${Math.floor(Math.max(0,t)/60)}:${String(Math.floor(Math.max(0,t)%60)).padStart(2,'0')}`;
function message(text=''){$('message').textContent=text;}
function element(tag,text,className){const e=document.createElement(tag);e.textContent=text;if(className)e.className=className;return e;}
async function api(path,body){const response=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Lyric-Agent':'1'},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw Error(result.error||'Request failed.');return result;}
const player=new LocalPlayer($('audio'),updatePlayer,message);
function controls(){
  $('prepare').disabled=running||choosing||searching||!selectedLyrics||!track||!languages[$('language').value];
  $('search-button').disabled=!player.track||choosing||running||searching;
  $('audio-file').disabled=choosing||running||searching;
  $('title').disabled=$('artist').disabled=running||choosing||searching;
  $('language').disabled=running||!Object.keys(languages).length;
  $('play').disabled=$('position').disabled=!player.track||choosing;
  for(const b of document.querySelectorAll('#results button,#library button'))b.disabled=choosing||running||searching;
}
function updatePlayer(state){
  $('play').textContent=state.playing?'Ⅱ':'▶';$('play').setAttribute('aria-label',state.playing?'Pause audio':'Play audio');
  if(!$('position').matches(':active'))$('position').value=state.seconds;
  $('position').max=state.duration||1;$('clock').textContent=`${time(state.seconds)} / ${time(state.duration)}`;
  const linked=artifact?.music?.provider==='local_audio'&&artifact.music.id===state.currentId;
  const active=activeLineId(artifact?.lines||[],state.seconds,artifact?.music,state.currentId);
  for(const row of $('lyric-lines').children)row.classList.toggle('active',row.dataset.id===active);
  if(active&&active!==currentActive){const row=Array.from($('lyric-lines').children).find(r=>r.dataset.id===active);if(row)$('lyric-lines').scrollTop=Math.max(0,row.offsetTop-$('lyric-lines').offsetTop-80);}
  currentActive=active;
  $('playback-note').textContent=artifact&&!linked?'Choose the original audio file to synchronize':linked&&artifact.timing==='timed'?'Following your audio position':artifact?.timing==='untimed'?'Untimed translation — highlighting unavailable':'Playback stays on this device';
}
function showArtifact(data){
  artifact=data;currentActive=null;$('track-heading').replaceChildren(element('h3',data.title),element('p',`${data.artist} · ${data.target}`));$('lyric-lines').replaceChildren();
  for(const line of data.lines){const row=element('div','','lyric');row.dataset.id=line.id;if(line.start!=null)row.append(element('time',time(line.start)));const source=element('div',line.original,'source');source.dir='auto';const translated=element('div',line.translation,'translation');translated.dir='auto';translated.lang=languages[data.target]||'';row.append(source,translated);$('lyric-lines').append(row);}
  $('timing-status').textContent=data.timing==='timed'?'Line timestamps available':'Untimed translation';
  $('provenance').textContent=`${data.source.provider==='fixture'?'Original sample':'LRCLIB #'+data.source.id} · ${data.model}. ${data.music?.provider==='local_audio'?'Reselect the same audio file to restore synchronization. Line ends are estimated from LRC markers.':'This older translation has no local audio link; prepare a new version to synchronize.'}`;
  updatePlayer(player.snapshot());
}
function clearReader(){artifact=null;currentActive=null;$('timing-status').textContent='Translation not prepared';$('track-heading').replaceChildren(element('h3','Your audio is ready.'),element('p','Enter the title and artist, then find matching lyrics.'));$('lyric-lines').replaceChildren(element('div','You can play your audio while preparing its translation.','empty'));$('provenance').textContent='LRCLIB supplies lyric text and timing. Your audio file is never uploaded.';updatePlayer(player.snapshot());}
$('audio-file').onchange=async()=>{
  const file=$('audio-file').files[0];if(!file)return;choosing=true;track=null;selectedLyrics=null;$('results').replaceChildren();message();controls();
  // Preserve a saved artifact only when its exact file fingerprint matches.
  const saved=artifact;$('file-state').textContent='Reading audio and identifying the file…';
  try{const audioTrack=await player.select(file);$('file-state').textContent=`${file.name} · ${time(audioTrack.duration)} · ready`;$('now-playing').textContent=file.name;
    if(saved?.music?.provider==='local_audio'&&saved.music.id===audioTrack.id){track={...audioTrack,title:saved.title,artist:saved.artist};$('title').value=saved.title;$('artist').value=saved.artist;showArtifact(saved);$('selection').textContent='Original audio matched. Press Play to follow the saved translation.';}
    else{$('title').value=file.name.replace(/\.[^.]+$/,'');$('artist').value='';clearReader();$('selection').textContent='Enter the song title and artist to find lyrics.';}
  }catch(e){artifact=null;clearReader();$('file-state').textContent='Audio could not be loaded.';$('now-playing').textContent='No audio selected';message(e.message);}
  finally{choosing=false;controls();}
};
for(const id of ['title','artist'])$(id).oninput=()=>{track=null;selectedLyrics=null;$('results').replaceChildren();$('selection').textContent='Find lyrics for the updated title and artist.';controls();};
$('search-form').onsubmit=async e=>{
  e.preventDefault();if(!player.track||running||choosing||searching)return;
  track={...player.track,title:$('title').value.trim(),artist:$('artist').value.trim()};selectedLyrics=null;searching=true;message();controls();$('results').replaceChildren(element('p','Finding matching lyrics…','hint'));
  try{const {results}=await api('/api/lyrics',{track});$('results').replaceChildren();const matches=results.filter(r=>!r.instrumental&&r.has_lyrics!==false);
    if(!matches.length){$('results').append(element('p','No usable lyrics returned by LRCLIB. Try a shorter title or the main artist credit. Some songs are absent from this catalog. Playback is still available.','hint'));$('selection').textContent='No lyrics returned by the provider.';return;}
    $('results').append(element('p','Choose the correct song below. Close recording matches can synchronize; other results can be translated for reading without timestamps.','hint'));
    for(const item of matches){const b=element('button',`${item.trackName} · ${item.albumName||'Unknown album'}`,'result');b.type='button';b.append(element('small',`${item.artistName} · ${time(item.duration)} · ${item.compatible&&item.has_timestamps?'Timed match':'Reading only — no synchronization'}`));if(!item.compatible)b.append(element('small',item.reasons.join(' · ')+'. Select to use these lyrics without sync.'));b.onclick=()=>{selectedLyrics=item;for(const other of $('results').querySelectorAll('button'))other.classList.remove('selected');b.classList.add('selected');$('selection').textContent=(item.compatible?'Ready to translate ':'Reading only (timing disabled): ')+item.trackName;controls();};$('results').append(b);}
    $('selection').textContent='Confirm the matching lyric recording above.';
  }catch(error){$('results').replaceChildren();message(error.message);}finally{searching=false;controls();}
};
$('play').onclick=async()=>{try{message();await player.toggle();}catch(e){message('Playback could not start: '+e.message);}};
$('position').onchange=()=>{try{player.seek(Number($('position').value));}catch(e){message(e.message);}};
async function library(){const {artifacts}=await api('/api/library');$('library').replaceChildren();if(!artifacts.length)$('library').append(element('p','No translations yet.','hint'));for(const item of artifacts){const b=element('button',item.title,'saved');b.append(element('small',`${item.target} · ${item.timing}`));b.onclick=async()=>{try{message();showArtifact(await api('/api/library/'+item.id));if(artifact.music?.id!==player.track?.id)message('Choose the original audio file to synchronize this saved translation.');}catch(e){message(e.message);}};$('library').append(b);}controls();}
$('prepare').onclick=async()=>{
  if(!track||!selectedLyrics||running)return;running=true;controls();message();$('run-state').textContent='Running';$('events').replaceChildren(element('li','Submitting preparation request…'));
  try{const {job_id}=await api('/api/prepare',{record_id:selectedLyrics.id,target:$('language').value,track,allow_mismatch:!selectedLyrics.compatible});
    const update=async()=>{try{const job=await api('/api/jobs/'+job_id);$('events').replaceChildren(...job.events.map(e=>element('li',`${e.tool?e.tool+': ':''}${e.message}${e.tokens?` (${e.tokens} tokens)`:''}`,e.ok===false?'error':'')));if(job.status==='running'){setTimeout(update,800);return;}running=false;$('run-state').textContent=job.status==='complete'?'Saved':'Failed';if(job.status==='complete'){showArtifact(job.artifact);await library();}else message(job.error);controls();}catch(e){running=false;controls();$('run-state').textContent='Connection lost';message(e.message);}};await update();
  }catch(e){running=false;controls();$('run-state').textContent='Not started';message(e.message);}
};
async function init(){try{const status=await api('/api/status');$('connection').textContent=status.azure_configured?'Azure ready':'Azure not configured';languages=status.languages;$('language').replaceChildren(...Object.keys(languages).map(name=>{const option=element('option',name);option.value=name;return option;}));$('language').value='Spanish';await library();}catch(e){message(e.message);}finally{controls();}}
window.addEventListener('beforeunload',()=>player.clear());
init();
