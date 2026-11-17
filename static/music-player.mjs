// HTMLAudioElement is the only playback clock. Audio remains in this browser.
export function activeLineId(lines, seconds, artifactMusic, currentId) {
  if (artifactMusic?.provider !== 'local_audio' || artifactMusic.id !== currentId || !Number.isFinite(seconds)) return null;
  return lines.find(line => line.start != null && seconds >= line.start && seconds < line.end)?.id ?? null;
}

export class LocalPlayer {
  constructor(audio, onChange = () => {}, onError = () => {}, urls = URL) {
    this.audio=audio;this.onChange=onChange;this.onError=onError;this.urls=urls;
    this.track=null;this.url=null;this.loading=false;
    this.changed=()=>onChange(this.snapshot());
    for(const event of ['timeupdate','durationchange','play','pause','ended','seeked'])audio.addEventListener(event,this.changed);
    audio.addEventListener('error',()=>onError('This audio could not be decoded. Try an MP3, M4A, or WAV supported by your browser.'));
  }
  snapshot(){return {currentId:this.track?.id||null,seconds:Number.isFinite(this.audio.currentTime)?this.audio.currentTime:0,duration:Number.isFinite(this.audio.duration)?this.audio.duration:0,playing:!this.audio.paused&&!this.audio.ended,loading:this.loading};}
  async select(file){
    if(this.loading)throw Error('Wait for the audio to finish loading.');
    if(!file||!file.size)throw Error('Choose a nonempty audio file.');
    if(file.size>200*1024*1024)throw Error('Choose an audio file smaller than 200 MB.');
    this.clear();this.loading=true;this.changed();
    try{
      this.url=this.urls.createObjectURL(file);
      await new Promise((resolve,reject)=>{
        const cleanup=()=>{this.audio.removeEventListener('loadedmetadata',loaded);this.audio.removeEventListener('error',failed);clearTimeout(timer);};
        const loaded=()=>{cleanup();resolve();};
        const failed=()=>{cleanup();reject(Error('Unsupported or invalid audio file. Try MP3, M4A, or WAV.'));};
        const timer=setTimeout(()=>{cleanup();reject(Error('Audio metadata could not be read. Try another file.'));},15000);
        this.audio.addEventListener('loadedmetadata',loaded);this.audio.addEventListener('error',failed);
        this.audio.src=this.url;this.audio.load();
      });
      if(!Number.isFinite(this.audio.duration)||this.audio.duration<=0||this.audio.duration>7200)throw Error('Choose playable audio up to two hours long.');
      const digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
      const id=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
      this.track={id,provider:'local_audio',duration:this.audio.duration};
      return this.track;
    }catch(e){this.clear();throw e;}
    finally{this.loading=false;this.changed();}
  }
  async toggle(){if(!this.track||this.loading)throw Error('Choose an audio file first.');if(this.audio.paused||this.audio.ended)await this.audio.play();else this.audio.pause();this.changed();}
  seek(seconds){if(this.track&&Number.isFinite(seconds)){this.audio.currentTime=Math.max(0,Math.min(this.audio.duration,seconds));this.changed();}}
  clear(){this.audio.pause();this.audio.removeAttribute('src');this.audio.load();if(this.url)this.urls.revokeObjectURL(this.url);this.url=null;this.track=null;this.changed();}
}
