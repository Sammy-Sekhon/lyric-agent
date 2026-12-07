// YouTube's official IFrame Player API is the playback clock. Nothing is downloaded.
export const VIDEO_ID=/^[A-Za-z0-9_-]{11}$/;
export const EMBED_REFUSED=new Set([5,101,150]);
const ERRORS={2:'YouTube rejected this video ID.',5:'This video cannot play in the embedded player.',100:'This video was removed or made private.',101:'The owner does not allow this video to play on other sites. Run the agent again or use your own audio file.',150:'The owner does not allow this video to play on other sites. Run the agent again or use your own audio file.',153:'YouTube needs the page origin to play embeds. Reload the page and try again.'};
let apiPromise=null;
export function loadYouTubeApi(win=globalThis.window,doc=globalThis.document){
  if(win.YT?.Player)return Promise.resolve(win.YT);
  if(!apiPromise)apiPromise=new Promise((resolve,reject)=>{
    const previous=win.onYouTubeIframeAPIReady;
    win.onYouTubeIframeAPIReady=()=>{previous?.();resolve(win.YT);};
    const script=doc.createElement('script');script.src='https://www.youtube.com/iframe_api';
    script.onerror=()=>{apiPromise=null;script.remove();reject(Error('Could not load the YouTube player. Check your internet connection.'));};
    doc.head.append(script);
  });
  return apiPromise;
}
export class YouTubePlayer{
  constructor(host,onChange=()=>{},onError=()=>{},{load=loadYouTubeApi,every=(f,ms)=>setInterval(f,ms),stop=id=>clearInterval(id),origin=globalThis.location?.origin,onEnded=()=>{}}={}){
    this.host=host;this.onChange=onChange;this.onError=onError;this.load=load;this.every=every;this.stop=stop;this.origin=origin;this.onEnded=onEnded;
    this.player=null;this.track=null;this.loading=false;this.timer=null;this.pending=null;this.duration=0;this.generation=0;this.probing=null;
  }
  snapshot(){
    const p=this.track&&this.player;const seconds=p?Number(p.getCurrentTime?.()):0;const state=p?p.getPlayerState?.():-1;
    return {currentId:this.track?.id||null,provider:'youtube',seconds:Number.isFinite(seconds)?seconds:0,duration:this.duration,playing:state===1||state===3,loading:this.loading};
  }
  changed(){this.onChange(this.snapshot());}
  async select(music){
    if(!music||!VIDEO_ID.test(music.id||''))throw Error('A valid YouTube video ID is required.');
    if(this.track?.id===music.id&&this.player)return this.track;
    if(this.loading&&this.pending?.id===music.id)return this.pending.promise;
    this.clear();const generation=++this.generation;this.loading=true;this.changed();
    const promise=this.open(music,generation);this.pending={id:music.id,promise};
    return promise;
  }
  async open(music,generation){
    try{
      const YT=await this.load();
      if(generation!==this.generation)throw Error('Video selection was replaced.');
      const mount=this.host.ownerDocument.createElement('div');this.host.replaceChildren(mount);this.host.hidden=false;
      let ready=false;
      await new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>reject(Error('The YouTube player did not respond. Check your connection and retry.')),20000);
        this.player=new YT.Player(mount,{videoId:music.id,host:'https://www.youtube-nocookie.com',width:'100%',height:'100%',
          playerVars:{playsinline:1,rel:0,modestbranding:1,origin:this.origin},
          events:{onReady:()=>{ready=true;clearTimeout(timer);resolve();},
            onStateChange:event=>{if(this.probing&&event?.data===1)this.probing({playable:true,code:null});this.changed();if(!this.probing&&event?.data===0&&this.track)this.onEnded(this.track);},
            onError:event=>{const text=ERRORS[event?.data]||'YouTube could not play this video.';
              if(this.probing)this.probing({playable:false,code:event?.data});
              else if(ready)this.onError(text);else{clearTimeout(timer);reject(Object.assign(Error(text),{code:event?.data}));}}}});
      });
      const reported=Number(this.player.getDuration?.());
      this.duration=reported>0?reported:Number(music.duration)||0;
      this.track={id:music.id,provider:'youtube',duration:this.duration};
      this.timer=this.every(()=>this.changed(),100);
      return this.track;
    }catch(e){if(generation===this.generation)this.clear();throw e;}
    finally{if(generation===this.generation){this.loading=false;this.pending=null;this.changed();}}
  }
  // Owners' embed blocks (101/150) only surface once playback starts, so start it muted,
  // wait for "playing" or an error, then pause, rewind and unmute. Resolves {playable, code};
  // playable is null if YouTube gave no answer in time.
  probe(timeout=8000){
    if(!this.track||!this.player)return Promise.resolve({playable:false,code:null});
    const p=this.player;
    return new Promise(resolve=>{
      const finish=result=>{
        if(this.probing!==finish)return;
        this.probing=null;clearTimeout(timer);
        try{p.pauseVideo();p.seekTo(0,true);p.unMute();}catch{}
        this.changed();resolve(result);
      };
      const timer=setTimeout(()=>finish({playable:null,code:null}),timeout);
      this.probing=finish;
      try{p.mute();p.playVideo();}catch{finish({playable:null,code:null});}
    });
  }
  async play(){
    if(!this.track||this.loading)throw Error('No video is loaded yet.');
    this.player.playVideo();
    this.changed();
  }
  async toggle(){
    if(!this.track||this.loading)throw Error('No video is loaded yet.');
    const state=this.player.getPlayerState();
    if(state===1||state===3)this.player.pauseVideo();else this.player.playVideo();
    this.changed();
  }
  seek(seconds){if(this.track&&Number.isFinite(seconds)){this.player.seekTo(Math.max(0,Math.min(this.duration||seconds,seconds)),true);this.changed();}}
  clear(){
    this.generation++;if(this.timer!==null)this.stop(this.timer);this.timer=null;
    this.probing?.({playable:null,code:null});
    try{this.player?.destroy?.();}catch{}
    this.player=null;this.track=null;this.duration=0;this.loading=false;this.pending=null;
    if(this.host){this.host.replaceChildren();this.host.hidden=true;}
    this.changed();
  }
}
