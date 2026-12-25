import{bW as L,a9 as p,V as O,a6 as j,a8 as A,aU as H,a2 as V,aX as G,a3 as U,a4 as W}from"./index-wv5RTnng.js";import{l as B}from"./sceneHours-BmMCDglZ.js";const _=`
uniform sampler2D sceneMap,ndMap,lightMap,winners,previous;
uniform mat4 world,screen,lastScreen;
uniform vec4 projection,layoutData,sampling,tracing,fill,lantern,clockData;
uniform vec2 extent;
uniform vec3 sky;
uniform float iteration;
uniform bool history;
#ifdef CANOPY_EP
  const float rows=100.,span=8.;
#else
  const float rows=40.,span=4.3;
#endif
vec3 canopyRay(vec2 uv){
  return mat3(world)*vec3((2.*uv-1.+projection.zw)/projection.xy,-1.);
}
vec3 surfaceNormal(vec4 nd){
  // Some baked emissive cards have degenerate vertex normals. Preserve
  // the source pixels and their depth but never feed NaNs into reuse.
  vec3 n=mat3(world)*(nd.rgb*2.-1.);
  float d=dot(n,n);
  if(isnan(d)||isinf(d)||d<1.e-8)return vec3(0.);
  return n*inversesqrt(d);
}
float largest(vec3 v){return max(max(abs(v.x),abs(v.y)),abs(v.z));}
float weight(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
float sq(float a){return a*a;}
float pulse(float seed){
  return .5+.5*sin(seed*15.+4.*clockData.x+sin(11.2*clockData.x+seed));
}
float amber(float seed){
  float noise=max(pulse(seed),pulse(seed+1.73));
  return 1.-sq(lantern.z)*max(0.,1.-1.7*noise);
}
float randomValue(inout uint seed){
  seed=1664525u*seed+1013904223u;
  uint a=(seed^(seed>>16u))*2246822519u;
  return float(a^(a>>13u))*(1./4294967296.);
}
uint startSeed(){
  return uint(gl_FragCoord.x)+uint(gl_FragCoord.y)*23339u+uint(clockData.y)*913639u;
}
vec3 colour(float line,float slot){
#ifdef CANOPY_EP
  vec3 cold=vec3(.05,.55,1.);
  vec3 warm=vec3(1.,.033,.245);
  float side=.5+.5*sin(.46*line+.057*slot);
  if(mod(line,5.)<.5)return vec3(1.,.35,.072)*amber(line);
  return mix(cold,warm,smoothstep(.18,.74,side));
#else
  return mix(vec3(.06,.82,.64),vec3(1.,.42,.14),step(3.,mod(line,6.)));
#endif
}
// A coprime permutation distributes the budget over every row before adding
// the second point of light to any row.
float column(float id){return mod(floor(id/rows)*37.,100.);}
vec3 sourcePoint(float id){
  float x=(column(id)+.5)*.01-.5;
  return layoutData.xyz+vec3(span*x,0.,-mod(id,rows)*layoutData.w);
}
vec3 intensity(float id,vec3 p,vec3 n){
  vec3 v=sourcePoint(id)-p;
  float r2=dot(v,v)+.21;
  return colour(mod(id,rows),column(id))*max(0.,dot(v,n))*inversesqrt(r2)/r2;
}
float reach(vec3 delta){
  float farBlocks=2.*clockData.z-16.;
  float end=fill.w<100.?min(max(farBlocks,16.),fill.w*16.):farBlocks;
  return 1.-smoothstep(max(0.,end-16.),max(.001,end),2.*largest(delta));
}
bool inside(vec2 uv){return all(greaterThan(uv,vec2(0.)))&&all(lessThan(uv,vec2(1.)));}
vec2 projectPoint(vec3 p){
  vec4 c=screen*vec4(p,1.);
  return c.w>.01?.5+.5*c.xy/c.w:vec2(-1.);
}
float pitch(){return layoutData.y-.4;}
// Rows of perforated smoked glass below the strings. Per-block reads
// once, per-voxel integrates the samples along the path through the slab.
vec3 pane(vec2 p){
  vec2 q=vec2((p.x-layoutData.x)/span,(layoutData.z-p.y)/layoutData.w);
  if(abs(q.x)>.5||q.y<-.5||q.y>=rows-.5)return vec3(1.);
  vec2 cell=vec2(q.x*span*2.,q.y);
  vec2 a=abs(fract(cell+.5)-.5);
  if(a.y>.16||a.x<.18)return vec3(1.);
  if(tracing.x<.5||a.x>.49)return vec3(0.);
  float hatch=step(.52,fract(dot(floor(cell+.5),vec2(.618,.311))));
  return mix(vec3(.93,.37,.51),vec3(.32,.7,.97),hatch);
}
vec3 visibility(vec3 p,vec3 v,int steps){
  vec3 tint=vec3(1.);
  if(p.y<pitch()&&p.y+v.y>pitch()){
    vec2 hit=p.xz+v.xz*((pitch()-p.y)/v.y);
    tint=pane(hit);
    if(tracing.x>1.5){
      for(int i=1;i<=4;i++)tint*=pane(hit+v.xz/v.y*(.024*float(i)));
    }
  }
  for(int i=1;i<=steps;i++){
    vec3 q=p+v*(float(i)/float(steps+1));
    vec2 uv=projectPoint(q);
    if(!inside(uv))break;
    float z=dot(world[3].xyz-q,world[2].xyz);
    float gap=z-1./max(.00001,texture2D(ndMap,uv).a);
    if(gap>.042+.008*z&&gap<.84)return vec3(0.);
  }
  return tint;
}
void mergeSample(inout vec3 r,float id,float w,float count,inout uint seed){
  r.y+=w;
  r.z+=count;
  if(randomValue(seed)*r.y<w)r.x=id;
}
float likelihood(float id,vec3 p,vec3 n){
  return max(1.e-7,weight(intensity(id,p,n)));
}
`,Y=_+`
void main(){
  vec2 uv=gl_FragCoord.xy/extent;
  vec4 nd=texture2D(ndMap,uv);
  gl_FragColor=vec4(0.);
  if(nd.a<=0.||sampling.x==0.)return;
  float depth=1./nd.a;
  vec3 n=surfaceNormal(nd),p=world[3].xyz+depth*canopyRay(uv);
  vec3 r=vec3(0.);
  uint seed=startSeed();
  for(int j=0;j<int(sampling.y);j++){
    float id=min(sampling.x-1.,floor(randomValue(seed)*sampling.x));
    mergeSample(r,id,likelihood(id,p,n)*sampling.x,1.,seed);
  }
  if(history){
    vec4 old=lastScreen*vec4(p,1.);
    vec2 prev=.5+.5*old.xy/max(.0001,old.w);
    if(old.w>0.&&inside(prev)){
      vec4 prevR=texture2D(previous,prev);
      if(abs(prevR.w-old.w)<.025+.013*old.w&&prevR.x<sampling.x){
        float count=min(prevR.z,sampling.y*(tracing.w-1.));
        mergeSample(r,prevR.x,likelihood(prevR.x,p,n)*prevR.y*count,count,seed);
      }
    }
  }
  r.y/=r.z*likelihood(r.x,p,n);
  gl_FragColor=vec4(r,depth);
}
`,q=`
// Sample one diffuse bounce on visible surfaces, with sky for unoccluded
// directions. The combined path passes this result through the same filter.
vec3 indirect(vec3 p,vec3 n,vec2 uv){
  if(fill.x<=0.)return vec3(0.);
  vec3 sum=vec3(0.);
  vec2 start=vec2(.073,.029);
  for(int i=0;i<6;i++){
    vec2 v=uv+start;
    start=mat2(-.737,.676,-.676,-.737)*start;
    if(!inside(v))continue;
    vec4 nd=texture2D(ndMap,v);
    if(nd.a<=0.)continue;
    vec3 q=world[3].xyz+canopyRay(v)/nd.a;
    vec3 d=q-p;
    float d2=dot(d,d)+.02;
    float facing=max(0.,dot(n,d))*max(0.,-dot(surfaceNormal(nd),d))/d2;
    sum+=min(texture2D(sceneMap,v).rgb,vec3(3.))*facing/(1.+.2*d2);
  }
  vec3 gi=sum*.34+sky*(.43+.42*n.y);
  if(lantern.w>0.){
    gi=max(vec3(0.),mix(vec3(weight(gi)),gi,1.2));
    return gi*fill.x*mix(.066,.05,clamp((sky.r-.14)/.58,0.,1.));
  }
  return gi*fill.x*.054;
}
`,X=_+q+`
vec3 carried(vec3 p,vec3 n){
  if(lantern.x==0.)return vec3(0.);
  vec3 eye=world[3].xyz-world[1].xyz*.32-world[2].xyz*.44;
  vec3 a=eye+world[0].xyz*.43-p;
  vec3 b=eye-world[0].xyz*.42-p;
  vec3 offset=p+n*.035;
  vec3 first=visibility(offset,a,9);
  vec3 second=lantern.x==1.?visibility(offset,b,9):first;
  vec3 glint=lantern.y*vec3(.63,.12,.96)*(.72+.28*sin(clockData.x*2.6));
  return first*vec3(.38,.188,.061)*max(0.,dot(n,normalize(a)))/(.61+dot(a,a))
       +second*(vec3(.06,.19,.29)+glint)*max(0.,dot(n,normalize(b)))/(.61+dot(b,b));
}
void main(){
  vec2 uv=gl_FragCoord.xy/extent;
  vec4 nd=texture2D(ndMap,uv);
  gl_FragColor=vec4(0.);
  if(nd.a<=0.)return;
  float z=1./nd.a;
  vec3 delta=z*canopyRay(uv),p=world[3].xyz+delta,n=surfaceNormal(nd);
  if(reach(delta)<=0.)return;
  vec3 direct=vec3(0.);
  if(sampling.x>0.){
#ifdef RESAMPLE
    uint seed=startSeed()^34717u;
    vec4 local=texture2D(winners,uv);
    vec3 r=vec3(local.x,local.y*local.z*likelihood(local.x,p,n),local.z);
    for(int j=0;j<int(sampling.z);j++){
      float angle=6.283185*randomValue(seed);
      vec2 neighbor=uv+vec2(cos(angle),sin(angle))*sqrt(randomValue(seed))*sampling.w/extent;
      if(!inside(neighbor))continue;
      vec4 o=texture2D(winners,neighbor);
      if(abs(o.w-z)>.03+.08*z||dot(n,surfaceNormal(texture2D(ndMap,neighbor)))<.79)continue;
      mergeSample(r,o.x,likelihood(o.x,p,n)*o.y*o.z,o.z,seed);
    }
    vec3 v=sourcePoint(r.x)-p;
    if(tracing.y>0.)v.xz+=(vec2(randomValue(seed),randomValue(seed))-.5)*.32;
    float w=r.y/max(.000001,r.z*likelihood(r.x,p,n));
    direct=intensity(r.x,p,n)*w*visibility(p+n*.025,v,8);
#else
    vec3 q=tracing.z>.5?(floor(p*32.)+.5)/32.:p;
    int count=int(min(sampling.x,sampling.y));
    for(int i=0;i<count;i++){
      float t=(float(i)+.2+.6*fract(.38197*float(i)))/float(count);
      float row=floor(t*rows);
      float columns=floor((sampling.x+rows-1.-row)/rows);
      float id=row+rows*floor(columns*fract(.618034*float(i)+.23));
      vec3 c=intensity(id,p,n);
      if(weight(c)>.000012)direct+=c*visibility(q+n*.025,sourcePoint(id)-q,5);
    }
    direct*=sampling.x/float(count);
#endif
  }
#ifdef CANOPY_EP
  direct*=.108;
#else
  direct*=.024;
#endif
  vec3 light=min(direct,vec3(5.))+1.6*carried(p,n);
  if(lantern.w>0.)light+=indirect(p,n,uv);
  gl_FragColor=vec4(light,z);
}
`,K=_+`
void main(){
  vec2 uv=gl_FragCoord.xy/extent;
  vec4 base=texture2D(lightMap,uv);
  gl_FragColor=base;
  if(base.a<=0.)return;
  vec3 n=surfaceNormal(texture2D(ndMap,uv));
  vec3 sum=base.rgb*2.;
  float weightSum=2.;
  float stepSize=exp2(min(iteration,4.));
  for(int i=0;i<8;i++){
    float a=.785398*float(i)+.25*iteration;
    vec2 v=uv+round(stepSize*vec2(cos(a),sin(a)))/extent;
    vec4 s=texture2D(lightMap,v);
    float dz=abs(s.a-base.a);
    float overlap=max(0.,dot(surfaceNormal(texture2D(ndMap,v)),n));
    float w=pow(overlap,12.)*exp(-dz/(.02+.014*base.a*stepSize));
    if(s.a>0.){sum+=s.rgb*w;weightSum+=w;}
  }
  gl_FragColor.rgb=sum/weightSum;
}
`,J=_+q+`
vec3 strings(vec3 base,vec3 ray,float z){
  if(ray.y<=.001||world[3].y>=pitch()||sampling.x<=0.)return base;
  float t=(layoutData.y-world[3].y)/ray.y;
  vec3 hit=world[3].xyz+t*ray;
  vec2 q=vec2((hit.x-layoutData.x)/span+.5,(layoutData.z-hit.z)/layoutData.w);
  float line=floor(q.y+.5),slot=floor(q.x*100.);
  if(t<z&&q.x>=0.&&q.x<1.&&line>=0.&&line<rows){
    float id=mod(slot*73.,100.)*rows+line;
    vec2 d=vec2((q.x*100.-slot-.5)*.01*span,(q.y-line)*layoutData.w);
    float wire=1.-smoothstep(.009,.012+t*.001,abs(d.y));
    float visible=1.-smoothstep(8.,29.,t);
    base=mix(base,vec3(.062,.07,.081),wire*.7*visible);
    if(id<sampling.x){
      float r=length(d);
      float soft=clamp(t*.001,.001,.018);
      float bulb=1.-smoothstep(.016-soft,.016+soft,r);
      base+=colour(line,slot)*(3.9*bulb+.46*exp(-30.*r))*visible;
    }
  }
  float glass=(pitch()-world[3].y)/ray.y;
  if(glass<z){
    vec2 a=world[3].xz+glass*ray.xz;
    vec3 tr=pane(a);
    if(tracing.x>1.5)for(int i=1;i<=4;i++)tr*=pane(a+ray.xz/ray.y*(.024*float(i)));
    base=mix(base,base*tr+(1.-tr)*vec3(.021,.042,.067),1.-smoothstep(5.,14.,glass));
  }
  return base;
}
void main(){
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(sceneMap,0));
  vec4 src=texture2D(sceneMap,uv);
  vec4 nd=texture2D(ndMap,uv);
  vec3 ray=canopyRay(uv);
  float z=1./max(.00001,nd.a);
  if(nd.a>0.){
    vec3 delta=ray*z,p=world[3].xyz+delta,n=surfaceNormal(nd);
    float amount=dot(n,n)>.5?reach(delta):0.;
    vec3 light=texture2D(lightMap,uv).rgb;
    if(lantern.w<.5)light+=indirect(p,n,uv);
    vec3 material=clamp(sqrt(max(src.rgb,vec3(0.))),.147,.89);
#ifdef CANOPY_EP
    // Scattered reflections of the installed strings on the wet street.
    // The footprint widens with distance and is bounded to the road bed.
    if(p.y<.22&&p.y>-.2&&n.y>.86&&sampling.x>0.){
      vec3 reflected=reflect(normalize(ray),n);
      float travel=(layoutData.y-p.y)/max(.001,reflected.y);
      vec3 hit=p+reflected*travel;
      float line=(layoutData.z-hit.z)/layoutData.w;
      float side=(hit.x-layoutData.x)/span+.5;
      if(side>0.&&side<1.&&line>0.&&line<rows&&travel<42.){
        float ripple=sin(p.z*87.+4.*sin(p.x*21.))*.075;
        float stripe=exp(-sq(fract(side*9.+ripple+.09*sin(3.*p.z+11.*p.x))-.5)*9.);
        float density=min(1.,sampling.x/(rows*15.));
        float fresnel=pow(1.-clamp(dot(-normalize(ray),n),0.,1.),3.);
        vec3 reflection=colour(floor(line+.5),side*100.);
        light+=reflection*(.12+.88*stripe)*density*(1.-smoothstep(11.,42.,travel))*.85*fresnel;
      }
    }
    float ambient=.367*(2.-fill.y)*fill.x*.6;
    float local=sampling.x>0.?.23*(1.-fill.z):0.;
    float base=.67*ambient+local;
#else
    float base=.14;
#endif
    src.rgb+=amount*(material*light-src.rgb*base);
  }
  src.rgb=strings(src.rgb,ray,z);
  gl_FragColor=src;
}
`;function Q(o,r){const d=r?-3.5:2;return o==="EP"?{position:[d,1.62,2],target:[d-.83,1.5,-8.3],fov:65}:{position:[1.09,1.59,3.16],target:[1.31,1.25,-4.8],fov:62}}function Z(o,r){return o==="EP"?[r?-3.5:2,4.4,-1.4,.82]:[1.08,2.7,-2.7,.35]}function $(o,r){const d=L(r),t=o==="EP",a=d===2,e=s=>r["Marquee_PHOTONICS_"+s],l=(s,D)=>e("RESTIR_"+(t?s:D)),n=t?e("HANDHELD_MODE"):e("TWO_HANDHELD_RAYS")?1:2,f=t?e("INDIRECT_INTENSITY")*.1:1;return{reuse:a,scale:t?e("RENDER_SCALE"):1,passes:a?e("RESTIR_DENOISER_PASSES"):0,sampling:[e("MAX_LIGHTS"),e(a?"RESTIR_INITIAL_SAMPLES":t?"MAX_SAMPLES":"SHARP_MAX_SAMPLES"),a?l("SPATIAL_REUSE_SAMPLES","SPR_SAMPLES"):0,a?l("SPATIAL_REUSE_RADIUS","SPR_RADIUS"):0],tracing:[e("ALPHA_MODE"),+(a&&e("RESTIR_SOFT_SHADOWS")),+(t&&!a&&e("PIXELATED_SHADOWS")),a?l("ACCUMULATION_FRAMES","ACCUMULATION"):1],fill:[f,t?e("AMBIENT_LIGHT_MULT"):1,t?e("VANILLA_LIGHT_FALLBACK")*.01:0,t?e("MAX_ALLOWED_DISTANCE"):100],lantern:[n,n?e(t?"ENCHANTING_GLINT_STRENGTH":"GLINT_STRENGTH"):0,t&&a?e("RESTIR_FLICKER_FIRE")*.1:0,+(a&&f>0&&e(t?"COMBINED_GI":"RESTIR_COMBINED_GI"))]}}function z(o=!1){const r={depthBuffer:!1,type:o?G:U};return o&&(r.minFilter=r.magFilter=H),new V(1,1,r)}const ee="void main(){gl_Position=vec4(position.xy,0.,1.);}";function te(o,r,d,t){const a={sceneMap:null,ndMap:o.rtND.texture,lightMap:null,winners:null,previous:null,world:new A,screen:new A,lastScreen:new A,projection:new p,layoutData:new p(...Z(r,d)),sampling:new p,tracing:new p,fill:new p,lantern:new p,extent:new j,sky:new O,clockData:new p,iteration:0,history:!1},e=Object.fromEntries(Object.entries(a).map(([i,c])=>[i,{value:c}])),l=i=>new W({vertexShader:ee,fragmentShader:i,uniforms:e,defines:{["CANOPY_"+r]:1,...t?{RESAMPLE:1}:{}},depthTest:!1,depthWrite:!1,toneMapped:!1}),n=t?[z(!0),z(!0)]:[],f=z(),s=z(),D=t?z():null,R=t?l(Y):null,N=l(X),I=t?l(K):null,T=l(J);let h,P,C,M,w=0,b=0;function k(i,c,m,x){const S=JSON.stringify(i)+"/"+c.current.minute;(P!==S||M!==x||x)&&(b=0),P=S,M=x,C=m,h=i;for(const v of["sampling","tracing","fill","lantern"])a[v].fromArray(h[v]);const{elevation:g}=B(c.profile,c.current.minute),u=Math.min(1,Math.max(0,Math.sin(g*Math.PI/180)*2));a.sky.set(.14+.58*u,.21+.56*u,.37+.53*u)}function F(i,c,m){const{width:x,height:S}=i.image,g=c.projectionMatrix.elements,u=Math.max(1,Math.floor(x*h.scale)),v=Math.max(1,Math.floor(S*h.scale));if((u!==a.extent.x||v!==a.extent.y)&&(b=0),a.extent.set(u,v),a.world.copy(c.matrixWorld),a.screen.multiplyMatrices(c.projectionMatrix,c.matrixWorldInverse),a.projection.set(g[0],g[5],g[8],g[9]),a.clockData.set(C,b%1024,c.far,M?1:0),e.sceneMap.value=i,f.setSize(x,S),s.setSize(u,v),t){for(const y of n)y.setSize(u,v);e.previous.value=n[w].texture,e.history.value=b>0&&a.tracing.w>1,m.call(o,R,n[1-w]),e.winners.value=n[1-w].texture}m.call(o,N,s),e.lightMap.value=s.texture;for(let y=0;y<h.passes;y++){const E=y%2?s:D;E.setSize(u,v),e.iteration.value=y,m.call(o,I,E),e.lightMap.value=E.texture}return m.call(o,T,f),w=1-w,b++,a.lastScreen.copy(a.screen),f.texture}return{update:k,render:F,reuse:t,dispose(){for(const i of[...n,s,D,f,R,N,I,T])i==null||i.dispose()}}}function re(o,r,d){let t;function a(){t==null||t.dispose(),t=null}return{shot:Q(r,d),dispose:a,get active(){return!!t},begin(e,...l){if(!o.params.enabled||!e.enabled||!e.marqueeActive||!L(e))return a();const n=$(r,e);t&&t.reuse!==n.reuse&&a(),t??(t=te(o,r,d,n.reuse)),t.update(n,...l)},finish(e,l,n,f){const s=e.tComp.value;try{return e.tComp.value=t.render(s,l,n),f()}finally{e.tComp.value=s}}}}export{$ as canopyConfig,Z as canopyLayout,Q as canopyView,re as lightCanopy};
