import{w as H,ct as V,cu as O,a1 as T,a2 as _,a6 as M,a8 as C,a5 as N,V as L,a7 as U,a3 as P,b1 as W,v as F,ac as j}from"./index-CVQZXZsH.js";import{g as B,r as q,w as X}from"./trellisMotion-BtEuoKZE.js";import{s as Y}from"./stormCycle-B5tNGk0v.js";import{s as Z}from"./stormColumns-SNJZEeAe.js";const R=`
uniform sampler2D stormND,stormRoof;
uniform vec2 stormOrigin,stormSize;
uniform float stormTime;
uniform vec4 stormSky; // rain, sun, cold downpour, retained night light
uniform vec3 stormHaze;
float stormCover(vec2 xz){return texture(stormRoof,(xz-stormOrigin)/64.).r;}
float stormHash(vec2 cell){
  vec3 v=fract(cell.xyx*vec3(.1031,.103,.0973));
  v+=dot(v,v.yzx+33.33);
  return fract((v.x+v.y)*v.z);
}
float stormNoise(vec2 x){
  vec2 i=floor(x),f=fract(x);
  f=f*f*(3.-2.*f);
  return mix(mix(stormHash(i),stormHash(i+vec2(1,0)),f.x),
             mix(stormHash(i+vec2(0,1)),stormHash(i+vec2(1,1)),f.x),f.y);
}
`,$=R+`
uniform sampler2D stormSource;
uniform vec4 stormLens,stormFilm,stormDetail;
uniform mat4 stormCamera;
uniform vec2 stormDust;
float visibleSky(vec3 p){
  float clear=step(stormCover(p.xz),p.y+.13);
  if(stormFilm.z>.5)return clear;
  // Without the overhead test, estimate indirect light from neighbouring
  // columns. Narrow shelves and skylights can then admit the rain sheen.
  vec2 d=vec2(1.8,0.);
  float sky=step(stormCover(p.xz+d),p.y+.2)+step(stormCover(p.xz-d),p.y+.2)
           +step(stormCover(p.xz+d.yx),p.y+.2)+step(stormCover(p.xz-d.yx),p.y+.2);
  return max(clear,smoothstep(.5,3.5,sky));
}
vec2 impacts(vec2 pos){
  vec2 uv=pos*2.4,i=floor(uv),f=fract(uv);
  vec2 p=f-.25-.5*vec2(stormHash(i),stormHash(i+7.));
  float age=fract(floor(stormTime*60.)/60.*1.9+stormHash(i-4.));
  float rim=length(p)-age*.24;
  float fade=exp(-abs(rim)*45.)*(1.-age)/(1.+5.*dot(fwidth(pos),vec2(1.)));
  return p/max(.01,length(p))*fade*cos(rim*90.);
}
vec3 reflected(vec3 pos,vec3 dir,vec3 fallback){
  float previous=0.;
  for(int i=0;i<24;i++){
    float s=.10+float(i)*(.065+.028*float(i));
    vec3 v=pos+dir*s;
    if(v.z>=-.08)break;
    vec2 uv=.5+.5*(v.xy*stormLens.xy/-v.z-stormLens.zw);
    vec2 edge=min(uv,1.-uv);
    if(min(edge.x,edge.y)<=0.)break;
    float depth=texture(stormND,uv).a;
    float gap=-v.z-1./max(depth,.00001);
    if(gap>=0.&&gap<.25+.12*s&&previous<0.){
      float fade=smoothstep(0.,.085,min(edge.x,edge.y))*(1.-.4*s/18.);
      return mix(fallback,texture(stormSource,uv).rgb,fade);
    }
    previous=gap;
  }
  return fallback;
}
vec3 waterFilm(vec3 c,vec3 world,vec3 eye,vec3 normal,vec3 sky){
  float exposed=visibleSky(world);
  vec2 pos=world.xz;
  float water=stormFilm.x,up=normal.y;
  float incidence=clamp(up*2.-1.,0.,1.);
  vec2 tilt=vec2(0.);
  #ifdef SCREE
    vec2 p=pos+.2*world.y;
    float noise=(stormNoise(p)+2.*stormNoise(p*.5)+4.*stormNoise(p*.25))/7.;
    float wet=clamp(water*(.3+.7*noise)*(.5+.5*up)*exposed,0.,1.);
    if(stormDetail.x>.5)tilt=impacts(pos)*.28*incidence*stormSky.x;
  #elif defined(MAPLE)
    float shape=stormNoise(pos*.020*stormFilm.w*256.);
    float wet=water*exposed*(1.-exp(-15.*pow(shape,5.)))*(.5+.5*up);
  #else
    if(stormDetail.y>.5&&up>.9){
      vec2 cell=(floor(world.xz*16.+.001)+floor(world.y*16.+.001))/16.;
      float grain=.125+.75*stormHash(cell*7.2);
      vec3 snow=mix(vec3(.65,.8,.85),vec3(1.),grain);
      float mask=clamp(10.*(up-.9),0.,1.)*step(stormCover(pos),world.y+.13);
      c=mix(c,snow*(.135+.53*stormSky.y+min(.32,dot(c,vec3(.17))))+.15*c,mask);
    }
    float wet=incidence*incidence*exposed*water;
    if(water>0.&&mod(stormFilm.y,2.)>.5){
      vec2 p=pos*1.28;
      float terrain=3.*stormNoise(p)+5.*stormNoise(p*.5)+8.*stormNoise(p*.25);
      wet=incidence*incidence*exposed*clamp(terrain*(sqrt(water)*.5625+.4375)-7.,0.,1.);
    }
    vec2 wave=pos*25.6;
    float drift=stormTime*7.68;
    vec2 a=wave+drift,b=wave-vec2(1.5,1.)*drift;
    tilt=.03*stormSky.x*(vec2(stormNoise(a),stormNoise(a+16.))+vec2(stormNoise(b),stormNoise(b+16.))-1.);
  #endif
  if(wet<.0001)return c;
  vec3 n=normalize(normal+vec3(tilt.x,0.,tilt.y));
  vec3 nv=transpose(mat3(stormCamera))*n;
  vec3 incoming=normalize(eye),dir=reflect(incoming,nv);
  float grazing=pow(1.-max(0.,dot(-incoming,nv)),5.);
  vec3 light=reflected(eye+nv*.045,dir,sky);
  float shine=mix(.7,.4,stormSky.x);
  float factor=wet*(.09+shine*.21+.6*grazing);
  #ifdef MAPLE
    c*=1.-.4*wet;
  #else
    c*=1.-.23*wet;
  #endif
  return mix(c,light,clamp(factor,0.,.9));
}
void main(){
  vec2 uv=gl_FragCoord.xy/stormSize;
  vec3 c=texture(stormSource,uv).rgb;
  vec4 g=texelFetch(stormND,ivec2(gl_FragCoord.xy),0);
  vec3 ray=vec3((2.*uv-1.+stormLens.zw)/stormLens.xy,-1.);
  vec3 pos=ray/max(.008,g.a);
  vec3 world=(stormCamera*vec4(pos,1.)).xyz;
  vec3 sky=stormHaze*(.14+.69*stormSky.y);
  if(g.a>.008&&(stormFilm.x>0.||stormDetail.y>.5)){
    vec3 n=normalize(mat3(stormCamera)*(g.rgb*2.-1.));
    if(n.y>-.99&&length(pos)<30.)c=waterFilm(c,world,pos,n,sky);
  }
  float span=min(100.,length(pos));
  float density=(.006+.01*stormSky.z)*stormSky.x;
  if(stormDust.x>0.){
    float sum=0.;
    vec3 path=mat3(stormCamera)*normalize(ray);
    for(int i=0;i<8;i++){
      vec3 pt=stormCamera[3].xyz+path*(float(i)+.5)*span*.125;
      float hole=1.-stormNoise((pt.xz+pt.y*.7-stormTime*15.)*.085);
      sum+=hole*hole*mix(1.,exp(-.15*max(pt.y,0.)),stormDust.y);
    }
    density+=stormDust.x*(.01*stormDust.y+.5*sum/8.);
    sky=mix(sky,mix(vec3(1.,.5,.3),vec3(.6,.8,1.),stormDust.y)*(.18+.64*stormSky.y),stormDust.x);
  }
  float mist=1.-exp(-span*density);
  if(g.a<.00001){
    float keep=min(1.,1.-stormSky.x+stormSky.w);
    mist*=mix(1.-keep,.84,stormSky.y);
  }
  gl_FragColor=vec4(mix(c,sky,mist),1.);
}
`;function J(){const n=new H(1,1),c=new V;c.index=n.index;for(const e of["position","uv"])c.setAttribute(e,n.attributes[e]);const d=48e3,s=new Float32Array(4*d);let r=193567;for(let e=0;e<s.length;e++)r=Math.imul(r,1664525)+1013904223>>>0,s[e]=r/4294967296;return c.setAttribute("drizzle",new O(s,4)),c}const E=R+`
uniform vec4 stormWind,stormStyle;
varying vec3 hitPoint;
varying vec2 dropUV;
varying float dropAlpha,dropDepth;
`,K=E+`
#ifdef TRELLIS_RAIN
  ${B}
#endif
attribute vec4 drizzle;
vec2 lean(vec3 p){
  vec3 world=p+cameraPosition;
  #ifdef TRELLIS_RAIN
    if(stormWind.w==4.){
      float weight=clamp(p.y*.125+.5,0.,1.);
      float force=stormWind.z*trellisGust(world.xz,stormWind.xy,stormTime);
      return -stormWind.xy*weight*force*3.;
    }
  #endif
  if(stormWind.w==1.){
    vec2 shift=vec2(sin(stormTime*.3)+.5,.5*sin(stormTime*.5))*(.4*p.y+.2);
    return (p.xz+shift)*(1.-.08*p.y)-p.xz;
  }
  if(stormWind.w==2.){
    float wave=.7+.3*sin(5.*dot(world,vec3(1.)));
    return -.25*vec2(.8660254,.5)*wave*p.y;
  }
  if(stormWind.w==3.){
    float phase=dot(world,vec3(3.,.5,3.))+stormTime*.2;
    return (stormWind.xy+vec2(sin(phase),cos(phase))*stormWind.z)*p.y;
  }
  return vec2(0.);
}
void main(){
  dropUV=uv*2.-1.;
  bool snow=stormStyle.x>.5;
  float speed=(snow?1.35:10.5)*(.7+.65*drizzle.w);
  vec3 tile=vec3(36.,18.,36.);
  vec3 field=drizzle.xyz*tile;
  field.y-=speed*stormTime;
  if(snow)field.xz+=vec2(.6*sin(4.*drizzle.z+stormTime),.3*cos(9.*drizzle.x+stormTime*.8));
  vec3 p=mod(field-cameraPosition,tile)-tile*.5;
  float lengthM=(snow?.044:.36)*(.65+.7*drizzle.w);
  float sky=step(stormCover(cameraPosition.xz),cameraPosition.y+.1);
  float freeWind=stormWind.w==2.?1.:sky;
  vec2 offset=lean(p)*freeWind;
  vec2 slope=(lean(p+vec3(0.,.05,0.))-lean(p-vec3(0.,.05,0.)))*10.*freeWind;
  slope=clamp(slope,vec2(-1.6),vec2(1.6));
  p.xz+=offset;
  vec3 segment=(mat3(viewMatrix)*vec3(slope.x,1.,slope.y))*lengthM;
  vec3 view=mat3(viewMatrix)*p;
  float metresPerPixel=2.*max(.01,-view.z)/(projectionMatrix[1][1]*stormSize.y);
  float width=snow?lengthM:.007+.008*drizzle.w;
  float stroke=max(width,1.3*metresPerPixel);
  vec2 tangent=normalize(segment.xy+vec2(.000001,0.));
  if(snow){
    view.xy+=position.xy*stroke;
  }else{
    view+=position.y*segment;
    view.xy+=vec2(tangent.y,-tangent.x)*position.x*stroke;
  }
  dropDepth=-view.z;
  hitPoint=cameraPosition+transpose(mat3(viewMatrix))*view;
  dropAlpha=width/stroke*smoothstep(.3,1.6,dropDepth)*(1.-smoothstep(11.,17.,length(p)));
  gl_Position=projectionMatrix*vec4(view,1.);
}
`,Q=E+`
uniform sampler2D stormGlass;
uniform vec3 stormColor;
uniform vec4 stormLamps[6];
uniform vec3 stormGlow[6];
void main(){
  #ifdef COAST
    if(hitPoint.y<0.)discard;
  #endif
  if(dropAlpha<=0.||hitPoint.y<stormCover(hitPoint.xz))discard;
  float depth=texelFetch(stormND,ivec2(gl_FragCoord.xy),0).a;
  if(depth*dropDepth>=1.)discard;
  float alpha=dropAlpha*stormStyle.y;
  if(stormStyle.x>.5)alpha*=1.-smoothstep(.4,1.,length(dropUV));
  else alpha*=(1.-smoothstep(.45,1.,abs(dropUV.x)))*(1.-smoothstep(.35,1.,abs(dropUV.y)));
  #ifdef PANES
    vec2 glass=texture(stormGlass,gl_FragCoord.xy/stormSize).rg;
    if(glass.r*dropDepth>1.){
      if(stormStyle.z<.5)discard;
      alpha*=pow(1.-glass.g,2.);
    }
  #endif
  vec3 color=stormColor;
  for(int i=0;i<6;i++){
    vec3 delta=stormLamps[i].xyz-hitPoint;
    color+=stormGlow[i]*stormLamps[i].w/(1.+dot(delta,delta));
  }
  if(stormStyle.w>.5&&stormNoise(hitPoint.xz*1.024+stormTime*.18)>.7)color=vec3(3.76);
  gl_FragColor=vec4(color,alpha);
}
`;function ee(n){const c=new W,d=[],s=new P({side:j,toneMapped:!1,uniforms:{opacityGlass:{value:0}},vertexShader:`varying float zGlass;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        zGlass=-p.z;
        gl_Position=projectionMatrix*p;
      }`,fragmentShader:`varying float zGlass;
      uniform float opacityGlass;
      void main(){gl_FragColor=vec4(1./max(.001,zGlass),opacityGlass,0.,1.);}`});n.traverseVisible(o=>{const i=o.material;if(!o.isMesh||o.isSkinnedMesh||o.isInstancedMesh||!(i!=null&&i.transparent)||i.isShaderMaterial||i.opacity>=.98||i.opacity<.08||i.alphaTest>0)return;const a=new F(o.geometry,s);a.matrixAutoUpdate=!1,a.onBeforeRender=()=>{s.uniforms.opacityGlass.value=i.opacity,s.uniformsNeedUpdate=!0},d.push([o,a]),c.add(a)});const r=new T(1,1,{type:_}),e=new M;return{texture:r.texture,draw(o,i){for(const[x,u]of d)u.visible=x.visible,u.matrix.copy(x.matrixWorld),u.matrixWorldNeedsUpdate=!0;const a=o.r,v=a.getClearAlpha();a.getClearColor(e),r.setSize(o.w,o.h);try{a.setClearColor(0,0),a.setRenderTarget(r),a.clear(),d.length&&a.render(c,i)}finally{a.setClearColor(e,v)}},dispose(){r.dispose(),s.dispose(),c.clear()}}}function te(n,c,d,s){const r=Z(d),e=["EP","CU","CR"].includes(s)?ee(d):null,o=new T(1,1,{depthBuffer:!1,type:_}),i=[];c.traverseVisible(l=>{(l.isPointLight||l.isSpotLight)&&i.push(l)});const a={stormRoof:r.map,stormOrigin:new N,stormSize:new N,stormND:n.rtND.texture,stormCamera:new U,stormLens:new C,stormSky:new C,stormFilm:new C,stormHaze:new L,stormDust:new N,stormColor:new L,stormDetail:new N,stormTime:0,stormWind:new C,stormStyle:new C,stormSource:null,stormGlass:e==null?void 0:e.texture,stormLamps:Array.from({length:6},()=>new C(0,0,0,0)),stormGlow:Array.from({length:6},()=>new M(0))},v=Object.fromEntries(Object.entries(a).map(([l,p])=>[l,{value:p}])),x={uniforms:v,depthWrite:!1,depthTest:!1,toneMapped:!1},u=new P({...x,defines:s==="ITT"?{SCREE:1}:s==="BL"?{MAPLE:1}:{},vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:$}),f=new P({...x,defines:s==="EP"?{PANES:1,TRELLIS_RAIN:1}:e?{PANES:1}:["PH","BSL"].includes(s)?{COAST:1}:{},vertexShader:K,fragmentShader:Q,transparent:!0}),y=new W,h=new F(J(),f);h.frustumCulled=!1,y.add(h);function w(l,p,k,t,g,G){const m=a,b=p.projectionMatrix.elements;if(r.move(p.position,m.stormOrigin),m.stormSize.set(n.w,n.h),m.stormCamera.copy(p.matrixWorld),m.stormLens.set(b[0],b[5],b[8],b[9]),m.stormSky.set(t.rain,t.sun,+t.heavy,t.stars),m.stormHaze.fromArray(t.haze),m.stormDust.set(t.climateFog,+t.snow),m.stormFilm.set(t.damp,t.mode,+(g.Downpour_PUDDLE_VOXELIZATION??!0),g.Downpour_Puddle_Size??1),m.stormDetail.set(+!!g.Downpour_RAIN_SPLASH_EFFECT,+!!g.Downpour_SNOWY_WORLD),m.stormColor.fromArray(t.color),t.flow?m.stormWind.set(...t.flow,4):m.stormWind.set(g.Downpour_RAIN_WIND_X??0,g.Downpour_RAIN_WIND_Z??0,g.Downpour_RAIN_DISTURBANCE??0,t.wind),m.stormStyle.set(+t.snow,t.opacity,+t.improved,+t.glitter),v.stormTime.value=G,v.stormSource.value=l,t.opacity>0&&(e==null||e.draw(n,p)),o.setSize(n.w,n.h),k.call(n,u,o),t.opacity>0){i.sort((z,S)=>S.intensity-z.intensity);for(let z=0;z<Math.min(6,i.length);z++){const S=i[z],A=S.matrixWorld.elements;m.stormLamps[z].set(A[12],A[13],A[14],S.visible?Math.min(12,1.5*Math.sqrt(Math.max(0,S.intensity))):0),m.stormGlow[z].copy(S.color)}h.geometry.instanceCount=t.snow?16500:t.improved?48e3:24e3;const D=n.r,I=D.autoClear;try{D.autoClear=!1,D.setRenderTarget(o),D.render(y,p)}finally{D.autoClear=I}}return o.texture}return{paint:w,dispose(){e==null||e.dispose(),y.clear();for(const l of[r,o,u,f,h.geometry])l.dispose()}}}function ae(n,c,d,s,r){let e,o,i,a,v;function x(){v!==void 0&&(r.object.visible=v,v=void 0)}function u(){x(),e==null||e.dispose(),e=null}return{get active(){return!!e},begin(f,y,h,w,l,p,k=!1){if(!n.params.enabled||!f.enabled||!f.downpourActive||y.userData.strandDive||y.userData.bayDive){u();return}const t=Date.UTC(w.getFullYear(),w.getMonth(),w.getDate())/864e5;o=Y(s,f,h,t,y.position.y),o.wind===1&&(p!=null&&p.outdoor)&&q(s,f)&&(o.flow=X(p,k)),i=f,a=l,e??(e=te(n,c,d,s)),r!=null&&r.object&&(v=r.object.visible,r.object.visible=!1)},finish(f,y,h,w){const l=f.tComp.value;try{return f.tComp.value=e.paint(l,y,h,o,i,a),w()}finally{f.tComp.value=l}},end:x,dispose:u}}export{ae as downpour};
