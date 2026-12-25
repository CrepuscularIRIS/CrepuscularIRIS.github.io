import{a3 as y}from"./WorldCanvas-TD1WdZ26.js";import{a9 as x}from"./index-wv5RTnng.js";const C=[0,1,.25],L=[.5,.7,1],g=[1,.5,1],D=[.9,.3,.9],b=[1,.25,1],H=[[C,L],[C,L],[[1,0,0],[1,.5,.7]],[b,[.25,.25,1]],[g,L],[g,L],[[1,.1,0],[1,1,.25]],[[1,1,1],[1,0,0]],[[1,1,0],[.1,.5,1]],[b,C],[[1.2,.84,1.2],D],[C,D],[[2,.8,0],[1,.5,0]]];function G(t,e){let o=y(t);o=Math.imul(o^o>>>16,2146121005),o=Math.imul(o^o>>>15,2221713035),o=(o^o>>>16)>>>0;const[r,c]=H[o%H.length];return{bottom:r,top:c,visible:e===3||e===2&&o%5===1}}function z(){const t=new Uint8Array(65536);let e=181;const o=Array.from({length:1024*2},()=>(e=Math.imul(1664525,e)+1013904223>>>0,e/4294967296));for(let r=0;r<t.length;r++){const c=r%256/8,h=Math.floor(r/256)/8;let S=1;for(let n=Math.floor(h)-1;n<=Math.floor(h)+1;n++)for(let a=Math.floor(c)-1;a<=Math.floor(c)+1;a++){const l=2*((a+32)%32+32*((n+32)%32));S=Math.min(S,(a+o[l]-c)**2+(n+o[l+1]-h)**2)}t[r]=Math.round(255*Math.sqrt(S))}return t}const q=`
uniform vec4 phLower,phUpper;
uniform sampler2D phCurtain;
vec3 phLights(vec3 ray){
  if(phLower.w<=0.||ray.y<=.049)return vec3(0.);
  float start=1./ray.y;
  float stepKm=(min(3.*start,20./max(.001,length(ray.xz)))-start)/64.;
  if(stepKm<=0.)return vec3(0.);
  vec3 colour=vec3(0.);
  for(int i=0;i<64;i++){
    vec3 at=ray*(start+(float(i)+.5)*stepKm);
    float h=clamp((at.y-1.)*.5,0.,1.);
    float r=length(at.xz);
    vec2 cell=.03*phUpper.w*at.xz;
    float a=textureLod(phCurtain,cell+vec2(.0035,.0005)*uDeckClock,0.).r;
    float b=textureLod(phCurtain,cell-vec2(.0008,.0056)*uDeckClock,0.).r;
    float fade=(1.-pow(r*.05,3.))*(1.-exp2(-r));
    float volume=max(0.,a+b-1.)*pow(1.-h,3.)*min(40.*h,1.);
    colour+=mix(phLower.rgb,phUpper.rgb,h*(2.-h))*fade*volume;
  }
  return colour*phLower.w*stepKm;
}
`,k={"beach-1":[.89,.47,230],"luxury-house-1":[.78,.58,510],"goodboat-corridor-1":[.33,.82,890]},p=t=>Math.min(1,Math.max(0,t)),m=(t,e,o)=>p((t-e)/(o-e)),w=t=>t*(2-t);function v(t){let e=t*.1031%1;return e*=e+33.33,2*e*e%1}function B(t){const e=Math.floor(t),o=t-e;return v(e)+(v(e+1)-v(e))*o*o*(3-2*o)}function K(t,e,o,r){const[c,h,S]=k[t],n=U=>e["Squall_"+U]??e["wind_PH_"+U],a=n("RANDOM_WEATHER_VARIATION"),l=(S+o)*1.61803398875/600,i=(U,P,W)=>a?B(P+l*W*n("WEATHER_"+U+"_VARIATION_SPEED")):.5,I=p(1-Math.abs(r-355)/125),M=p(1-Math.min(r,1440-r)/300),f=+n("BIOME_WEATHER_VARIATION"),u=p((i("TEMPERATURE",2.5,.37)-.2*(I+M))*(1+f*.1*(c-.6))+n("WEATHER_TEMPERATURE_BIAS")),E=p((.2+.6*i("HUMIDITY",46.618,.37))*(1+f*.1*(h+.2))+n("WEATHER_HUMIDITY_BIAS")),T=p(i("WIND",83.236,.5)+n("WEATHER_WIND_BIAS")),d=w(m(1-u,.5,1))*w(1-T),A=(1-.15*m(u,.6,1))*E*(.4+.5*E)+.3*d**2,_=.1*(1+T),s=p(A-.1*_)*e.lowCover,R=p(A+_)*e.lowCover,N=m(u,.5,1)*m(E,.3,.9)*T**2,O=p(1.5*w(w(N))*(1-m(.66*s+.33*R,.45,.5)));return{t:u,humid:E,wind:T,sheet:d,a:s,b:R,blend:O,localTemp:c,localHumidity:h}}function Z(){const t={phCurtain:{value:null},phMap:{value:null},phHistory:{value:null},phMask:{value:null}};for(const e of["Lower","Upper","Mode","Wind","Cloud","Tower","Samples","Planes","Cells","BlockLight","BlockWind"])t["ph"+e]={value:new x};return t}function j(t,e,o,r,c,h,S){var _;const n=s=>o["Squall_"+s],a=s=>n("BLOCKY_CLOUDS_"+s),l=s=>n("CLOUDS_CUMULUS_CONGESTUS_"+s),i=K(e,o,r,c),I=s=>s*Math.PI/180,M=I(o.lowAngle),f=I(a("WIND_ANGLE")),u=n("BLOCKY_CLOUDS");let E=0;if(t.phLower.value.w=0,!(o.starwakeActive&&[2,3,4].includes(o.starProfile))&&!u&&e==="goodboat-corridor-1"&&((_=h.uCustomSky)!=null&&_.value)){const s=n(n("snow")?"AURORA_SNOW":"AURORA_NORMAL"),{bottom:R,top:N,visible:O}=G(S,s);O&&(E=h.uTwilight.value.z),t.phLower.value.set(...R,E*n("AURORA_BRIGHTNESS")),t.phUpper.value.set(...N,n("AURORA_FREQUENCY"))}const d=!u&&o.low&&n("CLOUDS_CUMULUS_PRECOMPUTE_LOCAL_COVERAGE");t.phMode.value.set(+u,+d,n("CLOUDS_CUMULUS_CONGESTUS")?i.blend:0,u?0:E*(n("AURORA_CLOUD_LIGHTING")??0)),t.phWind.value.set(Math.cos(M)*o.lowWind*.001,Math.sin(M)*o.lowWind*.001,o.lowSize,i.wind),t.phCloud.value.set(i.a,i.b,i.sheet,i.humid);const A=l("ALTITUDE")*.001;t.phTower.value.set(A,A*l("THICKNESS"),l("SIZE"),l("COVERAGE")),t.phSamples.value.set(o.Squall_towerSamples,l("LIGHTING_STEPS"),l("AMBIENT_STEPS"),l("DETAIL_STRENGTH")),t.phPlanes.value.set(a("ALTITUDE"),a("ALTITUDE_2"),a("THICKNESS"),+a("LAYER_2")),t.phCells.value.set(a("SIZE"),a("DENSITY"),a("ROUNDNESS")*.5,a("SHARPNESS")*.5),t.phBlockLight.value.set(a("BRIGHTNESS"),a("BOTTOMLIGHT"),+a("ATMOSPHERIC_SCATTERING"),a("LIGHTING_STEPS")),t.phBlockWind.value.set(Math.cos(f)*a("WIND_SPEED"),Math.sin(f)*a("WIND_SPEED"),a("PRIMARY_STEPS"),0)}export{K as a,z as c,q as m,Z as o,j as s};
