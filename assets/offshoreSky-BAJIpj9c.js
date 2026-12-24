import{m}from"./offshoreWeather-DtljSXhq.js";function k(){const s=new Uint8Array(65536);let l=1173;const a=new Float32Array(256*256);for(let e=0;e<a.length;e++)l=Math.imul(1664525,l)+1013904223>>>0,a[e]=l/4294967296;function t(e,o,h){const r=Math.floor(e),p=Math.floor(o),i=(u,d)=>a[(u+h)%h+256*((d+h)%h)],c=e-r,f=o-p;return(i(r,p)*(1-c)+i(r+1,p)*c)*(1-f)+(i(r,p+1)*(1-c)+i(r+1,p+1)*c)*f}for(let e=0;e<256;e++)for(let o=0;o<256;o++){const h=t(o/8,e/4,32)*.48+t(o/4,e/2,64)*.34+t(o/2,e,128)*.18;s[e*256+o]=h>.531?255:0}return s}const v=`
uniform vec4 phMode,phCloud,phWind,phTower,phSamples;
uniform vec4 phPlanes,phCells,phBlockLight,phBlockWind;
uniform sampler2D phMask,phMap;
float phRamp(float x){return clamp(x,0.,1.);}
float phSoft(float f){return f*(2.-f);}
float phCover(vec2 p){
  p=(p+phWind.xy*uDeckClock)/phWind.z;
  float a=seaNoise(vec3(p*.064,15.5)),b=seaNoise(vec3(p*.864,26.5));
  float cu=phRamp(1.-(1.-b)/max(.0001,mix(phCloud.x,phCloud.y,a)));
  float st=smoothstep(.9-phCloud.x,1.,2.*a*phCloud.y)*(.5+phRamp((b-.3)/.3));
  return mix(cu,st/(1.+st),phCloud.z);
}
vec2 phCoverageUV(vec2 relative){
  vec2 p=relative/75.;
  return .5+.5*p/(.2+.8*length(p));
}
float phMaskAt(vec2 pos,float h,float shift){
  vec2 p=(abs(pos+3000.+shift)+uDeckClock*phBlockWind.xy)*(256./(5000.*phCells.x))+.5;
  vec2 corner=smoothstep(.5-phCells.z,.5+phCells.z,fract(p));
  float mask=textureLod(phMask,(floor(p)+corner+.5)/256.,0.).r;
  mask*=phRamp(h/phCells.z)*phRamp((1.-h)/phCells.z);
  // At maximum sharpness the two transition thresholds coincide.
  float opacity=phCells.w>=.5?step(.5,mask):phRamp((mask-phCells.w)/(1.-2.*phCells.w));
  return opacity*phCells.y;
}
`,x=`
float phCumulus(vec3 p,float h,CloudBank bank){
  vec2 relative=p.xz-cameraPosition.xz*(.001*uDeckClimate.x);
  float cover;
  if(phMode.y>.5){
    vec2 uv=phCoverageUV(relative);
    if(any(greaterThan(abs(uv-.5),vec2(.5))))return 0.;
    cover=textureLod(phMap,uv,0.).r;
  }else cover=phCover(p.xz);
  float thickness=.5+.5*smoothstep(.4,.6,dot(phCloud.xy,vec2(.25,.75)));
  h*=.8/thickness;
  if(h>=1.)return 0.;
  float bulk=cover-smoothstep(.2,1.,h)*(.6-.3*phCloud.z);
  bulk*=smoothstep(0.,.2,h);
  if(bulk<=0.)return 0.;
  vec3 w=vec3(phWind.x,0.,phWind.y)*uDeckClock;
  vec2 erosion=vec2(seaNoise((p+1.2*w)*2.4),seaNoise((p+1.4*w)*9.6));
  float tear=phRamp((phWind.w-.66)/.24)*(1.-phCloud.z);
  vec2 power=mix(vec2(.33,.40)*(1.+.5*tear),vec2(.07,.1),vec2(phCloud.z*phCloud.z,phCloud.z));
  power.y*=.60+.20*smoothstep(.85,1.,1.-h)-.35*smoothstep(.05,.5,h);
  bulk=max(0.,bulk-bank.wind.z*dot(power,erosion*erosion)*phSoft(phRamp(1.-bulk)));
  return (bulk+bulk*4.)/(1.+bulk*4.)*(.1+.9*smoothstep(.2,.7,h));
}
// All distances here are in km. Use the stable expansion of the radial
// altitude so that subtraction of Earth's radius doesn't lose small heights.
float phAltitude(vec3 p){
  float excess=dot(p,p)+12742.*p.y;
  return excess/(6371.+sqrt(max(0.,6371.*6371.+excess)));
}
float phPillar(float broad,float h,float distanceFraction){
  float threshold=.75-.15*phRamp(phMode.z*phTower.w);
  float mass=phRamp((sqrt(max(0.,broad))-threshold)/(1.-threshold));
  float taper=phRamp((h-.3)/.7);
  float dome=1.5*mass*mass-taper*taper*(1.-.2*phMode.z);
  return dome*smoothstep(0.,.1,h)*smoothstep(0.,.1,1.-h)
    *(4.*distanceFraction*(1.-distanceFraction))*phRamp(phMode.z/.3);
}
float phTowerMass(vec3 pos){
  float f=(length(pos.xz)-30.)*.05;
  float h=(phAltitude(pos)-phTower.x)/phTower.y;
  if(h<=0.||h>=1.||f<=0.||f>=1.)return 0.;
  pos.xz+=cameraPosition.xz*(.001*uDeckClimate.x);
  vec2 wave=pos.xz+phWind.xy*(uDeckClock+50.*h*h);
  vec2 location=wave*(.096/phTower.z);
  float large=.76*seaNoise(vec3(location,8.5))+.24*seaNoise(vec3(location*2.71,32.5));
  float n=phPillar(large,h,f);
  if(n<=0.)return 0.;
  vec3 flow=vec3(phWind.x,0.,phWind.y)*uDeckClock;
  float a=seaNoise((pos+.2*flow)*.52),b=seaNoise((pos+.4*flow)*2.15);
  float ragged=.8+.2*smoothstep(.85,1.,1.-h)-.35*smoothstep(.05,.5,h);
  float edge=phRamp(1.-n);
  n-=7.*phSamples.w*edge*edge*a*a*a*h*h;
  n-=.2*phSamples.w*b*b*phSoft(phRamp(1.-n))*phSoft(phSoft(phRamp(ragged+.5*h*h)));
  n=phRamp(n);
  float top=2.+8.*h,rise=phRamp(2.*h);
  return n*(1.+top)/(1.+n*top)*rise*rise;
}
float phBlockMass(vec3 pos,float base,float shift){
  float h=(pos.y-base)/phPlanes.z;
  if(h<=0.||h>=1.)return 0.;
  return phMaskAt(pos.xz,h,shift);
}
float phPath(vec3 p,vec3 dir,float count,bool block,float base,float shift){
  float delta=(block?phPlanes.z:.1*phTower.y)/count;
  float sum=0.;
  for(int i=0;i<12;i++){
    if(float(i)>=count)break;
    delta*=block?1.2:2.;
    vec3 q=p+dir*(.5*delta);
    sum+=delta*(block?phBlockMass(q,base,shift):phTowerMass(q));
    p+=dir*delta;
  }
  return sum;
}
float phBlockExtinction(){
  return .66+.34*smoothstep(0.,.3,abs(uSunDir.y));
}
float phStreetShadow(vec3 at,vec3 light){
  float depth=0.;
  at.y+=64.;
  for(int i=0;i<2;i++){
    if(i==1&&(phPlanes.w<.5||phPlanes.x==phPlanes.y))break;
    float base=i==0?phPlanes.x:phPlanes.y;
    vec3 start=at+light*max(0.,(base-at.y)/light.y);
    depth+=phPath(start,light,phBlockLight.w,true,base,3000.*float(i));
  }
  return (1.-exp(-depth*phBlockExtinction()))*uDeckClimate.y*smoothstep(.04,.14,light.y);
}
`,b=`
float phLobe(float mu,float g){
  float v=max(.00001,1.+g*g-2.*g*mu);
  return (1.-g*g)/(v*sqrt(v));
}
vec2 phScatter(float mu,float density,vec3 depth,float bounce,bool block){
  float energy=1.,attenuation=1.;
  float forward=5200./((2600.*(1.-mu)+1.)*log(5201.));
  float phase=block?.7*forward+.3*phLobe(mu,-.2):.8*max(forward,phLobe(mu,.8))+.2*phLobe(mu,-.2);
  float facing=.5+.5*mu;
  float powder=mix(6.2831853*density/(2.*density+.15),1.,.8*facing*facing);
  vec3 g=pow(vec3(.6,.9,.3),vec3(1.+depth.x));
  vec2 sum=vec2(0.);
  for(int i=0;i<8;i++){
    vec3 e=exp(-depth*attenuation);
    sum+=energy*vec2(phase*e.x+bounce*e.z,e.y);
    energy*=block?.5:.55*mix(1.064/1.264,1.,facing)*powder;
    attenuation*=block?.5:.4;
    g*=block?.8:.5;
    phase=.65*phLobe(mu,g.x)+.1*phLobe(mu,g.y)+.25*phLobe(mu,-g.z);
    powder=mix(powder,sqrt(powder),.5);
  }
  return sum*(block?5.*(1.-exp2(-8.*density)):1.)*.07957747;
}
vec3 phSource(vec2 scatter,vec3 sun,float mu){
  vec3 tint=mix(uBcLit,uBcWarm,(1.-smoothstep(.05,.52,sun.y))*.74*step(0.,uSunDir.y));
  vec3 lighting=tint*scatter.x*1.4+uBcShade*(scatter.y*2.4+.32);
  // The coast uses a different exposure from the source lighting LUTs.
  return lighting/(1.+.32*max(lighting.r,max(lighting.g,lighting.b)));
}
vec4 phSlab(vec3 d,vec3 sun,float base,float shift){
  vec3 eye=cameraPosition+vec3(0.,64.,0.);
  float enter=max(0.,(base-eye.y)/d.y);
  float farSide=(base+phPlanes.z-eye.y)/d.y;
  if(farSide<=enter)return vec4(0.,0.,0.,1.);
  float stride=min(512.,farSide-enter)/phBlockWind.z;
  float transmission=1.,moment=0.,weights=0.;
  vec3 result=vec3(0.);
  float mu=clamp(dot(d,sun),-1.,1.);
  float coeff=phBlockExtinction();
  for(int i=0;i<64;i++){
    if(float(i)>=phBlockWind.z||transmission<.075)break;
    float distanceAlong=enter+(float(i)+.5)*stride;
    vec3 p=eye+d*distanceAlong;
    float h=(p.y-base)/phPlanes.z;
    float n=phBlockMass(p,base,shift);
    if(n<=.00001)continue;
    float primary=phPath(p,sun,phBlockLight.w,true,base,shift);
    vec3 paths=vec3(primary,phPlanes.z*(1.-h),phPlanes.z*h);
    vec2 scatter=phScatter(mu,n,coeff*paths,phBlockLight.y,true);
    float loss=1.-exp(-n*coeff*stride);
    result+=loss*transmission*phSource(scatter,sun,mu)*mix(.8,1.25,smoothstep(0.,1.,h));
    transmission*=1.-loss;
    moment+=n*distanceAlong;
    weights+=n;
  }
  float fade=exp(-.002*moment/max(weights,.00001));
  vec3 warmth=mix(vec3(1.),vec3(1.,.66,.5),phBlockLight.z*(1.-fade));
  return vec4(result*phBlockLight.x*fade*warmth,mix(1.,transmission,fade));
}
vec4 phBlocks(vec3 d,vec3 sun){
  bool pair=phPlanes.w>.5&&phPlanes.x!=phPlanes.y;
  bool swapOrder=pair&&phPlanes.x>phPlanes.y;
  vec4 a=phSlab(d,sun,swapOrder?phPlanes.y:phPlanes.x,swapOrder?3000.:0.);
  if(pair&&a.a>.001){
    vec4 b=phSlab(d,sun,swapOrder?phPlanes.x:phPlanes.y,swapOrder?0.:3000.);
    float through=pow(a.a,4.);
    a.rgb+=through*b.rgb;
    a.a*=mix(1.,b.a,through);
  }
  float alpha=1.-pow(a.a,4.);
  vec3 air=mix(uBcLit,uBcShade,.26);
  return vec4(a.rgb/max(alpha,.00001)+air*(a.a-1.+alpha),alpha);
}
float phCross(float y,float dy,float level){
  float b=(6371.+y)*dy;
  float c=(level-y)*(12742.+level+y);
  return max(0.,c/max(.00001,sqrt(max(0.,b*b+c))+b));
}
vec4 phTowers(vec3 eye,vec3 d,vec3 sun,float mu){
  float horizontal=max(length(d.xz),.00001);
  float nearSide=max(30./horizontal,phCross(eye.y,d.y,phTower.x));
  float farSide=min(50./horizontal,phCross(eye.y,d.y,phTower.x+phTower.y));
  if(farSide<=nearSide)return vec4(0.);
  float stride=(farSide-nearSide)/phSamples.x;
  vec3 sum=vec3(0.);
  float trans=1.;
  for(int i=0;i<80;i++){
    if(float(i)>=phSamples.x||trans<.075)break;
    vec3 p=vec3(0.,eye.y,0.)+d*(nearSide+(float(i)+.5)*stride);
    float n=phTowerMass(p);
    if(n<.00001)continue;
    float direct=phPath(p,sun,phSamples.y,false,0.,0.);
    float ambient=phPath(p,vec3(0.,1.,0.),phSamples.z,false,0.,0.);
    float relative=phAltitude(p)-phTower.x;
    vec3 paths=vec3(direct,ambient,max(0.,relative));
    vec2 scatter=phScatter(mu,n,paths*26.4,max(0.,sun.y)*.127324,false);
    float loss=1.-exp(-80.*stride*n);
    vec3 glow=phSource(scatter,sun,mu)+uBcLit*(.12+.17*phRamp(relative/phTower.y));
    sum+=trans*loss*glow;
    trans*=1.-loss;
  }
  float alpha=1.-trans;
  float air=1.-exp(-nearSide*.0029*uDeckClimate.z);
  return vec4(mix(sum/max(.00001,alpha),mix(uBcShade,uBcLit,.65),air),alpha);
}
vec4 phDecks(vec3 d,vec3 sun){
  if(phMode.x>.5)return phBlocks(d,sun);
  vec3 eye=cameraPosition*(.001*uDeckClimate.x);
  float mu=clamp(dot(sun,d),-1.,1.);
  vec4 lo=deckVolume(uBanks[0],eye,d,sun,max(0.,mu));
  vec4 mid=deckVolume(uBanks[1],eye,d,sun,max(0.,mu));
  vec4 ice=deckIce(eye,d,sun,max(0.,mu));
  vec4 tower=vec4(0.);
  if(phMode.z>.0001){
    tower=phTowers(eye,d,sun,mu);
    vec2 distanceTo=(vec2(uBanks[0].shape.x,uBanks[1].shape.x)-eye.y)/d.y;
    vec2 fade=clamp((distanceTo-22.5)/7.5,0.,1.);
    lo.a*=1.-tower.a*fade.x;
    mid.a*=1.-tower.a*fade.y;
  }
  float a=uBanks[0].shape.x,b=uBanks[1].shape.x,c=uDeckSheet.x;
  if(a>b){float y=a;a=b;b=y;vec4 temp=lo;lo=mid;mid=temp;}
  vec4 cloud=c<a?deckOver(ice,deckOver(lo,mid)):
    c<b?deckOver(lo,deckOver(ice,mid)):deckOver(lo,deckOver(mid,ice));
  cloud=deckOver(cloud,tower);
  cloud.rgb+=.19*phMode.w*mix(phLower.rgb,phUpper.rgb,.3)*(.28+.72*exp(-4.*abs(d.y-.22)));
  return cloud;
}
`;function n(s,l,a){const t=s.indexOf(l);if(t<0)throw Error("Missing coastal shader section "+l);return s.slice(0,t)+a+`
`+s.slice(t)}function g(s,l=!1){let a=n(s,"float deckDensity(",v+x);a=n(a,"vec2 drift=p.xz-","if(phMode.x<.5&&b.pattern.z==0.)return phCumulus(p,h,b);"),a=n(a,"vec3 at=world*(.001*uDeckClimate.x);","if(phMode.x>.5)return phStreetShadow(world,light);");const t=a.indexOf("vec4 layeredClouds(vec3 d){"),e=a.indexOf("  cloud.a*=",t);if(t<0||e<0)throw Error("Missing marine dome");const o=l?`
  vec4 clip=phProject*vec4(d,0.);
  vec2 uv=clip.xy/max(.00001,clip.w)*.5+.5;
  if(phTemporal>.5&&phMode.x<.5&&clip.w>0.&&distance(cameraPosition,phViewer)<.001&&all(equal(uv,clamp(uv,0.,1.)))){
    vec4 cached=textureLod(phHistory,uv,0.);
    cloud=vec4(cached.rgb/max(.00001,cached.a),cached.a);
  }else `:"";return a.slice(0,t)+m+b+(l?`
uniform sampler2D phHistory;
uniform mat4 phProject;
uniform float phTemporal;
uniform vec3 phViewer;
`:"")+`
vec4 layeredClouds(vec3 d){
  if(d.y<.018)return vec4(0.);
  vec4 cloud;
  ${o}cloud=phDecks(d,normalize(bcLight()));
`+a.slice(e).replace("light+=night*nightCurtain(d);","light+=night*nightCurtain(d)+phLights(d);").replace("float swOcclusion=0.;","float swOcclusion=clamp(length(phLights(d)),0.,1.);")}export{k as b,g as o,v as w};
