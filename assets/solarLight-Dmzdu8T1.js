import{b2 as Y,av as g,V as T,aV as j}from"./index-B_hssQgy.js";import{o as F}from"./WorldCanvas-CwpRuNoz.js";import{s as X,o as W}from"./sceneHours-BmMCDglZ.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const V=`
uniform float cbAdapt;
uniform vec4 cbMode,cbLow,cbHigh,cbWind,cbVolume,cbNoise,cbPaint,cbTint,cbGrade,cbShade,cbShadow;
float cbPainted(vec2 pos,float alt,vec2 wind,float rounding){
  if(cbMode.x==50.)return step(.54,airNoise(vec3(floor((pos-wind)/12.)+.5,5.5)));
  vec2 p=(pos-wind+64.*alt*(cbWind.x==1.?vec2(0.,1.):vec2(1.,0.)))*cbPaint.x;
  vec2 c=(cbPaint.w>.5?p:p.yx)+.5;
  vec2 cell=abs(c)+1.;
  vec2 corner=smoothstep(.5-rounding,.5+rounding,fract(cell));
  vec2 uv=(floor(cell)+corner-.5)*sign(c);
  // Three independently generated fields in the 64³ weather tile.
  float broad=airNoise(vec3(uv*.25,6.5));
  float detail=airNoise(vec3(uv,19.5));
  if(cbPaint.z==1.)return step(.5,.71*broad+.29*detail);
  if(cbPaint.z==2.)return .54*detail+.46*airNoise(vec3(uv*.5,12.5));
  return .83*broad+.17*detail;
}
float cbMass(vec3 p,vec4 deck,bool upper,float rounding){
  float y=(p.y-deck.x)/max(.01,deck.y);
  if(abs(y)>=1.)return 0.;
  float rim=y*y;rim*=rim;rim*=rim;
  vec2 wind=(cbWind.x==1.?vec2(1.,0.):vec2(0.,1.))*uWindTime*cbWind.y*(upper?cbWind.z:1.);
  if(cbMode.x!=3.){
    float n=cbPainted(p.xz,deck.x,wind,rounding);
    return smoothstep(.25,.72,n-.5*rim);
  }
  float size=upper?cbVolume.y:cbVolume.x;
  vec3 w=vec3(wind.x,0.,wind.y)*(.0006*192.*size*(upper?3.:1.));
  if(cbWind.w>0.){
    w*=.2;
    p=floor(p/cbWind.w)*cbWind.w;
  }
  float freq=cbNoise.w*192.*size;
  vec3 point=p*freq;
  float amp=1.,sum=0.,weight=0.;
  for(int i=0;i<5;i++){
    if(float(i)>=cbNoise.x)break;
    sum+=amp*airNoise(point-w);
    weight+=amp;
    point=point*3.+11.;
    w*=cbWind.w>0.?3.:.5;
    amp*=cbNoise.y;
  }
  float field=sum/max(weight,.01);
  float fullness=(.8+.1*max(y,0.)+cbVolume.z*solRain)*deck.w*cbVolume.w;
  return clamp(8.*(field*field*cbNoise.z*fullness-.25-.2*rim),0.,1.);
}
`,Z=`
vec2 cbSpan(vec4 deck,vec3 eye,vec3 ray){
  if(deck.z<=0.)return vec2(0.);
  float slope=abs(ray.y)<1.e-5?(ray.y<0.?-1.e-5:1.e-5):ray.y;
  float t=(deck.x-eye.y)/slope,h=deck.y/abs(slope);
  return clamp(vec2(t-h,t+h),0.,cbMode.w);
}
vec4 cbMarch(vec4 deck,bool upper,vec2 span,vec3 eye,vec3 d){
  if(span.y<=span.x)return vec4(0.);
  float stride=(span.y-span.x)/cbMode.z;
  float mu=clamp(dot(d,uKey),0.,1.);
  float glint=pow(mu,12.)*.36+pow(mu,84.)*.89;
  float softness=cbPaint.y;
  float plain=step(49.,cbMode.x);
  vec4 sum=vec4(0.);
  float radial=cbGrade.z*clamp((deck.x-eye.y)/deck.y,0.,1.);
  for(int i=0;i<30;i++){
    if(float(i)>=cbMode.z||sum.a>.993)break;
    float t=span.x+(float(i)+.5)*stride;
    vec3 p=eye+t*d;
    float rho=cbMass(p,deck,upper,softness);
    if(rho<.002)continue;
    float h=clamp(.5+.5*(p.y-deck.x)/deck.y,0.,1.);
    if(cbShade.x>.5)h=1.-h;
    float grade=pow(max(.0001,h),cbShade.y);
    vec3 stepL=deck.y*uKey;
    float depth=.65*cbMass(p+.21*stepL,deck,upper,softness)
               +1.28*cbMass(p+.68*stepL,deck,upper,softness)
               +1.82*cbMass(p+1.32*stepL,deck,upper,softness);
    float scattering=(.62+glint)*exp(-depth)+.24*exp(-.38*depth)+.14*exp(-.12*depth);
    float halo=1.-smoothstep(0.,375.,length((d-uKey)*t));
    float edge=0.;
    if(cbMode.x==1.&&cbShade.z>0.){
      vec3 offset=d*(.02*cbShade.z*deck.y);
      edge=max(0.,rho-cbMass(p+offset,deck,upper,softness));
    }
    vec3 ambient=uDarkCloud*cbGrade.y*(.64+.56*grade)*(1.-.25*solRain);
    vec3 direct=uLitCloud*cbGrade.x*(scattering*(.55+.45*grade)+.52*radial*halo+edge);
    vec3 radiance=mix(ambient+direct,mix(uDarkCloud,uLitCloud,.72),plain);
    float a=1.-exp(-rho*min(9.,stride*2.1/deck.y));
    sum+=(1.-sum.a)*a*vec4(radiance,1.);
  }
  float fade=1.-smoothstep(.38,1.,span.x/cbMode.w);
  float reach=mix(cbGrade.w,1.,plain);
  fade*=mix(smoothstep(.0,.11,abs(d.y)),1.,clamp(reach-1.,0.,1.));
  fade*=1.-cbShade.w*(1.-smoothstep(15.,110.,span.x));
  return sum*(fade*deck.z*min(1.,reach));
}
vec3 cbSky(vec3 clear,vec3 d){
  if(cbMode.x==0.)return clear;
  vec3 eye=cameraPosition+vec3(0.,64.,0.);
  vec2 a=cbSpan(cbLow,eye,d),b=cbSpan(cbHigh,eye,d);
  vec4 low=cbMarch(cbLow,false,a,eye,d),high=cbMarch(cbHigh,true,b,eye,d);
  vec4 result=a.x<=b.x?low+high*(1.-low.a):high+low*(1.-high.a);
  vec3 tint=cbTint.rgb;
  if(cbTint.w>0.){
    vec2 uv=d.xz*(.35*cbTint.w)/(abs(d.y)+length(d.xz));
    float t=uWindTime*.05;
    float angle=t+dot(uv,vec2(sin(t),cos(t)));
    vec3 wave=cos(angle-vec3(0.,2.0943951,4.1887902))*.5+.5;
    tint*=sqrt(normalize(wave*wave));
  }
  if(cbMode.x==50.)tint=vec3(1.);
  // Compress the HDR core before the city bloom pyramid spreads it across
  // the frame. A single gain preserves the hue of the late afternoon rim.
  vec3 light=clear*(1.-result.a)+tint*result.rgb;
  float peak=max(light.r,max(light.g,light.b));
  if(cbAdapt>0.)return light/(1.+peak*cbAdapt*smoothstep(.08,.66,d.y));
  float excess=max(0.,peak-.55);
  return light*((.55+excess/(1.+1.35*excess))/(.55+excess));
}
`;function Q(t,a){const i=t.indexOf("vec3 skyline(vec3 d)"),e=t.indexOf("if(y<.025)",i),s=t.indexOf(`
  }`,e);if(i<0||e<0||s<0)throw Error("Missing city cloud layer");return t.slice(0,i)+(a?"":`uniform float solRain;
`)+V+Z+t.slice(i,e)+"return cbSky(clear,d);"+t.slice(s)}const $=`
uniform vec3 uKey;
uniform float uWindTime,solRain;
${V}
float cbCast(vec3 world,vec4 deck,bool upper){
  float rise=deck.x-world.y;
  if(rise<=0.||deck.z<=0.)return 0.;
  vec3 projected=world+uKey*(rise/max(.025,uKey.y));
  float raw=cbMass(projected,deck,upper,cbShadow.y);
  return raw*deck.z*clamp(rise*.1,0.,1.);
}
float cbLight(vec4 geom){
  vec3 n=geom.xyz*2.-1.;
  if(dot(n,n)<.15||uKey.y<=.025)return 1.;
  vec3 pos=cameraPoint(vUv,geom.a);
  vec3 world=uCamPos+uCamRot*pos+vec3(0.,64.,0.);
  float incidence=max(0.,dot(uCamRot*normalize(n),uKey));
  if(cbShadow.x>.5){
    float grid=cbMode.x==3.?2.:1.;
    world=(floor(world/grid)+.5)*grid;
  }
  float one=cbCast(world,cbLow,false);
  float two=cbCast(world,cbHigh,true);
  float fade=cbShadow.w>0.?min(1.,length(pos)/cbShadow.w):1.;
  float cover=1.-(1.-one)*(1.-two);
  float shade=min(1.,.85*cover*min(1.,cbGrade.w)*cbShadow.z);
  return 1.-shade*fade*(.12+.51*incidence)*smoothstep(.025,.18,uKey.y);
}
`,J="if(i0>1e-6) col*=cbLight(c0);";function ee(t,a,i){const e=(_,N=1)=>a[t+"_"+_]??N,{style:s,alt:o,upper:c,two:r,ceiling:m}=Y(t,a),d=s===3,l=s===50,n=e("HIGH_QUALITY_CLOUDS",!1)?4:e("CLOUD_QUALITY"),h=_=>e("CLOUD_"+(d?"UNBOUND":"REIMAGINED")+"_LAYER2_"+_),v=e("CLOUD_STRETCH"),A=.01*e("CLOUD_UNBOUND_SIZE_MULT"),D=[0,11,16,18,20][n]*Math.max(.25,v*1.9-.9),b=d?D/Math.max(A,1):l?2:4.2*v,C=(d?D/v:b)*h("HEIGHT"),M=e("PIXELATED_UNBOUND_CLOUDS",0),k=a.solarActive?i.solAxis.y:i.solAxis.y/Math.max(.5,Math.hypot(i.solAxis.y,i.solTangent.y)),w=Math.max(0,Math.min(1,.5+k*8)),f=_=>{const N=_+"_MULTIPLIER",O=e("CLOUD_"+N),S=e("CLOUD_NIGHT_"+N),z=e("CLOUD_SUNSET_"+N);return S+(O+(z-O)*(1-i.solCycle.y)**2-S)*w**2},y=[0,1-w,w,1][e("CLOUD_SUN_MOON_SHADING",0)],p=l?1:n,x=r&&o!==c?e("CLOUD_"+(d?"UNBOUND":"REIMAGINED")+"_LAYER2_TRANSPARENCY",20)*.05:0,L=(1-w)*e("NIGHT_CLOUD_UNBOUND_REMOVE",0),E=s===1?1-L:1;return{check:!!s&&!l&&e("CLOUD_CLOSED_AREA_CHECK"),ceiling:m,shadows:!!s&&!l&&e("CLOUD_SHADOWS"),values:{cbAdapt:a.solarActive?1.6*i.solCycle.y**2:0,cbMode:new g(s,p,[0,8,14,22,30][p],l?4e3:4e3*e("CLOUD_RENDER_DISTANCE")),cbLow:new g(o,b,E,e("CLOUD_UNBOUND_AMOUNT")),cbHigh:new g(c,C,x*E,h("AMOUNT")),cbWind:new g(+e("CLOUD_DIRECTION",2),.01*e("CLOUD_SPEED_MULT"),e("CLOUD_LAYER2_SPEED_MULT"),M),cbVolume:new g(A,h("SIZE")*.1,e("CLOUD_UNBOUND_RAIN_ADD"),1-.65*L),cbNoise:new g(M?5:[0,2,4,4,5][n],M?.43:n===1?.6:.5,M?.92:[0,.95,1.14,1,1.05][n],n===1?6e-5:12e-5),cbPaint:new g(e("CLOUD_NARROWNESS",.07),e("CLOUD_ROUNDNESS",.125),e("CLOUD_TEXTURE",0),+e("ROTATE_REIMAGINED_CLOUDS_90_NEW",!1)),cbTint:new g(e("CLOUD_R")*.01,e("CLOUD_G")*.01,e("CLOUD_B")*.01,e("RAINBOW_CLOUD",0)),cbGrade:new g(f("LIGHT"),f("AMBIENT"),y,e("CLOUD_TRANSPARENCY")),cbShade:new g(+e("INVERTED_CLOUD_SHADING",!1),Math.max(0,.1*e("CLOUD_SHADING_AMOUNT",10)-(d?0:.2)),p>=2?e("REIMAGINED_CLOUDS_OUTLINE",0):0,0),cbShadow:new g(+e("PIXELATED_CLOUD_SHADOWS"),e("CLOUD_SHADOW_ROUNDNESS",.35),e("CLOUD_SHADOW_STRENGTH")*(d?1-L:1),10*e("CLOUD_SHADOW_FADE_DISTANCE",0))}}}function te(t){const a=[],i=new T(0,-1e3,0),e=new j(i,new T(0,1,0),.08,35);t.traverseVisible(o=>{var c,r,m,d;o.isMesh&&!((c=o.material)!=null&&c.transparent)&&((r=o.material)!=null&&r.depthWrite)&&!((d=(m=o.material)==null?void 0:m.uniforms)!=null&&d.uAirTop)&&a.push(o)});let s=!1;return o=>(i.distanceToSquared(o)>.0625&&(i.copy(o),s=e.intersectObjects(a,!1).length>0),+s)}function oe(t,a,i,e){var n;const s=(n=a==null?void 0:a.object)==null?void 0:n.material.uniforms.uAmt,o=s==null?void 0:s.value;let c,r,m;function d(h,v){if(c=h,!h){s&&(s.value=o),e.solRain&&(e.solRain.value=+!!a);return}c.shadows&&i&&!r&&(r=F(i,$,J,{...e,uWindTime:v.uWindTime,uKey:v.uKey}))}function l(h){if(!c)return;c.check&&(m??(m=te(t))),e.cbShade.value.w=c.check?m(h.position):0;const v=Math.max(0,h.position.y+64-c.ceiling);s&&(s.value=v>0?0:o),e.solRain.value=a?Math.max(0,1-v/20):0}return{apply:d,prepare:l,get composite(){return c!=null&&c.shadows?r:null},dispose(){r==null||r.dispose()}}}const K=`
uniform vec3 solAxis, solLight, solEclipse, solTangent;
uniform vec4 solDisc;  // style, horizon attenuation, rain visibility, texture highlights
uniform vec4 solCycle; // phase, noon, night, ACES
uniform vec4 solAir;   // sun and moon glare, rain desaturation, star density
uniform float solRain, solOriginal, solNight, solRoof;
const vec3 lunarTint=vec3(.38,.40,.50);
float solMask(float y){
  if(solDisc.y<.5)return pow(clamp(1.+y,0.,1.),8.);
  float t=clamp(1.+10.*y,0.,1.);
  return smoothstep(0.,1.,t*t);
}
float solNoise(vec2 cell){
  return fract(sin(dot(cell,vec2(12.9898,4.1414)))*43758.54953);
}
float solStars(vec3 d,float cosine,float visibility,float clock){
  if(solAir.w<.5||d.y<=0.)return 0.;
  vec2 p=d.xz/(d.y+.5*length(d.xz));
  vec2 q=floor((p+vec2(.006*clock,0.))*204.8)/1024.;
  float dots=solNoise(q)*solNoise(q+.1)*solNoise(q+.23);
  vec2 cut=solAir.w<1.5?vec2(.82,2.):solAir.w<2.5?vec2(.7,1.):
    solAir.w<3.5?vec2(.62,.75):vec2(.52,.55);
  float star=max(0.,dots-cut.x)*cut.y;
  float sky=min(1.,d.y*3.)*max(0.,1.-pow(1.002*abs(cosine),100.));
  return 40.*star*star*sky*(1.-solRain)*pow(1.-solCycle.y,8.)*(1.-.5*visibility);
}
vec3 solGlow(float cosine,float visibility){
  if((visibility>.5?cosine:-cosine)<=0.)return vec3(0.);
  float exponent=6.-3.*clamp(1000.*cosine,0.,1.);
  if(solDisc.z<.5)exponent*=1.-.75*solRain*solRain;
  float lobe=pow(abs(cosine),exponent);
  float glare=.0525*(1./(1.-.925*lobe)-1.);
  float scatter=mix(solAir.y,solAir.x,visibility)*pow(abs(2.*visibility-1.),4.);
  vec3 tint=mix(.3*lunarTint,vec3(1.5,.7,.3)+vec3(0.,.5,.5)*solCycle.y,visibility);
  tint=mix(tint,vec3(dot(tint,vec3(.299,.587,.114))),solAir.z*solRain);
  // Local skyglow passes through the low urban haze before reaching
  // street level. Keep the actual limb on the geometric horizon.
  float air=.28+.72*solMask(abs(solAxis.y)-solRoof);
  return tint*glare*scatter*air*(1.-solRain*(.8-.2*solDisc.z));
}
// Original 16x16 sky tiles. Sunlight catches a stepped gold rim. Craters and
// the terminator are anchored to the tile, including at the zenith.
vec3 solTile(vec3 sky,vec2 point,bool sun,float elevation,float visibility){
  vec2 p=(floor(8.*point)+.5)/8.;
  float edge=max(abs(p.x),abs(p.y));
  if(edge>1.)return sky;
  float grain=solNoise(p);
  vec3 tile;
  if(sun){
    float m=.94-.14*edge*edge+.044*grain;
    tile=vec3(m,m-.028,m-.09-.24*step(.84,edge));
    if(solDisc.w==1.||solDisc.w==3.){
      bool film=solCycle.w>.5;
      vec3 tint=film?vec3(1.2,.753,.54588):vec3(1.1,.55,0.);
      float light=pow(.45*dot(tile,tile),6.-5.*solRain);
      light*=(.25+.75*visibility*visibility+.5*solCycle.y)*(film?2.25:4.5);
      tile=light*mix(tint,vec3(.35),.75*solRain);
    }
  }else{
    float a=solCycle.x*.7853981634;
    float z=sqrt(max(0.,1.-p.x*p.x));
    if(z*cos(a)-p.x*sin(a)<=0.)return sky;
    tile=vec3(.88,.90,1.)*(.96-.24*edge-.28*step(.78,grain));
    if(solDisc.w>=2.)tile*=1.3*smoothstep(0.,1.,length(tile));
  }
  return mix(sky,tile*solMask(elevation),1.-solRain*(1.-.2*solDisc.z));
}
vec3 solSky(vec3 sky,vec3 ray,float clock){
  vec3 d=normalize(ray);
  float facing=clamp(dot(d,solAxis),-1.,1.);
  float visibility=clamp(.5+8.*solAxis.y,0.,1.);
  sky+=solGlow(facing,visibility)+lunarTint*solStars(d,facing,visibility,clock);
  if(abs(facing)<.99)return sky;
  bool sun=facing>0.;
  vec2 uv=vec2(dot(d,solTangent),dot(d,cross(solAxis,solTangent)));
  if(solDisc.x<1.5)return solTile(sky,uv/.061,sun,d.y,visibility);
  bool wide=solDisc.x<2.5;
  float q=clamp(1.-(1.-abs(facing))*(wide?400.:588.235),0.,1.);
  float weight=q*(2.-q)*(1.-solRain*solRain*(1.-.6*solDisc.z));
  if(sun){
    vec3 tint=solCycle.w>.5?vec3(1.,.698,.5451):vec3(.9,.5,.3);
    return mix(sky,25.*tint,weight*weight*solMask(solAxis.y));
  }
  weight=clamp((weight-.25)/.75,0.,1.)*solMask(-solAxis.y);
  float gain=4.;
  if(solCycle.x>.5){
    float phase=clamp(abs(dot(d,solEclipse)),0.,1.);
    float arc=max(0.,1.-(wide?2.45:2.2)*pow(phase,wide?750.:1000.));
    weight*=arc*arc;
    gain=solCycle.x==4.?10.:8.5;
  }
  vec2 p=floor(uv*320.);
  float rock=solNoise(p)+.7*solNoise(2.5*p)+.5*solNoise(5.*p);
  float depth=.2*(1.+solCycle.z*(2.-solCycle.z));
  float albedo=max(.1,1.2-depth*1.7*max(0.,rock-.75));
  return mix(sky,lunarTint*gain*albedo,weight);
}
`;function I(t,a,i){if(!t.includes(a))throw Error("Missing solar sky anchor "+a);return t.replace(a,i)}function ie(t,a){if(!a){const c="clear+=uLitCloud*uDisc",r=t.indexOf(";",t.indexOf(c));if(!t.includes(c)||r<0)throw Error("Missing city disc");const m=t.slice(0,t.indexOf(c)).replace("horizonLight(clear,d,uKey)","horizonLight(clear,d,solAxis)");return K+m+"clear=solSky(clear,d,uWindTime)"+t.slice(r)}const i=t.indexOf("vec3 md = normalize("),e=t.indexOf("vec4 bank=bcClouds(d);",i);if(i<0||e<0)throw Error("Missing ride sky");const s=t.slice(0,i)+`col=pow(max(vec3(0.),solSky(lin(col).rgb,d,uT)),vec3(1./2.2));
`+t.slice(e),o=I(s,"varying vec3 vDir;",`varying vec3 vDir;
#define uNight solNight`);return K+I(I(o,"#define uSunDir vec3(-.42,.38,-.82)","#define uSunDir solLight"),"col += vec3(.85, .9, 1.)","col += solOriginal * vec3(.85, .9, 1.)")}const q=new T(0,1,0),B={"street-1":{heading:.105,position:[2,2.1,-6],afterDark:[-4.5,2,-3]},"alley-1":{heading:-Math.PI/2,position:[1,3.2,3.35]},"alley-2":{heading:0,position:[0,1.75,-14]},"car-1":{heading:.025,position:[0,2.45,0]}};function ae(t,a,i,e,s){const o=w=>i[a+"_"+w],c=a==="Skylane",r=o("SUN_MOON_STYLE_DEFINE")===-1?c?2:1:o("SUN_MOON_STYLE_DEFINE"),d=(o("SUN_ANGLE")===-1?c?-40:0:o("SUN_ANGLE"))*Math.PI/180,l=X(e,s),n=B[t].heading,h=new T(Math.sin(d),Math.cos(d),0),v=w=>h.clone().multiplyScalar(Math.cos(w)).addScaledVector(new T(0,0,-1),Math.sin(w)).applyAxisAngle(q,n),A=W(l),D=v(A),b=o("phase"),C=b===0||b===4?0:(b<4?1:-1)*(r===2?.0055:.0042),M=D.clone().multiplyScalar(D.y<0?-1:1),k=Math.sin(l*2*Math.PI);return{solAxis:D,solLight:M,solTangent:v(A+Math.PI/2),solEclipse:v(W(l-C)),solDisc:new g(r,+o("SUN_MOON_HORIZON"),+o("SUN_MOON_DURING_RAIN"),o("SUN_MOON_IPBR")??3),solCycle:new g(b,Math.sqrt(Math.max(k,0)),Math.max(0,-k),+(!!i.toneActive&&i.Tone_tonemap===2)),solAir:new g((o("SUN_GLARE_AMOUNT")??10)/10,(o("MOON_GLARE_AMOUNT")??10)/10,.5,o("NIGHT_STAR_AMOUNT")??0),solRoof:a==="Solar"?t==="car-1"?.125:.15:.165,solNight:s.night,solOriginal:o("HIDE_VANILLA_STARS")?0:1}}function De(t,a,i,e,s,o,c,r){var k,w;const m=a==="car-1",d=new Map,l={},n=c?oe(t,s,r,l):null,h=m?(w=(k=t.getObjectByName("ride-sky"))==null?void 0:k.children[0])==null?void 0:w.material.uniforms.uHeading:null,v=()=>{t.traverse(f=>{var L;const y=f.material,p=y==null?void 0:y.uniforms;if(!p||d.has(y))return;if(m){if(((L=f.parent)==null?void 0:L.name)!=="ride-sky"||!p.uCloudField)return;l.solRain=p.uRain}else if(p.uAirRim&&p.uKey&&p.uWeather)l.solRain??(l.solRain={value:+!!s});else return;const x=y.vertexShader.replace("normalize(mat3(modelMatrix)*position)","(modelMatrix*vec4(position,1.)).xyz-cameraPosition");d.set(y,{fragment:[y.fragmentShader,ie(y.fragmentShader,m)],vertex:[y.vertexShader,x]}),Object.assign(p,l)})};let A=0,D,b;function C(f,y,p,x,L,E){var H,P;const _=!!(f.enabled&&f.solarActive);b=ae(a,i,f,y,p);const N=c&&f.enabled&&f.banksActive?ee(c,f,b):null,O=+_+(N?2:0);if(O){for(const[u,U]of Object.entries({...b,...N==null?void 0:N.values}))l[u]??(l[u]={value:U}),l[u].value=U;d.size||v()}if(n==null||n.apply(N,(H=x.find(({u})=>u.uAirRim))==null?void 0:H.u),A!==O){A=O;for(const[u,U]of d)N&&(Object.assign(u.uniforms,l),(P=U.fragment)[O]??(P[O]=Q(U.fragment[+_],_))),u.fragmentShader=U.fragment[O],u.vertexShader=U.vertex[O?1:0],u.needsUpdate=!0}if(D&&(D(),D=null),!_||m)return;for(const{u}of x)u.uAirRim&&u.uKey.value.copy(b.solLight);if(!E)return;const{o:S,position:z}=E,G=u=>{S.position.copy(u),S.updateMatrix(),S.updateMatrixWorld(!0)};D=()=>G(z);const R=b.solLight.clone();S.intensity*=Math.min(1,R.y*16)*(.18+.82*Math.min(1,R.y*2.1))*(1-.48*p.night),R.y=Math.max(.08,R.y),G(R.setLength(z.distanceTo(S.target.position)).add(S.target.position))}function M(f){const{position:y,afterDark:p}=B[a];f.position.fromArray(o&&p?p:y);const x=b.solAxis.clone();x.y<-.075&&x.negate(),x.applyAxisAngle(q,-((h==null?void 0:h.value)??0)),x.y=Math.max(x.y,.14),f.lookAt(x.add(f.position)),f.fov=51}return{read:e,apply:C,frame:M,prepare:n==null?void 0:n.prepare,get composite(){return n==null?void 0:n.composite},dispose:n==null?void 0:n.dispose}}export{De as solarLighting,ae as solarOrbit};
