import{aI as Y,O as g,V as R,az as j}from"./index-DaQwUq0f.js";import{a2 as F}from"./WorldCanvas-Dx0v4JoD.js";import{s as X,o as W}from"./sceneHours-BmMCDglZ.js";import"./react-three-fiber.esm-CJMWJZKO.js";import"./tick-sdScSsqx.js";import"./filmGrade-D9ofwltw.js";import"./mats-C46p4NV4.js";import"./RoundedBoxGeometry-ByxTWBT2.js";import"./surfaces-U2oNQt4Q.js";import"./pbr-Dy3Q0Ffc.js";import"./texlocal-DdMiESoy.js";import"./decals-BvnwgyZT.js";const K=`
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
`;function Q(o,s){const i=o.indexOf("vec3 skyline(vec3 d)"),e=o.indexOf("if(y<.025)",i),a=o.indexOf(`
  }`,e);if(i<0||e<0||a<0)throw Error("Missing city cloud layer");return o.slice(0,i)+(s?"":`uniform float solRain;
`)+K+Z+o.slice(i,e)+"return cbSky(clear,d);"+o.slice(a)}const $=`
uniform vec3 uKey;
uniform float uWindTime,solRain;
${K}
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
`,J="if(i0>1e-6) col*=cbLight(c0);";function ee(o,s,i){const e=(U,D=1)=>s[o+"_"+U]??D,a=Y(o,s),t=a===3,c=a===50,n=e("HIGH_QUALITY_CLOUDS",!1)?4:e("CLOUD_QUALITY"),p=t?e("DOUBLE_UNBOUND_CLOUDS",!1):a===1&&e("DOUBLE_REIM_CLOUDS"),d=e("CLOUD_ALT1"),l=t?e("CLOUD_UNBOUND_LAYER2_ALTITUDE",384):e("CLOUD_ALT2"),r=U=>e("CLOUD_"+(t?"UNBOUND":"REIMAGINED")+"_LAYER2_"+U),m=e("CLOUD_STRETCH"),b=.01*e("CLOUD_UNBOUND_SIZE_MULT"),S=[0,11,16,18,20][n]*Math.max(.25,m*1.9-.9),w=t?S/Math.max(b,1):c?2:4.2*m,x=(t?S/m:w)*r("HEIGHT"),L=e("PIXELATED_UNBOUND_CLOUDS",0),E=s.solarActive?i.solAxis.y:i.solAxis.y/Math.max(.5,Math.hypot(i.solAxis.y,i.solTangent.y)),N=Math.max(0,Math.min(1,.5+E*8)),_=U=>{const D=U+"_MULTIPLIER",A=e("CLOUD_"+D),O=e("CLOUD_NIGHT_"+D),M=e("CLOUD_SUNSET_"+D);return O+(A+(M-A)*(1-i.solCycle.y)**2-O)*N**2},u=[0,1-N,N,1][e("CLOUD_SUN_MOON_SHADING",0)],f=c?1:n,v=p&&d!==l?e("CLOUD_"+(t?"UNBOUND":"REIMAGINED")+"_LAYER2_TRANSPARENCY",20)*.05:0,y=(1-N)*e("NIGHT_CLOUD_UNBOUND_REMOVE",0),C=a===1?1-y:1;return{check:!!a&&!c&&e("CLOUD_CLOSED_AREA_CHECK"),ceiling:a&&e("NO_RAIN_ABOVE_CLOUDS",!1)?Math.max(d,p?l:d)+5:1/0,shadows:!!a&&!c&&e("CLOUD_SHADOWS"),values:{cbAdapt:s.solarActive?1.6*i.solCycle.y**2:0,cbMode:new g(a,f,[0,8,14,22,30][f],c?4e3:4e3*e("CLOUD_RENDER_DISTANCE")),cbLow:new g(d,w,C,e("CLOUD_UNBOUND_AMOUNT")),cbHigh:new g(l,x,v*C,r("AMOUNT")),cbWind:new g(+e("CLOUD_DIRECTION",2),.01*e("CLOUD_SPEED_MULT"),e("CLOUD_LAYER2_SPEED_MULT"),L),cbVolume:new g(b,r("SIZE")*.1,e("CLOUD_UNBOUND_RAIN_ADD"),1-.65*y),cbNoise:new g(L?5:[0,2,4,4,5][n],L?.43:n===1?.6:.5,L?.92:[0,.95,1.14,1,1.05][n],n===1?6e-5:12e-5),cbPaint:new g(e("CLOUD_NARROWNESS",.07),e("CLOUD_ROUNDNESS",.125),e("CLOUD_TEXTURE",0),+e("ROTATE_REIMAGINED_CLOUDS_90_NEW",!1)),cbTint:new g(e("CLOUD_R")*.01,e("CLOUD_G")*.01,e("CLOUD_B")*.01,e("RAINBOW_CLOUD",0)),cbGrade:new g(_("LIGHT"),_("AMBIENT"),u,e("CLOUD_TRANSPARENCY")),cbShade:new g(+e("INVERTED_CLOUD_SHADING",!1),Math.max(0,.1*e("CLOUD_SHADING_AMOUNT",10)-(t?0:.2)),f>=2?e("REIMAGINED_CLOUDS_OUTLINE",0):0,0),cbShadow:new g(+e("PIXELATED_CLOUD_SHADOWS"),e("CLOUD_SHADOW_ROUNDNESS",.35),e("CLOUD_SHADOW_STRENGTH")*(t?1-y:1),10*e("CLOUD_SHADOW_FADE_DISTANCE",0))}}}function te(o){const s=[],i=new R(0,-1e3,0),e=new j(i,new R(0,1,0),.08,35);o.traverseVisible(t=>{var c,n,p,d;t.isMesh&&!((c=t.material)!=null&&c.transparent)&&((n=t.material)!=null&&n.depthWrite)&&!((d=(p=t.material)==null?void 0:p.uniforms)!=null&&d.uAirTop)&&s.push(t)});let a=!1;return t=>(i.distanceToSquared(t)>.0625&&(i.copy(t),a=e.intersectObjects(s,!1).length>0),+a)}function oe(o,s,i,e){var r;const a=(r=s==null?void 0:s.object)==null?void 0:r.material.uniforms.uAmt,t=a==null?void 0:a.value;let c,n,p;function d(m,b){if(c=m,!m){a&&(a.value=t),e.solRain&&(e.solRain.value=+!!s);return}c.shadows&&i&&!n&&(n=F(i,$,J,{...e,uWindTime:b.uWindTime,uKey:b.uKey}))}function l(m){if(!c)return;c.check&&(p??(p=te(o))),e.cbShade.value.w=c.check?p(m.position):0;const b=Math.max(0,m.position.y+64-c.ceiling);a&&(a.value=b>0?0:t),e.solRain.value=s?Math.max(0,1-b/20):0}return{apply:d,prepare:l,get composite(){return c!=null&&c.shadows?n:null},dispose(){n==null||n.dispose()}}}const B=`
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
`;function I(o,s,i){if(!o.includes(s))throw Error("Missing solar sky anchor "+s);return o.replace(s,i)}function ie(o,s){if(!s){const c="clear+=uLitCloud*uDisc",n=o.indexOf(";",o.indexOf(c));if(!o.includes(c)||n<0)throw Error("Missing city disc");const p=o.slice(0,o.indexOf(c)).replace("horizonLight(clear,d,uKey)","horizonLight(clear,d,solAxis)");return B+p+"clear=solSky(clear,d,uWindTime)"+o.slice(n)}const i=o.indexOf("vec3 md = normalize("),e=o.indexOf("vec4 bank=bcClouds(d);",i);if(i<0||e<0)throw Error("Missing ride sky");const a=o.slice(0,i)+`col=pow(max(vec3(0.),solSky(lin(col).rgb,d,uT)),vec3(1./2.2));
`+o.slice(e),t=I(a,"varying vec3 vDir;",`varying vec3 vDir;
#define uNight solNight`);return B+I(I(t,"#define uSunDir vec3(-.42,.38,-.82)","#define uSunDir solLight"),"col += vec3(.85, .9, 1.)","col += solOriginal * vec3(.85, .9, 1.)")}const V=new R(0,1,0),q={"street-1":{heading:.105,position:[2,2.1,-6],afterDark:[-4.5,2,-3]},"alley-1":{heading:-Math.PI/2,position:[1,3.2,3.35]},"alley-2":{heading:0,position:[0,1.75,-14]},"car-1":{heading:.025,position:[0,2.45,0]}};function ae(o,s,i,e,a){const t=_=>i[s+"_"+_],c=s==="Skylane",n=t("SUN_MOON_STYLE_DEFINE")===-1?c?2:1:t("SUN_MOON_STYLE_DEFINE"),d=(t("SUN_ANGLE")===-1?c?-40:0:t("SUN_ANGLE"))*Math.PI/180,l=X(e,a),r=q[o].heading,m=new R(Math.sin(d),Math.cos(d),0),b=_=>m.clone().multiplyScalar(Math.cos(_)).addScaledVector(new R(0,0,-1),Math.sin(_)).applyAxisAngle(V,r),S=W(l),w=b(S),x=t("phase"),L=x===0||x===4?0:(x<4?1:-1)*(n===2?.0055:.0042),E=w.clone().multiplyScalar(w.y<0?-1:1),N=Math.sin(l*2*Math.PI);return{solAxis:w,solLight:E,solTangent:b(S+Math.PI/2),solEclipse:b(W(l-L)),solDisc:new g(n,+t("SUN_MOON_HORIZON"),+t("SUN_MOON_DURING_RAIN"),t("SUN_MOON_IPBR")??3),solCycle:new g(x,Math.sqrt(Math.max(N,0)),Math.max(0,-N),+(!!i.toneActive&&i.Tone_tonemap===2)),solAir:new g((t("SUN_GLARE_AMOUNT")??10)/10,(t("MOON_GLARE_AMOUNT")??10)/10,.5,t("NIGHT_STAR_AMOUNT")??0),solRoof:s==="Solar"?o==="car-1"?.125:.15:.165,solNight:a.night,solOriginal:t("HIDE_VANILLA_STARS")?0:1}}function ye(o,s,i,e,a,t,c,n){var N,_;const p=s==="car-1",d=new Map,l={},r=c?oe(o,a,n,l):null,m=p?(_=(N=o.getObjectByName("ride-sky"))==null?void 0:N.children[0])==null?void 0:_.material.uniforms.uHeading:null,b=()=>{o.traverse(u=>{var C;const f=u.material,v=f==null?void 0:f.uniforms;if(!v||d.has(f))return;if(p){if(((C=u.parent)==null?void 0:C.name)!=="ride-sky"||!v.uCloudField)return;l.solRain=v.uRain}else if(v.uAirRim&&v.uKey&&v.uWeather)l.solRain??(l.solRain={value:+!!a});else return;const y=f.vertexShader.replace("normalize(mat3(modelMatrix)*position)","(modelMatrix*vec4(position,1.)).xyz-cameraPosition");d.set(f,{fragment:[f.fragmentShader,ie(f.fragmentShader,p)],vertex:[f.vertexShader,y]}),Object.assign(v,l)})};let S=0,w,x;function L(u,f,v,y,C,U){var H,P;const D=!!(u.enabled&&u.solarActive);x=ae(s,i,u,f,v);const A=c&&u.enabled&&u.banksActive?ee(c,u,x):null,O=+D+(A?2:0);if(O){for(const[h,k]of Object.entries({...x,...A==null?void 0:A.values}))l[h]??(l[h]={value:k}),l[h].value=k;d.size||b()}if(r==null||r.apply(A,(H=y.find(({u:h})=>h.uAirRim))==null?void 0:H.u),S!==O){S=O;for(const[h,k]of d)A&&(Object.assign(h.uniforms,l),(P=k.fragment)[O]??(P[O]=Q(k.fragment[+D],D))),h.fragmentShader=k.fragment[O],h.vertexShader=k.vertex[O?1:0],h.needsUpdate=!0}if(w&&(w(),w=null),!D||p)return;for(const{u:h}of y)h.uAirRim&&h.uKey.value.copy(x.solLight);if(!U)return;const{o:M,position:z}=U,G=h=>{M.position.copy(h),M.updateMatrix(),M.updateMatrixWorld(!0)};w=()=>G(z);const T=x.solLight.clone();M.intensity*=Math.min(1,T.y*16)*(.18+.82*Math.min(1,T.y*2.1))*(1-.48*v.night),T.y=Math.max(.08,T.y),G(T.setLength(z.distanceTo(M.target.position)).add(M.target.position))}function E(u){const{position:f,afterDark:v}=q[s];u.position.fromArray(t&&v?v:f);const y=x.solAxis.clone();y.y<-.075&&y.negate(),y.applyAxisAngle(V,-((m==null?void 0:m.value)??0)),y.y=Math.max(y.y,.14),u.lookAt(y.add(u.position)),u.fov=51}return{read:e,apply:L,frame:E,prepare:r==null?void 0:r.prepare,get composite(){return r==null?void 0:r.composite},dispose:r==null?void 0:r.dispose}}export{ye as solarLighting,ae as solarOrbit};
