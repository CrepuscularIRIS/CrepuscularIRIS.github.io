import{av as B,E as X,t as J,L as le,R as Q,w as se,b0 as ce,au as de,O as ue,K as fe,b5 as ge,as as me}from"./index-B_hssQgy.js";import{y as pe,B as he}from"./tablePlan-CntqvbXO.js";import{o as ye}from"./offshoreSky-CHbMSR7q.js";import{a as ve}from"./offshoreWeather-BJZPjkj0.js";import{l as Se,s as xe}from"./sceneHours-BmMCDglZ.js";import{s as we}from"./stormCycle-Dwgkmnly.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./texlocal-BlSjU3XT.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const ke=`
const vec3 dialRay=vec3(5.8e-6,1.35e-5,3.31e-5),dialHaze=vec3(3.e-6);
const mat3 dialLoss=mat3(dialRay,dialHaze,vec3(1.8069717e-7,1.316054e-7,7.882137e-9));
vec3 dialDensity(vec3 p){
  float r=length(p);
  vec2 falloff=1./vec2(8000.,1200.);
  // The reference evaluates ozone against the geocentric distance.
  // Its lower exponential is one over the whole visible atmosphere.
  return vec3(exp(min(vec2(42.),r*(-falloff)+6731000.*falloff)),exp(min(0.,(6766000.-r)/15000.)));
}
float dialExit(vec3 p,vec3 d){
  float proj=dot(p,d);
  return sqrt(max(0.,proj*proj+6841000.*6841000.-dot(p,p)))-proj;
}
vec3 dialLight(vec3 p,vec3 d){
  float ds=.25*dialExit(p,d);
  vec3 column=vec3(0.);
  vec3 stride=d*ds;
  p+=.5*stride;
  for(int i=0;i<4;i++,p+=stride)column+=dialDensity(p);
  return exp(-1.44269504*(dialLoss*(column*ds)));
}
vec3 dialScattering(float mu,vec2 density){
  float r=(.28+.1*mu)*density.x;
  float m=.09*pow(max(.04,1.64-1.6*mu),-1.5)*density.y;
  return (r*dialRay+m*dialHaze)*.318309886;
}
float dialLimb(float y,bool ground){
  float a=max(0.,.1-5.*y);
  float b=clamp(1.+y,0.,1.);
  return ground?exp(-100.*a*a):b*b;
}
vec3 dialScatter(vec3 d,vec3 sun,vec3 moon,vec3 fill,vec3 day,vec3 night,
                 float height,bool ground,bool classic){
  vec3 eye=vec3(0.,6731000.+height*1000.,0.);
  float maxPath=dialExit(eye,d);
  float hit=eye.y*d.y,rad=6731000.*.998;
  float chord=hit*hit+rad*rad-eye.y*eye.y;
  if(chord>=0.&&d.y<0.)maxPath=-eye.y*d.y-sqrt(chord);
  float ds=maxPath/12.;
  float limb=dialLimb(d.y,ground);
  float dim=max(.3+.7*limb,clamp(sun.y*2.,0.,1.));
  vec3 sunRay=classic?sun:.5*sun+.1;
  float high=clamp(pow(max(0.,sun.y+.6),5.),0.,1.);
  float low=classic?1.:clamp(3.*(1.-abs(sun.y)-high),1.,1.8);
  vec3 through=vec3(1.),total=vec3(0.);
  vec3 stride=d*ds,p=eye+.17*stride;
  for(int i=0;i<12;i++,p+=stride){
    vec3 mass=dialDensity(p)*ds;
    vec3 loss=dialLoss*mass;
    vec3 trans=exp2(-loss*1.44269504);
    vec3 visible=through*dim*clamp((1.-trans)/max(loss,vec3(1e-10)),0.,1.);
    vec3 beam=dialScattering(dot(d,sun),mass.xy)*day*dialLight(p,sunRay);
    beam+=dialScattering(dot(d,moon),mass.xy)*night*dialLight(p,moon);
    total+=visible*(beam*limb+fill*low*(dialRay*mass.x+dialHaze*mass.y));
    through*=trans;
  }
  return total;
}
`,Me=`
uniform vec4 dialMode,dialClock;
uniform sampler2D dialMap;
vec4 dialPaint(vec3 d,float drift){
  vec2 uv=vec2(atan(d.z,d.x+.000001)*.15915494+.5+drift,.5+.318309886*asin(clamp(d.y,-1.,1.)));
  return textureLod(dialMap,uv,0.);
}
`,_e=`
float dialAlpha(float a,float influence){
  return influence>0.?step(.02,a)*mix(1.,clamp(a,0.,1.),influence):1.;
}
float dialHorizon(float y,bool both){
  return both?1.-exp(-100.*y*y):clamp(3.*y,0.,1.);
}
`,be=_e+`
vec3 dialBackground(vec3 d,vec3 base,float daylight,bool reflected){
  float dusk=exp(-12.*abs(uSunDir.y));
  float night=1.-daylight;
  vec4 mask=dialPaint(d,.00035*dialClock.y);
  float a=mask.a;
  vec3 ink=mix(vec3(.087,.079,.25),vec3(.27,.84,.92),mask.g*1.7);
  vec3 stream=ink*mask.r*(.13+.85*night)+vec3(.69,.19,.58)*mask.g*(.3+night);
  float folds=sin(36.*d.x+7.*sin(d.z*4.+.018*dialClock.y)+.13*dialClock.y);
  stream*=1.+(.21+.15*folds)*sin(35.*d.y+folds);
  vec3 paint=base+stream*(dialMode.x>0.?a:1.)*dialAlpha(a,dialMode.x);
  if(reflected)paint=mix(base,paint,dialMode.z*.33);
  if(dialMode.y>.5){
    float alpha=a*(.12+.36*dusk);
    vec3 veil=mix(vec3(.08,.21,.56),vec3(1.48,.35,.21),dusk);
    paint=mix(paint,veil*alpha,alpha);
  }
  bool both=dialClock.z>.5;
  vec2 q=d.xz/(abs(d.y)+.8*length(d.xz));
  q.x+=d.y<0.?.37-.006*dialClock.x:.006*dialClock.x;
  q*=142.;
  float seed=skyHash2(floor(q));
  float point=smoothstep(.986,1.,seed)*exp(-21.*dot(fract(q)-.5,fract(q)-.5));
  vec3 sky=vec3(.72,.86,1.4)*point+mask.r*vec3(.024,.033,.086);
  return paint+night*dialHorizon(d.y,both)*sky;
}
`,Ae=ke+`
vec3 dialBackground(vec3 d,vec3 base,float daylight,bool reflected){
  bool ground=dialMode.y>.5;
  vec3 fill=mix(vec3(.016,.027,.065),.24*uHorizon+.05,daylight);
  vec3 light=dialScatter(d,uSunDir,uMoonDir,fill,vec3(6.,5.7,5.2),.19*vec3(.5,.62,1.)*uMoon,
                         max(.002,cameraPosition.y*.001),ground,dialMode.z>.5);
  vec3 sky=mix(base,light,.79);
  float mode=dialMode.x;
  if(mode<.5)return sky;
  vec4 stamp=dialPaint(d,0.);
  vec3 scene=vec3(0.);
  if(mode<2.5){
    scene+=stamp.r*vec3(.23,.32,.58)+stamp.g*vec3(.63,.24,.19);
    scene+=vec3(stamp.b)*(1.-daylight);
  }
  if(mode>1.5){
    float dotSun=dot(d,uSunDir),dotMoon=dot(d,uMoonDir);
    scene+=daylight*vec3(1.,.59,.22)*5.*smoothstep(.99932,.99951,dotSun);
    scene+=vec3(.69,.86,1.)*uMoon*smoothstep(.9994,.99956,dotMoon)*(.55+.6*stamp.a);
  }
  float fade=clamp(d.y+.025,0.,1.);
  float rise=ground?1.-exp2(-50.*fade*fade):1.;
  scene*=1.-.05*skyHash2(floor(d.xz*940.));
  return sky+pow(scene,vec3(2.2))*15.*clamp(2.*uSunDir.y,.1,1.)*rise;
}
`;function Ee(e,r,a){const t="vec3 skyColor(vec3 d){",s="col = mix(col, uGround, smoothstep(0.0, -0.35, h));";if(!e.includes(t)||!e.includes(s))throw Error("Sky dial requires the coastal gradient");const i=r==="EP";let l=e.replace(t,Me+(i?be:Ae)+t).replace(s,s+`
    col=dialBackground(d,col,sunUp,`+a+");");return i||(l=l.replace("col += uSunColor * (disc","if(dialMode.x<1.5)col += uSunColor * (disc").replace("if (uMoon > 0.0)","if (dialMode.x<1.5 && uMoon > 0.0)").replace("col+=customNight(d);","if(dialMode.x!=2.)col+=customNight(d);").replace("col += vec3(0.9, 0.95, 1.0) * star","if(dialMode.x!=2.)col += vec3(0.9, 0.95, 1.0) * star")),l}function Ce(){const e=48e4/(2*Math.PI);let r,a,t=0;function s(){r=a=void 0,t=0}function i(l,d,n,m,f,p,c){if(l.Skydial_FROZEN_TIME||!l.Skydial_USE_SYNCED_TIME){s();const w=l.Skydial_FROZEN_TIME?10:f;return[w,w]}const u=(d%100+100)%100*24e3+n*24e3/1440,y=u/e,h=Math.cos(y),g=Math.sin(y);if(c||r===void 0||!l.Skydial_SMOOTH_WORLD_ANIMATIONS)r=h,a=g;else{const w=1-2**-Math.max(p,0);r+=(h-r)*w,a+=(g-a)*w}const v=Math.atan2(a*h-r*g,r*h+a*g),S=.05*(u+e*v+12e4);return c||!m||l.Skydial_DAYLIGHT_CYCLE_FROZEN?t=0:t+=Math.max(0,p),[S,S+t]}return{tick:i,reset:s}}function Re(e){const t=new Uint8Array(2097152);let s=e==="EP"?7901:22537;const i=()=>(s=Math.imul(1664525,s)+1013904223>>>0)/4294967296,l=Float32Array.from({length:256*256},i),d=(f,p)=>l[(f&255)+256*(p&255)];function n(f,p,c){const u=f*c,y=p*c,h=Math.floor(u),g=Math.floor(y),v=u-h,S=y-g;return(d(h%c,g)*(1-v)+d((h+1)%c,g)*v)*(1-S)+(d(h%c,g+1)*(1-v)+d((h+1)%c,g+1)*v)*S}for(let f=0;f<512;f++)for(let p=0;p<1024;p++){const c=(p+.5)/1024,u=(f+.5)/512,y=4*(f*1024+p),h=2*Math.PI*c,g=.42*n(c,u,8)+.27*n(c,u,16)+.18*n(c,u,32)+.09*n(c,u,64)+.04*n(c,u,128),v=u-.52-.185*Math.sin(h+.25)-.042*Math.sin(3*h)-.21*(g-.5);t[y]=Math.round(255*Math.exp(-65*v*v)*g),t[y+1]=Math.round(255*Math.exp(-720*(v-.066)**2)*g*g),t[y+2]=i()>.997?Math.round(150+105*i()):0,t[y+3]=Math.round(255*(.24+g*.67))}const m=new X(t,1024,512);return m.magFilter=J,m.minFilter=le,m.wrapS=Q,m.generateMipmaps=!0,m.needsUpdate=!0,m}function Te(e){const r=Ce(),a={dialTime:{value:0},dialMap:{value:null},dialClock:{value:new B},dialMode:{value:new B}};function t(){var i;(i=a.dialMap.value)==null||i.dispose(),a.dialMap.value=null,r.reset()}function s(i,l,d,n,m,f){var S;const p=e==="EP",c=i.Skydial_RESOURCEPACK_SKY;if(p||c?(S=a.dialMap).value??(S.value=Re(e)):t(),!p){a.dialMode.value.set(c,+i.Skydial_SKY_GROUND,+i.Skydial_ORIGINAL_CHOCAPIC_SKY,0);return}const u=Date.UTC(l.getFullYear(),l.getMonth(),l.getDate())/864e5,y=d.preview||f?0:(l.getSeconds()+l.getMilliseconds()*.001)/60,[h,g]=r.tick(i,u,d.minute+y,d.preview,n,m,f);a.dialTime.value=g,a.dialClock.value.set(h,g,+i.Skydial_CELESTIAL_BOTH_HEMISPHERES,0);const v=.1*i.Skydial_CUSTOM_SKY_SUPPORT_SLIDER;a.dialMode.value.set(v,+i.Skydial_CUSTOM_SKY_MOD_SUPPORT,+(v>0&&i.Skydial_SAVE_SKYBOX_DATA_OVERRIDE),0)}return{uniforms:a,update:s,dispose:t}}const Oe=`
uniform vec4 agArc; // visibility, width, pixel steps, seconds
uniform vec4 agColumns;
uniform sampler2D agNoise;
float agField(vec2 p){return textureLod(agNoise,p,0.).r;}
vec3 agBand(float u){
  vec3 wheel=fract(u+vec3(-.55,4.3,2.2)/6.);
  return clamp(abs(6.*wheel-3.)-1.,0.,1.);
}
vec3 agRainbow(vec3 d,float seed){
  vec3 sun=normalize(uSunDir);
  float facing=dot(d,sun);
  if(facing>=0.||d.y<=0.)return vec3(0.);
  if(agArc.z>.5){
    vec3 x=normalize(vec3(-sun.z,0.,sun.x));
    vec2 p=vec2(dot(x,d),dot(cross(sun,x),d));
    p=floor(45.*p/max(.0001,abs(facing+.0065*seed)))/45.;
    facing=-inversesqrt(1.+dot(p,p));
  }
  float t=clamp(1.-16.*(facing+.75)/agArc.y,0.,1.);
  float profile=3.7*t*(1.-t);
  float edge=max(0.,t-.5);
  float u=.85*smoothstep(0.,1.,pow(t,1.4+1.6*edge))+.1*seed;
  vec3 spectrum=(agBand(u-.1)+agBand(u)+agBand(u+.1))/3.;
  spectrum.r+=26.*edge*edge*(1.-t);
  float opacity=agArc.x*profile*profile*profile*profile;
  return vec3(.75,.225,.75)*opacity*pow(spectrum,vec3(2.2));
}
vec3 agCurtain(vec3 d,float seed){
  vec2 drift=vec2(.0019*agArc.w);
  vec3 sum=vec3(0.);
  // Sample along the view ray, so nearby and distant shafts separate as
  // the player moves. A 320-unit clear-air path sets the noise scale.
  for(int i=0;i<24;i++){
    float s=(float(i)+.5+seed)/24.;
    vec3 offset=d*(320.*s*s);
    vec3 point=cameraPosition+offset;
    vec2 uv=point.xz*(.0014*1536./320.);
    float low=agField(.04375*uv+.5*drift);
    float high=agField(.175*uv-drift)+agField(.27*uv-drift);
    float n=(4.*low+high)/6.;
    float r=length(offset.xz);
    float h=abs(point.y)/(325.+.65*r);
    float fall=1.-.5*(smoothstep(0.,1.,h)+smoothstep(0.,4.,h));
    float energy=pow((.7*n*n+.3*agField(.1*abs(uv)-drift))*fall*fall*fall,1.35);
    float alpha=min(1.,energy*mix(3.67,1.,smoothstep(0.,256.,r)));
    float radiance=energy*(1.+smoothstep(0.,128.,r))*10.*alpha*alpha*alpha;
    sum+=s*alpha*pow(agColumns.rgb*radiance,vec3(.75));
  }
  return sum*(agColumns.w/12.)*smoothstep(-.015,.09,d.y);
}
vec3 agSky(vec3 d,vec3 sky){
  float seed=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))))-.5;
  if(agArc.x>0.)sky+=agRainbow(d,seed);
  if(agColumns.w>0.)sky+=agCurtain(d,seed);
  return sky;
}
`,Pe=`
uniform sampler2D agCover;
uniform vec4 agSkyLight; // sky saturation, solid ground, cloud base + half thickness, scale
uniform vec4 agSteps; // horizon, zenith, ray intensity, weather
uniform vec4 agSource;
float agLobe(float mu,float g){
  float a=1.+g*(g-2.*mu);
  return .07957747*(1.-g*g)/(a*sqrt(a));
}
vec3 agTone(vec3 c){
  return max(vec3(0.),mix(vec3(dot(c,vec3(.2627,.678,.0593))),c,agSkyLight.x));
}
// Intersect the atmosphere using height differences to preserve precision
// at sea level. Distances here are in metres until the final division.
float agPath(float y){
  float radius=6371000.;
  float height=max(1.,cameraPosition.y*agSkyLight.w);
  float b=(radius+height)*y;
  float horizon=height*(2.*radius+height);
  float top=agSkyLight.z;
  float disc=b*b+(top-height)*(2.*radius+height+top);
  if(disc<=0.)return 0.;
  float end=-b+sqrt(disc);
  if(agSkyLight.y>.5&&b<0.&&b*b>=horizon)end=horizon/(-b+sqrt(b*b-horizon));
  return clamp(end/ agSkyLight.w,0.,40960./agSkyLight.w);
}
vec3 agShafts(vec3 d){
  float f=1.-abs(d.y);
  int count=int(mix(agSteps.y,agSteps.x,f*f));
  float stepSize=agPath(d.y)/float(count);
  vec3 axis=normalize(uSunDir.y>0.?uSunDir:uMoonDir);
  vec2 ground=d.xz-axis.xz*d.y/max(.04,axis.y);
  float weather=agSteps.w;
  vec3 extinction=vec3(.00261476,.00308215,.00536796)*(weather*(2.-weather))*(agSkyLight.w*.1);
  vec3 through=exp(-extinction*stepSize);
  vec3 sum=vec3(0.),weight=1.-through;
  float jitter=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
  for(int i=0;i<64;i++){
    if(i>=count)break;
    float r=(float(i)+jitter)*stepSize;
    vec2 uv=ground*r*agSkyLight.w;
    uv=.5+.5*uv/(5000.+length(uv));
    vec2 light=textureLod(agCover,uv,0.).rg;
    float openSky=.5*(light.r+light.g);
    float fade=clamp(1.+r*d.y*.01,0.,1.)*(1.-exp2(-.002*r));
    sum+=weight*(fade*openSky*openSky*openSky);
    weight*=through;
  }
  float mu=dot(d,axis);
  float phase=(.5+agSource.w)*agLobe(mu,.5)+.5*agLobe(mu,-.2);
  return sum*agTone(agSource.rgb)*(6.*agSteps.z*weather*phase);
}
vec3 agSky(vec3 d,vec3 sky){
  sky=agTone(sky);
  if(agSteps.z*agSteps.w>0.)sky+=agShafts(d);
  return sky;
}
`;function Le(e,r){const a="vec3 skyColor(vec3 d){";if(!e.includes(a))throw Error("Missing coastal sky function");const t=r==="PH",s=e.replace(a,`vec3 skyColor(vec3 d);
vec3 agAtmosphere(vec3 d){`),i=t?`
    float edge=mix(-.01,.03,smoothstep(-.05,.1,uSunDir.y));
    vec3 ray=d;
    if(agSkyLight.y<.5)ray.y=max(edge,d.y);
    return agSky(d,agAtmosphere(normalize(ray)));`:"return agSky(d,agAtmosphere(d));";return s+(t?Pe:Oe)+`
`+a+i+`}
`}const C=e=>Math.min(1,Math.max(0,e));function Ne(e,r,a,t,s){if(!e)return 0;const i=Math.min(.85,C((r-.1)/.15)-8*a**4),l=1-(1-C(1.5*(s-.333)))**4;return Math.max(0,i)*(e===1?l*(1-t):1)}function De(e,r){return!e.Afterglow_OVERWORLD_BEAMS||!e.Afterglow_OVERWORLD_BEAMS_CONDITION&&e.moonlitActive&&e.Moonlit_phase!==0?0:1-C(.5+8*r)**2}function Ie(e,r,a){const t=Math.exp(-150*(r+.07283)**2),s=e.Afterglow_ATMOSPHERE_SATURATION_BOOST?e.Afterglow_ATMOSPHERE_SATURATION_BOOST_INTENSITY:0,i=e.Afterglow_ATMOSPHERE_RAIN_DESATURATION?e.Afterglow_ATMOSPHERE_RAIN_DESATURATION_INTENSITY:0;return(1+s*(.1+.2*t))*(1-a*i)}function ze({a:e,b:r,humid:a,sheet:t},s){const i=(1+.2*t**2)*(.66*e+.33*r)+.09*s;return(1-(1-C(2*a))**2)*C((i-.45)*4)}function Be(){const e=new Uint8Array(16384);let r=31284;for(let t=0;t<e.length;t++)r=Math.imul(1664525,r)+1013904223>>>0,e[t]=r>>>24;const a=new X(e,128,128,ce);return a.wrapS=a.wrapT=Q,a.minFilter=a.magFilter=J,a.needsUpdate=!0,a}function Ue(e){const r=!!e.phMode,a=pe+he,t=(r?ye(a):a)+`
    varying vec2 agPlane;
    float agTap(vec2 p){
      vec2 ground=cameraPosition.xz+5000.*p/(max(.01,1.-length(p))*(uCloudStudy>.5?uDeckClimate.x:1.));
      return clamp(1.-bcShadow(vec3(ground.x,0.,ground.y)),0.,1.);
    }
    void main(){
      vec2 delta=vec2(.0016);
      gl_FragColor=vec4(agTap(agPlane-delta),agTap(agPlane+delta),0.,1.);
    }
  `,s=new de({uniforms:e,defines:{WEATHER_DECK:1,MARINE_VOLUME:1},vertexShader:"varying vec2 agPlane;void main(){agPlane=position.xy;gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:t,depthTest:!1,depthWrite:!1}),i=new ue(new fe(2,2),s);i.frustumCulled=!1;const l=new ge,d=new me(320,320,{depthBuffer:!1});return{offshore:r,draw(n,m){const f=n.getRenderTarget();m.getWorldPosition(l.position);try{return n.setRenderTarget(d),n.render(i,l),d.texture}finally{n.setRenderTarget(f)}},dispose(){i.geometry.dispose(),s.dispose(),d.dispose()}}}function Fe(e,r,a,t,s,i){const l=e.onBeforeCompile,d=e.customProgramCacheKey;return e.onBeforeCompile=function(n,m){l.call(this,n,m),n.uniforms={...n.uniforms},t&&(n.fragmentShader=Ee(n.fragmentShader,t.pack,s),Object.assign(n.uniforms,t.uniforms),t.pack==="EP"&&(n.uniforms.uUpperTime=t.uniforms.dialTime)),i&&(n.fragmentShader=Le(n.fragmentShader,r),Object.assign(n.uniforms,a))},e.customProgramCacheKey=function(){return d.call(this)+"/coastal-light/"+r+(t?"/dial/"+s+"/"+i:"")},e.needsUpdate=!0,()=>{e.dispose(),e.customProgramCacheKey=d,e.onBeforeCompile=l,e.needsUpdate=!0}}function st(e,r,a){var U;const t=r.afterglow,s=e.getObjectByName("sea"),i=e.getObjectByName("skyDome"),l=(U=e.getObjectByName("cloudDeck"))==null?void 0:U.material.uniforms;if(!(l!=null&&l.uBanks)||!s||!i)return null;const d=()=>({value:new B}),n={agArc:d(),agColumns:d(),agSteps:d(),agSource:d(),agSkyLight:d(),agCover:{value:null},agNoise:{value:null}},m={...Te(r.skydial),pack:r.skydial},f=new Map;let p=0;const c=new se;let u;function y(){u==null||u.dispose(),u=n.agCover.value=null}function h(){for(const o of f.values())o();f.clear()}function g(){var o;h(),p=0,m.dispose(),y(),(o=n.agNoise.value)==null||o.dispose(),n.agNoise.value=null}function v(o,R,T,M,O,k){if(!(t!=="EP"||!o.enabled||!o.skydialActive))return m.update(o,T,R,M,O,k),m.uniforms.dialTime.value}function S(o,R,T,M,O){var q,j,K;const k=!!o.skydialActive,b=!!o.afterglowActive;if(!o.enabled||!(b||k))return p?g():void 0;const F=+b+2*k;p!==F&&(h(),k||m.dispose(),b||(y(),(q=n.agNoise.value)==null||q.dispose(),n.agNoise.value=null),p=F),k&&t!=="EP"&&m.update(o,M,T.current,O);for(const[x,D]of f)x!==i.material&&x!==s.material&&(D(),f.delete(x));for(const x of[i.material,s.material])f.has(x)||f.set(x,Fe(x,t,n,k?m:null,x===s.material,b));if(!b)return;const{profile:H,current:{minute:L}}=T,N=Se(H,L),$=Date.UTC(M.getFullYear(),M.getMonth(),M.getDate())/864e5,_=o.downpourActive?we(r.downpour,o,L,$,R.position.y):null,A=_?_.climate?0:_.rain:o.Afterglow_rain,P=i.material.uniforms.uSunDir.value.y;if(t==="EP"){const x=_?_.climate?0:_.wet:o.Afterglow_wet,D=Math.max(0,Math.sin(2*Math.PI*xe(H,N))),ie=Ne(o.Afterglow_RAINBOWS,P,D,A,x);n.agArc.value.set(ie,o.Afterglow_diameter,+(o.Afterglow_RAINBOW_STYLE_DEFINE!==4),O);const G=De(o,P);G>0&&((j=n.agNoise).value??(j.value=Be()));const V=o.Afterglow_BEAMS_AMBIENT_INFLUENCE,I=(ne,re)=>o["Afterglow_OW_BEAM_"+ne+"_NEW"]*(1-V)+Math.sqrt(re*(1-A)+.13*A)*V,z=l.uBcLit.value,Z=n.agColumns.value.set(I("R",z.r),I("G",z.g),I("B",z.b),0);Z.normalize().multiplyScalar(7.5*o.Afterglow_OVERWORLD_BEAMS_INTENSITY),Z.w=G*(.036-.018*A);return}const E=o.cloudActive,ee=E&&o.low,te=E?o.cloudScale:10,ae=ee?o.lowFloor*(1+.5*o.lowDepth):1800;n.agSkyLight.value.set(Ie(o,P,A),+o.Afterglow_SKY_GROUND,ae,te);const oe=E&&o.squallActive?ve("beach-1",o,l.uDeckClock.value,L):{a:.51,b:.69,humid:.47,sheet:0},Y=E&&!o.low&&!o.mid?0:ze(oe,E&&o.mid?o.midCover:0),W=o.Afterglow_CREPUSCULAR_RAYS&&!((K=l.phMode)!=null&&K.value.x)?o.Afterglow_CREPUSCULAR_RAYS_INTENSITY:0;if(n.agSteps.value.set(o.Afterglow_CREPUSCULAR_RAYS_STEPS_HORIZON,o.Afterglow_CREPUSCULAR_RAYS_STEPS_ZENITH,W,Y),!W||!Y)return y();u&&u.offshore!==!!l.phMode&&y(),u??(u=Ue(l)),n.agCover.value=u.draw(a,R),c.copy(l.uBcLit.value).lerp(l.uBcWarm.value,N.warm*.75).multiplyScalar(P>0?1.35:.8),n.agSource.value.set(c.r,c.g,c.b,N.warm)}return{tick:v,prepare:S,dispose:g,shot:t==="EP"?{position:[5,3,-27],target:[2,5.8,-17],fov:62}:{position:[1,2.4,-5],target:[4.4,5,-15],fov:60}}}export{st as afterglow,Ne as arcWeight,De as columnWeight,ze as skyHumidity,Ie as skySaturation};
