import{V as g,v as S,at as w,as as W,aq as j,ar as B,aX as M}from"./index-CyMtLJRv.js";import{Z as K,B as Y}from"./WorldCanvas-CCgPv7xZ.js";import{l as X}from"./sceneHours-BmMCDglZ.js";import"./react-three-fiber.esm-BLjT5jnK.js";import"./tick-CCEpLvau.js";import"./build-59b2wRUi.js";import"./kit-BLOeb5l3.js";import"./RoundedBoxGeometry-CORcowDF.js";import"./texlocal-B8X2F791.js";import"./negative-BZi0380_.js";import"./filmGrade-HmBE5FFY.js";import"./mats-B6Gga2TV.js";import"./surfaces-DIBrRLBk.js";import"./pbr-BaknDyfo.js";import"./decals-CNd-On7d.js";import"./sound-9-9IkfcM.js";const P=`
uniform vec3 cedarSun,cedarKey,cedarSky,cedarRim;
uniform vec4 cedarAir; // elevation, moisture, near, far
vec3 cedarView(vec2 uv){return vec3((2.*uv-1.+uProj.zw)/uProj.xy,-1.);}
`,J=`
vec3 cedarPhase(float alignment,float up,float day,float visible,float wet,float enclosed,
                float gain,float aim,vec3 times,bool cloudShade){
  float c=max(0.,alignment),q=c*c,q4=q*q,q8=q4*q4;
  float period=mix(2.*times.z,mix(times.y,times.x,day),visible);
  float beam=mix((1.-day)*mix(1.,q,aim),1.+visible,wet)+day*c*sqrt(c);
  float phase=beam*(1.+q8*(2.+3.*q8*q8))*period*(1.+enclosed);
  if(!cloudShade)phase*=pow(1.-clamp(up,0.,1.),4.);
  return vec3(gain*phase,1.-.35*enclosed-.25*wet,1.+2.*enclosed);
}
`,Q=`
#include <packing>
varying vec2 vUv;
uniform sampler2D tND,cedarShadow,cedarWeather;
uniform mat4 cedarMatrix;
uniform vec3 uCamPos,cedarTimes;
uniform mat3 uCamRot;
uniform vec4 uProj,cedarRays; // gain, angular bias, count, cloud shade
`+P+J+`
float cedarZ(float invZ){
  return clamp(cedarAir.w*(1.-cedarAir.z*invZ)/(cedarAir.w-cedarAir.z),0.,1.);
}
float cedarShelter(){
  float depth=0.,openSky=0.;
  ivec2 size=textureSize(tND,0);
  for(int i=1;i<=9;i++){
    ivec2 px=ivec2(vec2(size)*vec2(.055*float(i),.65));
    float invZ=texelFetch(tND,px,0).a;
    float z=cedarZ(invZ);
    if(z>.05)depth+=.1*z*z*z*z;
    openSky+=step(invZ,.00001)/9.;
  }
  // Approximate the eye lightmap from sky coverage on the depth strip.
  float sky=.65+.35*openSky;
  return max(0.,1.-.5*pow(sky,8.)-depth*(.7-.35*sky*sky));
}
float cedarLightAt(vec3 p){
  vec3 coord=(cedarMatrix*vec4(p,1.)).xyz;
  vec2 offset=coord.xy-.5;
  if(dot(offset,offset)>=.25||coord.z<0.||coord.z>1.)return 0.;
  float caster=unpackRGBAToDepth(textureLod(cedarShadow,coord.xy,0.));
  float lit=clamp((caster-coord.z)*65536.,0.,1.);
  if(cedarRays.w>.5)lit*=textureLod(cedarWeather,.5+(p.xz+vec2(0.,7.))/64.,0.).r;
  return lit;
}
void main(){
  float invZ=textureLod(tND,vUv,0.).a;
  gl_FragColor=vec4(0.,0.,0.,invZ);
  if(cedarZ(invZ)<=.56)return;
  vec3 direction=uCamRot*cedarView(vUv);
  vec3 ray=normalize(direction);
  float day=max(0.,cedarAir.x),visible=clamp((cedarAir.x+.15)*3.,0.,1.),wet=cedarAir.y;
  vec3 phase=cedarPhase(dot(ray,cedarSun),ray.y,day,visible,wet,cedarShelter(),
                        cedarRays.x,cedarRays.y,cedarTimes,cedarRays.w>.5);
  float tail=pow(1.-day,1.5);
  float count=cedarRays.z+floor(visible*(1.+3.*tail+3.*wet));
  float span=192.;
  if(cedarRays.w>.5)span+=128.+256.*visible*tail+128.*wet;
  span/=phase.z;
  // Eight source units per metre within the shrine's 44 m shadow camera.
  float stop=min(span/length(direction),8./max(.00001,invZ));
  float jitter=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  float depth=exp2(jitter),energy=0.;
  for(int i=0;i<23;i++){
    if(float(i)>=count||depth>=stop)break;
    vec3 world=uCamPos+direction*(depth*.125);
    energy+=cedarLightAt(world)*pow(depth/(span*count),phase.y);
    depth*=2.;
  }
  vec3 tint=mix(cedarKey,normalize(cedarSky+.000001),.75*day);
  gl_FragColor.rgb=.1*energy*phase.x*tint;
}`,$=`
vec3 cedarHaze(vec3 pixel,vec3 atmosphere,vec3 skylight,float c,float viewRange,float worldRange,
               float height,float noise,float day,float sun,float wet,float density,float ceiling,
               float fadeStyle,float farPlane){
  float above=max(0.,height-ceiling-10.*noise-25.*day);
  float layer=exp2(-above/exp2(5.-sun+day+wet));
  float amount=density*(1.-.5*day)+.25*wet;
  amount*=.75*mix(.25+.5*noise,.15+.25*layer,layer);
  float scale=100.*max(2.,256./farPlane)/((132.5+25.*(day-wet))*(1.-.75*layer));
  float opacity=clamp(amount*(1.-exp(-.005*viewRange*scale)),0.,1.);
  float horizon=(1.-.5*layer*layer*sun)*mix(1.,.5+.25*max(0.,c),sun);
  vec3 fog=mix(normalize(skylight+.000001),pow(atmosphere,vec3(1.-.5*sun)),horizon);
  pixel=mix(pixel,fog,opacity);
  if(fadeStyle>=0.){
    float edge=min(1.,(fadeStyle<.5?worldRange:viewRange)/farPlane);
    pixel=mix(pixel,atmosphere,edge*edge*edge*edge);
  }
  return pixel;
}
float weatherClosure(float dist,float limit,float farPlane){
  float reach=min(512.,farPlane);
  float blend=clamp(2.*(1.-limit/reach),0.,1.);
  return blend*clamp((dist-.35*limit)/(.65*limit),0.,1.);
}
float cloudAlpha(float opacity,float range,float mode){
  float fade=mode<.5?1.:1.-smoothstep(.5,exp2(3.-mode),range/256.);
  return opacity*opacity*fade;
}
`,ee=P+$+`
uniform vec4 cedarFog; // density, ceiling, fade style (-1 = off), weather end
uniform vec4 cedarDeck; // opacity, fade, time, light enabled
uniform sampler2D cedarLight;
float cedarHash(vec2 x){
  vec3 p=fract(vec3(x.xyx)*vec3(.11369,.13787,.09987));
  p+=dot(p,p.yzx+19.19);
  return fract((p.x+p.z)*p.y);
}
float cedarNoise(vec2 p){
  vec2 a=floor(p),f=smoothstep(vec2(0.),vec2(1.),fract(p));
  return mix(mix(cedarHash(a),cedarHash(a+vec2(1.,0.)),f.x),
             mix(cedarHash(a+vec2(0.,1.)),cedarHash(a+1.),f.x),f.y);
}
// Traverse only the grid cells between the bottom and top of a 4 m cloud
// deck. This gives the near edges real side walls and a separate normal.
vec3 cedarSteps(vec3 colour,vec3 d){
  if(d.y<.08||cedarDeck.x<=0.)return colour;
  float start=(128.-uCamPos.y)/d.y;
  if(start<=0.)return colour;
  vec2 p=(uCamPos.xz+start*d.xz+vec2(.8,.25)*cedarDeck.z)/12.;
  vec2 cell=floor(p),turn=sign(d.xz),stride=12./max(abs(d.xz),vec2(.00001));
  vec2 next=mix(fract(p),1.-fract(p),step(vec2(0.),d.xz))*stride;
  vec3 normal=vec3(0.,-1.,0.);
  float t=0.;
  for(int i=0;i<8;i++){
    float mass=.78*cedarNoise(cell*.19)+.22*cedarHash(cell);
    if(mass>.57){
      float alpha=cloudAlpha(cedarDeck.x,(start+t)*length(d.xz),cedarDeck.y);
      vec3 tint=mix(.65*sqrt(cedarSky),sqrt(cedarKey),clamp((t*d.y-.5)*.25,0.,1.));
      float rim=pow(max(0.,.5+.5*dot(normal,cedarSun)),4.);
      float scatter=.5*pow(max(0.,.5+.5*dot(d,cedarSun)),7.);
      return mix(colour,tint*(1.+(rim+scatter)*(1.-.5*cedarAir.y)),alpha);
    }
    vec2 axis=next.x<next.y?vec2(1.,0.):vec2(0.,1.);
    t=min(next.x,next.y);
    if(t*d.y>4.)break;
    vec2 change=turn*axis;
    normal=-vec3(change.x,0.,change.y);
    cell+=change;
    next+=axis*stride;
  }
  return colour;
}
vec3 cedarResolve(vec2 uv,float invZ){
  vec2 pitch=1./vec2(textureSize(cedarLight,0));
  vec3 sum=vec3(0.);
  float weights=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec4 tap=textureLod(cedarLight,uv+vec2(float(i),float(j))*pitch,0.);
    float w=exp2(-20.*abs(tap.a-invZ)/max(.01,invZ));
    sum+=w*tap.rgb;
    weights+=w;
  }
  return sum/max(.001,weights);
}
vec3 cedarComposite(vec3 colour,vec2 uv){
  float depth=textureLod(tND,uv,0.).a;
  vec3 v=cedarView(uv)/max(.00001,depth);
  vec3 w=uCamRot*v,d=normalize(w);
  if(depth>.00001){
    vec3 p=w+uCamPos;
    float n=cedarNoise((p.xy+.5*p.zz)*.09+cedarDeck.z*.002);
    float day=max(0.,cedarAir.x),sun=clamp(8.*cedarAir.x+.5,0.,1.);
    colour=cedarHaze(colour,cedarRim,cedarSky,dot(d,cedarSun),4.*length(v.xz),4.*length(w.xz),
      p.y+64.,n*n,day,sun,cedarAir.y,cedarFog.x,cedarFog.y,cedarFog.z,128.);
  }else colour=cedarSteps(colour,d);
  colour=mix(colour,cedarRim,weatherClosure(4.*length(v),cedarFog.w,128.));
  if(cedarDeck.w>.5)colour+=cedarResolve(uv,depth);
  return colour;
}
`,ae=K+Y+`
varying vec2 vUv;
void main(){
  vec2 xz=(vUv-.5)*64.-vec2(0.,7.);
  gl_FragColor=vec4(1.-deckShadow(vec3(xz.x,0.,xz.y)));
}`,O=(f,l)=>new j(f,f,{type:B,depthBuffer:!1,...l});function R(f,l,k,m={}){return new W({vertexShader:f.vertexShader,fragmentShader:l,uniforms:k,defines:m,depthWrite:!1,depthTest:!1})}function ye(f,l,k,m){let h,t,n,c,u,v,_=!1,d=!1;if(f.traverse(r=>{var s;const o=(s=r.material)==null?void 0:s.uniforms;o!=null&&o.uBanks&&o.uBcLit&&o.uSunDir&&o.uMoonDir&&(h=o),r.isDirectionalLight&&r.castShadow&&(t=r)}),!h||!t)throw Error("Missing shrine sky or light");const z=new g,N=new g,I=new S;let D,i;const a={cedarSun:{value:new g},cedarKey:{value:new S},cedarSky:{value:new S},cedarRim:{value:new S},cedarAir:{value:new w},cedarDeck:{value:new w},cedarFog:{value:new w},cedarTimes:{value:new g},cedarRays:{value:new w},cedarMatrix:{value:t.shadow.matrix},cedarShadow:{value:null},cedarWeather:{value:null},cedarLight:{value:null}};function T(){_&&(t.position.copy(z),t.updateMatrix(),t.updateMatrixWorld(!0),_=!1)}function C(){c==null||c.dispose(),v==null||v.dispose(),c=v=a.cedarWeather.value=null}function F(){C(),n==null||n.dispose(),u==null||u.dispose(),n=u=a.cedarLight.value=a.cedarShadow.value=null}function E(){T(),d&&m.invalidate(),d=!1,F(),i==null||i.dispose(),D=i=null,x=!1}let x=!1;function q(r,o,s){const e=k();if(x=!!(e.enabled&&e.sunbreakActive&&(e.Sunbreak_VL||e.Sunbreak_VANILLA_CLOUDS||e.Sunbreak_FOG_DENSITY||e.Sunbreak_DISTANT_FADE||e.Sunbreak_rain||e.Sunbreak_MODDED_FOG&&e.Sunbreak_range<32)),!x){(d||i)&&E();return}const p=h.uSunDir.value,y=p.y,b=a.cedarSun.value.copy(y>0?p:h.uMoonDir.value).normalize(),A=X(r.profile,r.current.minute),L=(U,V)=>U.value.set(A.a[V]).lerp(I.set(A.b[V]),A.t);L(a.cedarSky,"top"),L(a.cedarRim,"horizon"),s?a.cedarKey.value.copy(s):y>0?L(a.cedarKey,"sun"):a.cedarKey.value.setRGB(.18,.31,.64);const Z=e.cloudActive&&e.low&&e.castClouds;if(a.cedarAir.value.set(y,e.Sunbreak_rain,0,0),a.cedarTimes.value.set(e.Sunbreak_VL_DAY,e.Sunbreak_VL_MORNING_EVENING,e.Sunbreak_VL_NIGHT),a.cedarRays.value.set(e.Sunbreak_VL_STRENGTH,e.Sunbreak_VL_STRENGTH_RATIO,e.Sunbreak_VL_SAMPLES,Number(Z)),a.cedarDeck.value.set(e.Sunbreak_VANILLA_CLOUDS?e.Sunbreak_VANILLA_CLOUD_OPACITY:0,e.Sunbreak_VANILLA_CLOUD_FOG,o,0),a.cedarFog.value.set(e.Sunbreak_FOG_DENSITY,e.Sunbreak_FOG_HEIGHT,e.Sunbreak_DISTANT_FADE?e.Sunbreak_DISTANT_FADE_STYLE:-1,e.Sunbreak_MODDED_FOG?4*e.Sunbreak_range:128),!e.Sunbreak_VL){d&&(m.invalidate(),F()),d=!1;return}z.copy(t.position);const H=z.distanceTo(t.target.position);t.position.copy(b).multiplyScalar(H).add(t.target.position),_=!0,(!d||!N.equals(t.position))&&(N.copy(t.position),m.invalidate()),t.updateMatrix(),t.updateMatrixWorld(!0),d=!0}function G(r,o,s){if(!x)return r;if(D!==r){const e="if (uVolOn > 0.5)";if(!r.fragmentShader.includes(e))throw Error("Missing grove colour pass");const p=r.fragmentShader.replace("void main()",ee+`
void main()`).replace(e,`col=cedarComposite(col,vUv);
`+e);i==null||i.dispose(),i=R(r,p,{...r.uniforms,...a},{...r.defines}),D=r}if(a.cedarAir.value.z=o.near,a.cedarAir.value.w=o.far,d&&t.shadow.map){if(!u){n=O(1,{minFilter:M,magFilter:M});const{uCamRot:e,uCamPos:p,uProj:y,tND:b}=r.uniforms;u=R(r,Q,{uCamRot:e,uCamPos:p,uProj:y,tND:b,...a})}a.cedarRays.value.w?(c||(c=O(96),v=R(r,ae,h,{MARINE_VOLUME:1,WEATHER_DECK:1})),s.call(l,v,c),a.cedarWeather.value=c.texture):c&&C(),n.setSize(Math.max(1,l.rtND.width>>1),Math.max(1,l.rtND.height>>1)),a.cedarShadow.value=t.shadow.map.texture,s.call(l,u,n),a.cedarLight.value=n.texture,a.cedarDeck.value.w=1}return i}return{begin:q,end:T,select:G,dispose:E,get needsDepth(){return x}}}export{ye as sunbreak};
