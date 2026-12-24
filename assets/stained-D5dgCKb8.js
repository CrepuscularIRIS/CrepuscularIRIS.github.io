import{bZ as C,a7 as M,a6 as A,a8 as F,V as D,a5 as _,b_ as E,a1 as L,a2 as N,a3 as V}from"./index-CVQZXZsH.js";import{s as T}from"./stormCycle-B5tNGk0v.js";import{l as I,s as Y}from"./sceneHours-BmMCDglZ.js";import{s as B}from"./specimenCase-C-CjTTle.js";import{f as q}from"./recessShader-L98RuaNu.js";import"./RoundedBoxGeometry-CfPKsS5-.js";const U=`
float lightY(vec3 v){return dot(v,vec3(.299,.587,.114));}
vec3 dyeNeon(vec3 c){
  mat3 cones=mat3(
    .4122214708,.2119034982,.0883024619,
    .5363325363,.6806995451,.2817188376,
    .0514459929,.1073969566,.6299787005);
  vec3 f=pow(max(cones*c,0.),vec3(1./3.));
  vec3 lab=mat3(
    .2104542553,1.9779984951,.0259040371,
    .793617785,-2.428592205,.7827717662,
    -.0040720468,.4505937099,-.808675766)*f;
  float radius=length(lab.yz);
  if(radius>.0001)lab.yz*=min(1.7,.11/radius);
  f=mat3(1.,1.,1.,.3963377774,-.1055613458,-.0894841775,.2158037573,-.0638541728,-1.291485548)*lab;
  return mat3(
    4.0767416621,-1.2684380046,-.0041960863,
    -3.3077115913,2.6097574011,-.7034186147,
    .2309699292,-.3413193965,1.707614701)*(f*f*f);
}
vec3 glowMemory(vec3 old,vec3 flux,float timeScale){
  flux=clamp(flux,0.,1.);
  if(flux.g+flux.b<.05)flux.r*=.45;
  vec3 energy=mix(old,flux*flux/clamp(dot(old,vec3(1.)),.01,1.),1.-pow(.99,timeScale));
  vec3 col=sqrt(max(energy,0.));
  return col*pow(smoothstep(.003,.012,dot(col,vec3(1.))),timeScale);
}
float volumeFade(vec3 delta,float reach){
  if(reach<=0.)return 1.;
  vec3 p=abs(delta);
  float t=min(1.,2.*max(p.x,max(2.*p.y,p.z))/reach);
  return t*t<.5?0.:t*t;
}
`,O=q+U+`
uniform sampler2D ink;
uniform vec4 sun;
uniform vec3 colour;
uniform float influence,reach,scale,fill;
`,W=O+`
uniform mat4 previousClip;
uniform bool restart;
void main(){
  vec2 uv=gl_FragCoord.xy/ceil(pixels*.25);
  float z=axialAO(uv);
  vec3 p=viewAO(uv,z);
  vec3 lamp=vec3(0.);
  float scatter=grainAO(gl_FragCoord.xy+phase);
  vec2 radius=vec2(pixels.y/pixels.x,1.)*lens.y/(1.37373871*clamp(8.*z,4.,128.));
  for(int i=0;i<12;i++){
    float t=(float(i)+scatter)/12.;
    vec2 q=clamp(uv+t*radius*polarAO(t*16.2*2.*piAO),0.,1.);
    vec3 value=max(vec3(0.),texture2D(frameLit,q).rgb);
    float peak=max(value.r,max(value.g,value.b));
    float depth=1.-satAO(abs(axialAO(q)-z)*.5);
    lamp+=value*depth*smoothstep(.44,1.25,peak)/12.;
  }
  vec3 old=vec3(0.);
  if(!restart){
    vec4 prior=previousClip*vec4(p,1.);
    vec2 centre=.5+.5*prior.xy/max(.0001,prior.w);
    vec2 delta=polarAO(16.2*2.*piAO*scatter)*scatter*radius;
    vec4 sampleOld=texture2D(ink,centre+delta);
    float dz=satAO(abs(8.*prior.w-sampleOld.a)/16.);
    float cover=satAO(2.-2.*max(abs(centre.x-.5),abs(centre.y-.5)));
    vec3 valid=sampleOld.rgb*(1.-dz*dz);
    if(prior.w>0.)old=valid*valid*cover;
  }
  lamp*=smoothstep(.1,.3,length(lamp));
  gl_FragColor=vec4(glowMemory(old,lamp,scale),8.*z);
}
`,j=O+`
#include <packing>
uniform sampler2D keyMap;
uniform mat4 keyView;
uniform vec3 keyDir;
uniform bool hasShadow;
void main(){
  vec2 uv=gl_FragCoord.xy/pixels;
  vec4 c=texelFetch(frameLit,ivec2(gl_FragCoord.xy),0);
  gl_FragColor=c;
  vec4 g=geometryAO(uv);
  if(g.a<=1./planes.y)return;
  float z=1./g.a;
  vec3 n=normalize(mat3(worldFromEye)*(g.rgb*2.-1.));
  vec3 delta=mat3(worldFromEye)*viewAO(uv,z);
  float lit=satAO(dot(n,keyDir))*sun.y;
  if(hasShadow){
    vec3 shadow=(keyView*vec4(worldFromEye[3].xyz+delta,1.)).xyz;
    if(all(lessThanEqual(abs(shadow-.5),vec3(.5))))
      lit*=step(shadow.z-.00024,unpackRGBAToDepth(textureLod(keyMap,shadow.xy,0.)));
  }
  float exposed=smoothstep(.018,.68,lightY(c.rgb));
  float shade=(1.-lit)*(1.-exposed);
  if(fill<100.){
    float loss=pow(shade,4.)*(.5+.2*sun.y+.8*sun.z)*(1.-.5*sun.w);
    c.rgb*=1.+loss*(fill-100.)*.006;
  }else if(fill>100.){
    float lift=(fill-100.)*.002*shade;
    vec3 sky=colour/(lightY(colour)+.0001);
    c.rgb=mix(c.rgb,lightY(c.rgb)*sky,lift)+lift*(.024+.24*sqrt(max(c.rgb,0.)));
  }
  if(influence>0.){
    vec3 light=dyeNeon(texture2D(ink,uv).rgb);
    float spread=volumeFade(delta*8.,reach);
    float blend=spread*influence*smoothstep(0.,.03,dot(light,vec3(1.)));
    vec3 dye=normalize(max(light,0.)+.00001);
    vec3 target=dye*lightY(c.rgb)/max(.0001,lightY(dye));
    float lampShare=(.36+.34*shade)*(1.-smoothstep(.55,1.5,lightY(c.rgb)));
    c.rgb=mix(c.rgb,target,blend*lampShare);
  }
  gl_FragColor=c;
}
`;function P(n,l=!1){if(n==="Gem")return B;if(n==="Window")return{position:[-.21,1.34,1.03],target:[-.17,1.52,-2.22],fov:61};const u=l?-3.5:2;return{position:[u,1.62,2],target:[u-.83,1.58,-8.3],fov:65}}function G(n,l){const u=()=>new L(1,1,{type:N,depthBuffer:!1}),f=u(),x=new M,i=new A,a={pixels:new _,planes:new _,lens:new F,previousClip:new M,worldFromEye:new M,keyView:new M,keyMap:null,keyDir:new D,hasShadow:!1,sun:new F,colour:new A,ink:null,frameLit:f.texture,frameND:n.rtND.texture,influence:0,reach:0,fill:100,scale:1,phase:0,restart:!0},e=Object.fromEntries(Object.entries(a).map(([t,o])=>[t,{value:o}])),m=t=>new V({uniforms:e,fragmentShader:t,toneMapped:!1,depthTest:!1,depthWrite:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}"}),d=m(j);let r,c,k=!1,g=0;function S(){if(c==null||c.dispose(),r)for(const t of r)t.dispose();r=c=e.ink.value=null,k=!1}return{set(t,o,y,v,z){const s=I(o.profile,o.current.minute),p=Math.sin(s.elevation*Math.PI/180),h=t.downpourActive?T(z,t,s.minute,Date.UTC(v.getFullYear(),v.getMonth(),v.getDate())/864e5,y.position.y).rain:t.lanternmistActive?t.Lanternmist_rain:0;if(a.sun.set(p,Math.min(1,Math.max(0,.5+8*p)),Math.max(0,Math.sin(2*Math.PI*Y(o.profile,s))),h),a.colour.set(s.a.horizon).lerp(i.set(s.b.horizon),s.t),e.fill.value=t.Stained_AMBIENT_MULT,e.reach.value=E(t),e.influence.value=C("Stained_MCBL_INFLUENCE",t)?0:t.Stained_MCBL_INFLUENCE,!e.influence.value)return S();r??(r=[u(),u()]),c??(c=m(W))},select(t,o,y,v,z){const{w:s,h:p}=n,h=v||!k||s!==a.pixels.x||p!==a.pixels.y;a.pixels.set(s,p),a.planes.set(o.near,o.far);const b=o.projectionMatrix.elements;if(a.lens.set(b[0],b[5],b[8],b[9]),a.worldFromEye.copy(o.matrixWorld),e.hasShadow.value=!!(l!=null&&l.castShadow&&l.shadow.map),e.hasShadow.value?(e.keyMap.value=l.shadow.map.texture,a.keyView.copy(l.shadow.matrix),a.keyDir.subVectors(l.position,l.target.position).normalize()):(e.keyMap.value=null,a.keyDir.set(.35,a.sun.x,.72).normalize()),f.setSize(s,p),y.call(n,t,f),r){h&&(e.phase.value=0);for(const w of r)w.setSize(Math.ceil(s/4),Math.ceil(p/4));for(let w=0;w<(h?8:1);w++)e.restart.value=h&&w===0,e.scale.value=h?2:Math.min(8,Math.max(.05,z*120)),e.ink.value=r[g].texture,a.previousClip.multiplyMatrices(x,o.matrixWorld),g=1-g,y.call(n,c,r[g]),x.multiplyMatrices(o.projectionMatrix,o.matrixWorldInverse),e.phase.value=(e.phase.value+.618034)%1;e.ink.value=r[g].texture,k=!v}return d},dispose(){S(),f.dispose(),d.dispose()}}}function X(n,l,u,f){let x;l==="Neon"&&(f==null||f.traverse(e=>{e.isDirectionalLight&&e.castShadow&&(x=e)}));let i;function a(){i==null||i.dispose(),i=null}return{shot:P(l,u),get active(){return!!i},prepare(e,m,d,r,c){if(!n.params.enabled||l!=="Neon"||!e.enabled||!e.stainedActive||e.Stained_AMBIENT_MULT===100&&C("Stained_MCBL_INFLUENCE",e))return a();i??(i=G(n,x)),i.set(e,m,d,r,c)},select(e,m,d,r,c){return(i==null?void 0:i.select(e,m,d,r,c))??e},dispose:a}}export{X as stained,P as stainedView};
