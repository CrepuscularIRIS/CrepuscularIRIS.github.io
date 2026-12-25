import{a6 as b,V as A,a7 as M,a9 as S,a8 as B,a2 as ae,a3 as re,a4 as ie}from"./index-wv5RTnng.js";import{l as ne,s as se}from"./sceneHours-BmMCDglZ.js";import{s as le}from"./stormColumns-C1S7Awib.js";import{s as ce}from"./stormCycle-DLZSJ31r.js";const U=`
uniform sampler2D depthMap;
uniform mat4 eyeWorld;
uniform vec4 projection;
uniform vec2 limits;
uniform vec2 inverseSize;
vec3 toRay(vec2 uv){
  return mat3(eyeWorld)*vec3((2.*uv-1.+projection.zw)/projection.xy,-1.);
}
float metres(vec2 uv,vec3 ray){
  float d=length(ray)/max(1.e-7,textureLod(depthMap,uv,0.).a);
  #if defined(LAKE) || defined(PALMS)
    // Transparent water does not write to the normal/depth buffer.
    #ifdef LAKE
      float water=-1.1;
    #else
      float water=0.;
    #endif
    if(eyeWorld[3].y>water&&ray.y<-.000001)d=min(d,(eyeWorld[3].y-water)*length(ray)/-ray.y);
  #endif
  return d;
}
`,fe=U+`
#include <packing>
uniform sampler2D shadeMap;
uniform mat4 shadeMatrix;
uniform vec3 keyDirection,clearLight,skyLight,dye;
uniform vec4 density;
uniform vec4 air;
uniform vec2 grid;
uniform float floorY;
uniform bool shadows;

float grain(vec3 cell){
  vec3 h=fract(cell*vec3(.1031,.103,.0973));
  h+=dot(h,h.yzx+33.33);
  return fract((h.x+h.y)*h.z);
}
float noiseField(vec3 p){
  vec3 a=floor(p),w=smoothstep(vec3(0.),vec3(1.),fract(p));
  vec3 b=vec3(1.,0.,0.);
  vec4 lo=vec4(grain(a),grain(a+b),grain(a+b.yxy),grain(a+b.xxy));
  vec4 hi=vec4(grain(a+b.yyx),grain(a+b.xyx),grain(a+b.yxx),grain(a+1.));
  vec4 layer=mix(lo,hi,w.z);
  return mix(mix(layer.x,layer.y,w.x),mix(layer.z,layer.w,w.x),w.y);
}
float sunAt(vec3 point){
  if(!shadows)return 1.;
  vec3 p=(shadeMatrix*vec4(point,1.)).xyz;
  if(any(lessThan(p,vec3(0.)))||any(greaterThan(p,vec3(1.))))return 1.;
  return step(p.z-.00024,unpackRGBAToDepth(textureLod(shadeMap,p.xy,0.)));
}
float massAt(vec3 point,float weight){
  vec3 p=(point-vec3(0.,floorY,0.))*limits.y;
  float h=max(p.y-3.,0.);
  float form=clamp((.4-noiseField(p*vec3(24.,2.,24.)/36.))*2.,0.,1.);
  float wear=1.-noiseField((p*vec3(1.,1./24.,1.)-form*vec3(1.,2.,1.))*200./36.);
  float cloud=max(0.,form-.4*wear)*exp(-.05*max(h-20.,0.));
  float rain=air.x*(.5*exp2(-.3*h)+exp2(-.06*h));
  vec2 layers=mix(density.xy,density.zw*air.z,weight*air.z);
  return dot(layers,vec2(exp2(-.15*h),cloud))+rain*.06;
}
vec3 coloured(vec3 original,float amount){
  return mix(original,dye*air.z*max(.025,dot(original,vec3(1./3.))),amount);
}
void main(){
  vec2 uv=gl_FragCoord.xy/grid;
  vec3 ray=toRay(uv),dir=normalize(ray);
  float span=min(limits.x,metres(uv,ray));
  float cosine=clamp(.5-.5*dot(dir,keyDirection),0.,1.);
  float phase=5.*(1.5*exp2(-15.*pow(cosine,.3))+exp2(-6.25*sqrt(cosine)));
  vec3 sun=clearLight*phase;
  vec3 sky=skyLight*(1.+5.*pow(.5+.5*dir.y,4.));
  vec3 glow=vec3(0.);
  float tau=1.;
  // Fixed strata keep high-frequency erosion coherent when panning.
  const int count=24;
  for(int i=0;i<count;i++){
    float z=pow(11.,(float(i)+.5)/float(count));
    float dt=z*log(11.)/(10.*float(count));
    vec3 offset=dir*(span*(z-1.)*.1);
    vec3 point=eyeWorld[3].xyz+offset;
    float weight=air.z*clamp(2.-length(offset.xz)*limits.y/128.,0.,1.);
    float opacity=1.-exp(-massAt(point,weight)*dt*span*limits.y/8.);
    vec3 incoming=coloured(sky,weight)+sunAt(point)*coloured(sun,weight);
    glow+=tau*opacity*incoming;
    tau*=1.-opacity;
  }
  // Store opacity directly so interpolation preserves an empty column exactly.
  gl_FragColor=vec4(glow,1.-tau);
}
`,de=U+`
uniform sampler2D frameMap,volume;
uniform vec4 air; // rain, bloom, region weight, rod adaptation
uniform vec4 cave; // activation, sky darkening, falloff, enclosure
uniform vec3 dye,horizon;
uniform vec2 shore,grid;
vec4 integrate(vec2 uv,float d){
  vec2 cell=uv*grid-.5;
  vec2 f=fract(cell);
  vec4 total=vec4(0.);
  float weight=0.;
  for(int n=0;n<4;n++){
    vec2 i=vec2(n%2,n/2);
    vec2 at=(floor(cell)+i+.5)/grid;
    float z=min(limits.x,metres(at,toRay(at)));
    vec2 tent=mix(1.-f,f,i);
    float w=tent.x*tent.y/(.001+abs(z-d));
    total+=w*textureLod(volume,at,0.);
    weight+=w;
  }
  return total/weight;
}
vec3 diffuseGlow(vec2 uv){
  vec3 blur=vec3(0.);
  for(int i=0;i<12;i++){
    float n=float(i)+.5;
    vec2 shift=vec2(cos(n*2.4),sin(n*2.4))*sqrt(n)*2.;
    blur+=textureLod(frameMap,uv+shift*inverseSize,0.).rgb;
  }
  return blur/12.;
}
void main(){
  vec2 uv=gl_FragCoord.xy*inverseSize;
  vec3 ray=toRay(uv),dir=normalize(ray);
  float range=metres(uv,ray);
  bool sky=range>1.e6;
  vec4 src=textureLod(frameMap,uv,0.);
  #if defined(TUNNEL)
    if(!sky){
      float t=exp2(-.0033*cave.w*max(0.,range*limits.y-1.));
      src.rgb=mix(vec3(.033),src.rgb,t);
    }
  #elif defined(SHELTER)
    float fraction=min(range/limits.x,1.);
    float fade=cave.z>0.?1.-pow(1.-fraction*fraction,cave.z):0.;
    float slope=.001+.999*exp(-7.*clamp(.5+.5*dir.y,0.,1.));
    vec3 veil=dye*fade*slope;
    float rim=clamp(1.-pow(max(dir.y-.6,0.)*5.,2.),0.,1.);
    src.rgb=mix(src.rgb+veil*cave.x,veil,sky?cave.y*rim*rim*cave.x:0.);
  #else
    float d=min(limits.x,range);
    vec4 mist=integrate(uv,d);
    if(sky)src.rgb*=shore.x;
    else if(shore.y>0.){
      float fade=smoothstep(2./3.,1.,range/shore.y)*exp(-160.*pow(max(0.,dir.y),2.));
      src.rgb=mix(src.rgb,horizon*shore.x,fade);
    }
    src.rgb=src.rgb*(1.-mist.a)+mist.rgb;
    if(air.y>0.&&mist.a>0.){
      float edge=2.*max(abs(uv.x-.5),abs(uv.y-.5));
      float amount=clamp(mist.a*air.y*.75*(1.+air.x)*(1.-.3*air.w),0.,1.);
      src.rgb=mix(src.rgb,diffuseGlow(uv),amount*(1.-pow(edge,15.)));
    }
  #endif
  gl_FragColor=src;
}
`,ue={Lake:{position:[6.3,1.08,-3.35],target:[6.3,-1.05,-23],fov:61},Palms:{position:[6.5,1.02,-5],target:[5.2,1.96,-18],fov:68},Cedar:{position:[-.5,1.4,2.4],target:[-2.2,2.05,-9],fov:68},Shelter:{position:[-8.25,1.46,-4.36],target:[-6.74,1.8,-7.55],fov:61},Tunnel:{position:[.31,1.22,20.2],target:[.56,1.33,4.6],fov:60}},me={Lake:"SWAMP",Palms:"JUNGLE",Cedar:"DARKFOREST"},f=a=>Math.max(0,Math.min(a,1)),R=(a,t,s,u)=>t+(a-t)*2**(-s/u);function I(a,t){const s=t?10*Math.log2(100):3;return a<=s?0:R(0,1,a-s,3)}function pe(a){const t=(a+1)%1*24e3,s=f((t-22e3)/2e3)+f(1-t/2e3),u=f(t/2e3)*f((12e3-t)/2e3),r=f((t-1e4)/2e3)*f((14e3-t)/2e3),n=f((t-13e3)/2e3)*f((23e3-t)/2e3);return[.01*s+.05*r+.2*n,.05*(s+n),s+u+r+n]}function ge(a,t){return f(a==="Lake"?(-t.z+1)/4:a==="Palms"?(14-t.x)/7:(9-t.z)/6)}function he(a,t,s,u){const r=u.lowlands,n=me[r],l=r==="Shelter",v=()=>new ae(1,1,{type:re,depthBuffer:!1}),p=v(),i=n?v():null,w=l?le(s):null,k=new b,K=new A,o={depthMap:a.rtND.texture,eyeWorld:new B,projection:new S,inverseSize:new b,limits:new b({Lake:52,Palms:68,Cedar:42,Shelter:27,Tunnel:30}[r],n?2:8),shadeMap:null,shadeMatrix:new B,keyDirection:new A,clearLight:new M,skyLight:new M,dye:new A,density:new S,grid:new b,air:new S,floorY:r==="Lake"?-1.1:0,frameMap:null,volume:(i==null?void 0:i.texture)??null,cave:new S,horizon:new M,shore:new b,shadows:!1},L=Object.fromEntries(Object.entries(o).map(([e,c])=>[e,{value:c}])),O=e=>new ie({defines:{[r.toUpperCase()]:1},uniforms:L,fragmentShader:e,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",toneMapped:!1,depthTest:!1,depthWrite:!1}),N=n?O(fe):null,W=O(de);let d,C,z,E=0,D=0;n&&t.traverse(e=>{e.isDirectionalLight&&e.castShadow&&(d=e)});const P=new M;function q(e,c,_,y,g,h){if(!n){if(l){w.move(c.position,k);const ee=Math.floor((c.position.x-k.x)*8),te=Math.floor((c.position.z-k.y)*8),T=w.map.image.data[te*512+ee]>c.position.y+.12,Y=e.Lowlands_OLD_CAVE_DETECTION;g||(E=T?E+y:0,D=T?I(E,Y):R(D,0,y,1));const oe=g?T?I(e.Lowlands_elapsed,Y):0:D;o.dye.set(e.Lowlands_CaveFogColor_R,e.Lowlands_CaveFogColor_G,e.Lowlands_CaveFogColor_B),o.cave.set(oe,+e.Lowlands_CAVE_FOG_DARKEN_SKY,e.Lowlands_CaveFogFallOff,0)}else o.cave.w=e.Lowlands_enclosure;return}const{profile:G,current:{minute:V}}=_,m=ne(G,V),J=Date.UTC(h.getFullYear(),h.getMonth(),h.getDate())/864e5,Q=e.downpourActive?ce(u.downpour,e,V,J,c.position.y).rain:0,x="Lowlands_"+n+"_",F=ge(r,c.position);g||(z=z==null?F:R(z,F,y,60));const X=e.Lowlands_PER_BIOME_ENVIRONMENT&&e[x+"ENV"]?g?F:z:0,[Z,$,j]=pe(se(G,m));C=e.Lowlands_VL_RENDER_RESOLUTION,o.density.set(Z,$,j*e[x+"UNIFORM_DENSITY"],j*e[x+"CLOUDY_DENSITY"]),o.dye.set(e[x+"R"],e[x+"G"],e[x+"B"]),o.air.set(Q,e.Lowlands_BLOOMY_FOG,X,m.night),o.shore.set(e.Lowlands_Sky_Brightness??1,e.Lowlands_BorderFog?265:0),o.horizon.set(m.a.horizon).lerp(P.set(m.b.horizon),m.t),o.skyLight.copy(o.horizon).multiplyScalar(.43).addScalar(.018),o.clearLight.set(m.a.sun).lerp(P.set(m.b.sun),m.t).multiplyScalar(.17*m.power)}function H(e,c,_){const{width:y,height:g}=e.image,h=c.projectionMatrix.elements;return o.inverseSize.set(1/y,1/g),o.projection.set(h[0],h[5],h[8],h[9]),o.eyeWorld.copy(c.matrixWorld),L.frameMap.value=e,i&&(L.shadows.value=!!(d!=null&&d.castShadow&&d.shadow.map),d&&d.getWorldPosition(o.keyDirection).sub(d.target.getWorldPosition(K)).normalize(),L.shadows.value&&(L.shadeMap.value=d.shadow.map.texture,o.shadeMatrix.copy(d.shadow.matrix)),o.grid.set(Math.max(1,Math.round(y*C)),Math.max(1,Math.round(g*C))),i.setSize(o.grid.x,o.grid.y),_.call(a,N,i)),p.setSize(y,g),_.call(a,W,p),p.texture}return{update:q,paint:H,dispose(){for(const e of[p,i,w,N,W])e==null||e.dispose()}}}function Le(a,t,s,u){let r;function n(){r==null||r.dispose(),r=null}return{shot:ue[u.lowlands],get active(){return!!r},begin(l,v,...p){const i=v.userData;if(!a.params.enabled||!l.enabled||!l.lowlandsActive||l.Lowlands_CAVE_FOG===!1||i.lakeDive||i.bayDive||i.grotto||i.shelf){n();return}r??(r=he(a,t,s,u)),r.update(l,v,...p)},finish(l,v,p,i){const w=l.tComp.value;try{return l.tComp.value=r.paint(w,v,p),i()}finally{l.tComp.value=w}},dispose:n}}export{ge as areaWeight,I as caveWeight,pe as localFog,Le as lowlandAir};
