import{V as j,W as q,aE as L,H as z,z as I}from"./index-DaQwUq0f.js";const O=[[.3,-.45,.154,.084,.007],[.3,.1,.066,.012,.003],[.3,.3,.088,.008,.004],[.3,.5,.11,.02,.125],[.3,.7,.108,.024,.15],[.3,.95,.01,.02,.25]],k=[[.18,-.3,-.41,.275,.132,.011],[.16,-.18,-.29,.3,.06,.012],[.15,.06,.19,.2875,.023,.0115],[.14,.15,.28,.207,.0115,.138],[.16,.24,.37,.115,.0115,.2875]],T=[[.03,-.55,.5,.32,0],[.02,-.4,.375,.15,0],[.02,-.1,1.875,.75,3],[.02,.21,.125,.5,2.5],[.04,.43,.5,.12,.12],[.02,.6,.03,.09,.375],[.03,.67,.05,.4,.625],[.04,.62,1.05,.4,.625],[.04,.64,.8,.4,.625],[.04,.95,3.3,2.9,.625],[.04,1.04,3.3,1.45,.375]],_=[[.1,.35,2.5],[.1,5.35,2.5],[5,5,0],[7,4,0],[9,0,0]],v=[];function f(o,r,t){v.push({key:"Flare_"+o,expr:t?"vec3("+t.join(",")+")*"+r:r})}O.forEach(([o,r,...t],l)=>f("BASELENS"+(l+1),`disc(p+a*(${r}),${o},1.)`,t));k.forEach(([o,r,t,...l],u)=>f("OVERLAPLENS"+(u+1),`disc(p+a*(${r}),${o},2.)*disc(p+a*(${t}),${o},2.)`,l));T.forEach(([o,r,...t],l)=>f("POINT"+(l+1),`glint(p+a*(${r}),${o})`,t));for(const[o,r,t,l,u]of[[1,.25,.43,.02,1.5],[6,.15,.3,.02,.5],[10,.18,.98,.01,2.5]])(o===6?_.slice(1):_).forEach((g,s)=>{const n=t-.03*s;f("RING"+(o+s),`arcEdge(p,a,${r},${n.toFixed(2)},${l})`,g.map(i=>i*u))});const U=v.length;f("ANAMORPHICLENS","streak(p-a)");f("RAINBOW1","spectrum(p-a,.525,.2)*.29");f("RAINBOW2","spectrum(p-a,.225,.2)*.97");f("RAINBOW3","spectrum(p+4.*a,2.,.1)*.05");const B=`
uniform sampler2D aperture;
uniform float transmission[${v.length}],lensZoom,lensGain;
uniform vec3 emitter;

float disc(vec2 d,float r,float slope){
  float s=clamp((r-length(d))*(slope/r),0.,1.);
  return (s*s)*(s*s);
}
float glint(vec2 d,float r){
  return disc(d,r,1.5)+.5*disc(d,r*4.,1.);
}
float edgeProfile(vec2 delta){
  float q=min(1.,dot(delta,delta));
  float t=1.-q*q*q*q*q;
  return t*t*t*t*t;
}
float arcEdge(vec2 p,vec2 a,float radius,float shift,float gap){
  vec2 b=(p+a*shift)/radius;
  float h=max(0.,edgeProfile(b+a*(gap/radius))-edgeProfile(b));
  return h*sqrt(h);
}
float streak(vec2 delta){
  vec2 u=pow(abs(delta)*vec2(.07,2.),vec2(.85));
  float core=max(0.,1.-4.*length(u));
  return .75*core*core*core;
}
vec3 spectrum(vec2 delta,float radius,float width){
  float inward=(1.-length(delta)/radius)/width;
  return 1.-smoothstep(vec3(0.),vec3(1.),abs(vec3(1.,1.5,2.)-inward));
}
vec3 exposeGlass(vec3 pixel,vec2 uv){
  float openStop=texture2D(aperture,vec2(.5)).r;
  if(openStop<=0.)return pixel;
  vec2 scale=vec2(uTexel.y/uTexel.x,1.);
  vec2 offset=(emitter.xy-.5)*scale;
  float rho=length(offset);
  vec2 a=offset/lensZoom,p=(uv-.5)*scale/lensZoom;
  vec3 bounce=vec3(0.),directRay=vec3(0.);
  ${v.map(({expr:o},r)=>`if(transmission[${r}]>.5) ${r<U?"bounce":"directRay"}+=${o};`).join(`
  `)}
  float outer=clamp(2.5-3.*rho,0.,1.);
  float inner=min(1.,100.*dot(offset,offset));
  vec3 light=outer*(directRay+inner*bounce);
  if(emitter.z<0.)light=mix(light,dot(light,vec3(.299,.587,.114))*vec3(.33,.44,.65),.98);
  float flux=.25*(1.+length(pixel))*lensGain*openStop;
  return pixel+(1.-pixel)*clamp(light*(flux*flux)*abs(emitter.z),0.,1.);
}`,C=`
uniform sampler2D depthField,history;
uniform vec3 emitter;
uniform vec2 stepUV;
uniform float response;
void main(){
  float visible=0.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    vec2 tap=emitter.xy+stepUV*vec2(float(i),float(j));
    visible+=step(textureLod(depthField,tap,0.).a,.00001)/9.;
  }
  if(visible>0. && response<1.)visible=mix(texture2D(history,vec2(.5)).r,visible,response);
  gl_FragColor=vec4(visible);
}`;function Z(o,r,t){return o.y<=0||(t.copy(o).transformDirection(r.matrixWorldInverse),t.z>=0)||(t.applyMatrix4(r.projectionMatrix),Math.abs(t.x)>=1||Math.abs(t.y)>=1)?!1:(t.set(.5+.5*t.x,.5+.5*t.y,1),!0)}function X(o,r,t){const l=new Map,u=new j,w=new j,g=()=>{var e;return((e=t.current)==null?void 0:e.enabled)&&t.current.flareActive&&t.current.Flare_LENS_FLARE};let s,n,i,c,d,F;o.traverse(e=>{var p;const a=(p=e.material)==null?void 0:p.uniforms;a!=null&&a.uMoonDir&&a.uSunDir&&a.uMoon&&a.uCloudLit&&!a.uShallow&&(s=a)});const $=()=>s.uSunDir.value.y<=0||s.uSunPower.value<=0,E=()=>$()?s.uMoonDir.value:s.uSunDir.value;function G(e){s&&(e.lookAt(w.copy(e.position).add(E())),e.rotateOnWorldAxis(e.up,.415),e.rotateX(-.24))}function A(e,a,p){return new I({vertexShader:e.vertexShader,fragmentShader:a,uniforms:p,defines:{...e.defines},toneMapped:e.toneMapped,depthTest:!1,depthWrite:!1})}function N(){n==null||n.dispose(),i==null||i.dispose(),c==null||c.dispose(),n=i=c=d=null;for(const e of l.values())e.dispose();l.clear()}function P(e,a,p,b,V){if(!s||!g())return c&&N(),e;const x=t.current,D=x.sunpathActive?x.Sunpath_wetness:0;if(D>=1||!Z(E(),a,u)||(u.z=$()?-Math.min(1,s.uMoon.value*4):Math.min(1,E().y*16,s.uSunPower.value),!u.z))return d=null,e;c||(n=new q(1,1,{type:z,depthBuffer:!1,minFilter:L,magFilter:L}),i=n.clone(),c=A(e,C,{depthField:{value:r.rtND.texture},emitter:{value:u},history:{value:null},response:{value:1},stepUV:{value:[0,0]}}));const M=a.projectionMatrix.elements[5]/1.37373871,y=c.uniforms;y.stepUV.value[0]=.006*M/a.aspect,y.stepUV.value[1]=.006*M,y.response.value=d===a&&F===p&&b>0?1-.875**(60*b):1,y.history.value=d?n.texture:null,V.call(r,c,i),d=a,F=p;const W=i;if(i=n,n=W,!l.has(e)){const m="#include <colorspace_fragment>",h=e.fragmentShader;if(!h.includes(m)||!h.includes("void main(){"))throw Error("Missing park camera pass");l.set(e,A(e,h.replace("void main(){",B+`
void main(){`).replace(m,m+`
 gl_FragColor.rgb=exposeGlass(gl_FragColor.rgb,vUv);`),{...e.uniforms,aperture:{value:null},emitter:{value:u},lensZoom:{value:1},lensGain:{value:0},transmission:{value:new Float32Array(v.length)}}))}const R=l.get(e),S=R.uniforms;return S.aperture.value=n.texture,S.lensGain.value=x.Flare_strength*(1-D),S.lensZoom.value=M,v.forEach(({key:m},h)=>{S.transmission.value[h]=Number(x[m])}),R}return{get needsDepth(){return!!g()},frame:G,select:P,dispose:N}}export{X as parkFlare,Z as projectEmitter};
