import{V as G,a2 as W,aU as P,a3 as z,a4 as T}from"./index-wv5RTnng.js";const B=[[.3,-.45,.154,.084,.007],[.3,.1,.066,.012,.003],[.3,.3,.088,.008,.004],[.3,.5,.11,.02,.125],[.3,.7,.108,.024,.15],[.3,.95,.01,.02,.25]],C=[[.18,-.3,-.41,.275,.132,.011],[.16,-.18,-.29,.3,.06,.012],[.15,.06,.19,.2875,.023,.0115],[.14,.15,.28,.207,.0115,.138],[.16,.24,.37,.115,.0115,.2875]],L=[[.03,-.55,.5,.32,0],[.02,-.4,.375,.15,0],[.02,-.1,1.875,.75,3],[.02,.21,.125,.5,2.5],[.04,.43,.5,.12,.12],[.02,.6,.03,.09,.375],[.03,.67,.05,.4,.625],[.04,.62,1.05,.4,.625],[.04,.64,.8,.4,.625],[.04,.95,3.3,2.9,.625],[.04,1.04,3.3,1.45,.375]],V=[[.1,.35,2.5],[.1,5.35,2.5],[5,5,0],[7,4,0],[9,0,0]],m=[];function f(o,r,t){m.push({key:"Flare_"+o,expr:t?"vec3("+t.join(",")+")*"+r:r})}B.forEach(([o,r,...t],l)=>f("BASELENS"+(l+1),`disc(p+a*(${r}),${o},1.)`,t));C.forEach(([o,r,t,...l],i)=>f("OVERLAPLENS"+(i+1),`disc(p+a*(${r}),${o},2.)*disc(p+a*(${t}),${o},2.)`,l));L.forEach(([o,r,...t],l)=>f("POINT"+(l+1),`glint(p+a*(${r}),${o})`,t));for(const[o,r,t,l,i]of[[1,.25,.43,.02,1.5],[6,.15,.3,.02,.5],[10,.18,.98,.01,2.5]])(o===6?V.slice(1):V).forEach((F,h)=>{const S=t-.03*h;f("RING"+(o+h),`arcEdge(p,a,${r},${S.toFixed(2)},${l})`,F.map(s=>s*i))});const Z=m.length;f("ANAMORPHICLENS","streak(p-a)");f("RAINBOW1","spectrum(p-a,.525,.2)*.29");f("RAINBOW2","spectrum(p-a,.225,.2)*.97");f("RAINBOW3","spectrum(p+4.*a,2.,.1)*.05");const k=`
uniform sampler2D aperture;
uniform float transmission[${m.length}],lensZoom,lensGain;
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
  ${m.map(({expr:o},r)=>`if(transmission[${r}]>.5) ${r<Z?"bounce":"directRay"}+=${o};`).join(`
  `)}
  float outer=clamp(2.5-3.*rho,0.,1.);
  float inner=min(1.,100.*dot(offset,offset));
  vec3 light=outer*(directRay+inner*bounce);
  if(emitter.z<0.)light=mix(light,dot(light,vec3(.299,.587,.114))*vec3(.33,.44,.65),.98);
  float flux=.25*(1.+length(pixel))*lensGain*openStop;
  return pixel+(1.-pixel)*clamp(light*(flux*flux)*abs(emitter.z),0.,1.);
}`,H=`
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
}`;function X(o,r,t){return o.y<=0||(t.copy(o).transformDirection(r.matrixWorldInverse),t.z>=0)||(t.applyMatrix4(r.projectionMatrix),Math.abs(t.x)>=1||Math.abs(t.y)>=1)?!1:(t.set(.5+.5*t.x,.5+.5*t.y,1),!0)}function K(o,r,t,l){const i=new Map,d=new G,F=new G,h=()=>t.current??(l==null?void 0:l()),S=e=>(e==null?void 0:e.enabled)&&e.flareActive&&e.Flare_LENS_FLARE;let s,n,c,u,v,A;o.traverse(e=>{var p;const a=(p=e.material)==null?void 0:p.uniforms;a!=null&&a.uMoonDir&&a.uSunDir&&a.uMoon&&a.uCloudLit&&!a.uShallow&&(s=a)});const N=()=>s.uSunDir.value.y<=0||s.uSunPower.value<=0,w=()=>N()?s.uMoonDir.value:s.uSunDir.value;function q(e){s&&(e.lookAt(F.copy(e.position).add(w())),e.rotateOnWorldAxis(e.up,.415),e.rotateX(-.24))}function b(e,a,p){return new T({vertexShader:e.vertexShader,fragmentShader:a,uniforms:p,defines:{...e.defines},toneMapped:e.toneMapped,depthTest:!1,depthWrite:!1})}function D(){n==null||n.dispose(),c==null||c.dispose(),u==null||u.dispose(),n=c=u=v=null;for(const e of i.values())e.dispose();i.clear()}function I(e,a,p,R,O){const g=h();if(!s||!S(g))return u&&D(),e;const j=g.sunpathActive?g.Sunpath_wetness:0;if(j>=1||!X(w(),a,d)||(d.z=N()?-Math.min(1,s.uMoon.value*4):Math.min(1,w().y*16,s.uSunPower.value),!d.z))return v=null,e;u||(n=new W(1,1,{type:z,depthBuffer:!1,minFilter:P,magFilter:P}),c=n.clone(),u=b(e,H,{depthField:{value:r.rtND.texture},emitter:{value:d},history:{value:null},response:{value:1},stepUV:{value:[0,0]}}));const $=a.projectionMatrix.elements[5]/1.37373871,M=u.uniforms;M.stepUV.value[0]=.006*$/a.aspect,M.stepUV.value[1]=.006*$,M.response.value=v===a&&A===p&&R>0?1-.875**(60*R):1,M.history.value=v?n.texture:null,O.call(r,u,c),v=a,A=p;const U=c;if(c=n,n=U,!i.has(e)){const x="#include <colorspace_fragment>",y=e.fragmentShader;if(!y.includes(x)||!y.includes("void main(){"))throw Error("Missing park camera pass");i.set(e,b(e,y.replace("void main(){",k+`
void main(){`).replace(x,x+`
 gl_FragColor.rgb=exposeGlass(gl_FragColor.rgb,vUv);`),{...e.uniforms,aperture:{value:null},emitter:{value:d},lensZoom:{value:1},lensGain:{value:0},transmission:{value:new Float32Array(m.length)}}))}const _=i.get(e),E=_.uniforms;return E.aperture.value=n.texture,E.lensGain.value=g.Flare_strength*(1-j),E.lensZoom.value=$,m.forEach(({key:x},y)=>{E.transmission.value[y]=Number(g[x])}),_}return{get needsDepth(){return!!S(h())},frame:q,select:I,dispose:D}}export{K as parkFlare,X as projectEmitter};
