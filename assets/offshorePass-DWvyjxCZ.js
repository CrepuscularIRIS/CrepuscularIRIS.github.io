import{o as re,s as te,c as ae}from"./offshoreWeather-Cepizbbl.js";import{V as F,E as G,b1 as ie,Y as I,B as Y,aY as H,b2 as z,q as J,R as $,aq as se,ar as le,as as ne,J as pe,K as ue}from"./index-BgG1q8oj.js";import{y as ce,B as fe}from"./tablePlan-Cgy8JAau.js";import{b as he,w as ve,o as N}from"./offshoreSky-CAA5_QQr.js";import"./WorldCanvas-CAdsIIz3.js";import"./react-three-fiber.esm-Dxf1xYhJ.js";import"./sceneHours-BmMCDglZ.js";import"./tick-BmaTPSRG.js";import"./build-C70lWX52.js";import"./kit-7LRS6E3H.js";import"./RoundedBoxGeometry-nJjSC7tl.js";import"./texlocal-3kLVhuTo.js";import"./negative-BZi0380_.js";import"./filmGrade-TDwt_aN5.js";import"./mats-CdsNEeRS.js";import"./surfaces-CKvbQLyB.js";import"./pbr-x0HkdIsF.js";import"./decals-CnIwF2zG.js";import"./sound-9-9IkfcM.js";const de=[[],[0],[0,3,1,2],[0,2,6,8,4,1,7,3,5],[0,2,8,10,5,7,13,15,1,3,9,11,4,6,12,14]];function me(p,d){const i=de[p][d%(p*p)];return[i%p,Math.floor(i/p)]}const ge=`
varying vec2 vPass;
void main(){
  vPass=uv;
  gl_Position=vec4(position.xy,0.,1.);
}
`,we=`
varying vec2 vPass;
uniform highp sampler3D uCloudField;
uniform float uDeckClock;
uniform vec4 uDeckClimate;
float seaNoise(vec3 p){return textureLod(uCloudField,p/64.,0.).r;}
${ve}
void main(){
  vec2 p=vPass*2.-1.;
  p*=15./max(.001,1.-.8*length(p));
  float c=phCover(p+cameraPosition.xz*(.001*uDeckClimate.x));
  gl_FragColor=vec4(c,0.,0.,1.);
}
`,X=`
uniform vec2 phOffset,phResolution,phGrid;
uniform float phPeriod;
uniform mat4 phInverse;
vec3 viewRay(vec2 uv){
  return normalize((phInverse*vec4(uv*2.-1.,1.,1.)).xyz);
}
`,ye=N(ce+fe)+X+`
void main(){
  vec2 pos=floor(gl_FragCoord.xy)*phPeriod+phOffset+.5;
  vec3 d=viewRay(pos/phResolution);
  vec4 c=d.y<.018?vec4(0.):phDecks(d,normalize(bcLight()));
  gl_FragColor=vec4(c.rgb*c.a,c.a);
}
`,Ce=X+`
uniform sampler2D phCurrent,phPrior;
uniform mat4 phPrevious;
uniform vec3 phShift;
uniform float phValid;
void main(){
  vec2 cell=(floor(gl_FragCoord.xy)-phOffset)/phPeriod;
  vec2 tc=(cell+.5)/phGrid;
  vec4 now=texture2D(phCurrent,tc);
  gl_FragColor=now;
  if(phValid<.5||all(lessThan(abs(cell-floor(cell+.5)),vec2(.01))))return;
  vec3 d=viewRay(gl_FragCoord.xy/phResolution);
  vec4 old=phPrevious*vec4(d+phShift*max(.05,d.y),0.);
  if(old.w<=0.)return;
  vec2 uv=old.xy/old.w*.5+.5;
  if(any(greaterThan(abs(uv-.5),vec2(.5))))return;
  vec4 lo=now,hi=now;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    vec4 sampleValue=texture2D(phCurrent,tc+vec2(float(i),float(j))/phGrid);
    lo=min(lo,sampleValue);
    hi=max(hi,sampleValue);
  }
  gl_FragColor=clamp(texture2D(phPrior,uv),lo,hi);
}
`;function Pe(p,d){const i=new Set,T=[];let P;return p.traverse(e=>{var R,x,k,S;const o=e.material;if(!(!((R=o==null?void 0:o.defines)!=null&&R.WEATHER_DECK)||!o.defines.MARINE_VOLUME||i.has(o))){if(i.add(o),(x=o.uniforms)!=null&&x.uBcLit){const r=o.fragmentShader,t=!o.uniforms.uWT;o.fragmentShader=N(r,t),t&&(P=o.uniforms),Object.assign(o.uniforms,d),T.push(()=>{o.fragmentShader=r;for(const f of Object.keys(d))delete o.uniforms[f]})}else if((S=(k=e.geometry)==null?void 0:k.attributes)!=null&&S.wet){const r=o.onBeforeCompile;o.defines.PH_SQUALL=1,o.onBeforeCompile=function(t,f){r.call(this,t,f),t.fragmentShader=N(t.fragmentShader),Object.assign(t.uniforms,d)},T.push(()=>{o.onBeforeCompile=r,delete o.defines.PH_SQUALL})}o.needsUpdate=!0}}),{sky:P,restore(){for(const e of T)e();for(const e of i)e.needsUpdate=!0}}}function L(p,d,i={}){return new se(p,d,{type:le,depthBuffer:!1,...i})}function Ge(p,d,i,T,P){const e={...re(),phProject:{value:new G},phViewer:{value:new F},phTemporal:{value:0}},o=new ie,R=new G,x=new F,k=new F,S=new F,r={phPeriod:{value:0},phOffset:{value:new I},phResolution:{value:new I},phGrid:{value:new I},phInverse:{value:new G},phShift:{value:new F},phValid:{value:0},phPrevious:{value:R},phCurrent:{value:null},phPrior:{value:null}};let t,f,l,n,h,u,c,g,D,V,O,y=0,q,K,Q;function E(a){const s=new ne({vertexShader:ge,fragmentShader:a,depthTest:!1,depthWrite:!1,defines:{MARINE_VOLUME:1,WEATHER_DECK:1},uniforms:{...t.sky,...r}});f??(f=new pe(2,2));const v=new ue(f,s);return v.frustumCulled=!1,v}function U(a,s){i.setRenderTarget(s),i.render(a,o)}function j(){u==null||u.dispose(),c==null||c.dispose(),g==null||g.dispose(),u=c=g=r.phCurrent.value=r.phPrior.value=e.phHistory.value=null,y=e.phTemporal.value=0}function W(){if(t){j(),t.restore(),h==null||h.dispose(),l==null||l.dispose(),n==null||n.dispose(),n=e.phCurtain.value=null,f==null||f.dispose();for(const a of[D,V,O])a==null||a.material.dispose();h=l=e.phMap.value=e.phMask.value=f=D=V=O=t=null}}function Z(a,s,v,_,m){const{width:w,height:C}=T.rtColor;(!u||w!==c.width||C!==c.height||r.phPeriod.value!==v)&&(j(),u=L(Math.ceil(w/v),Math.ceil(C/v)),c=L(w,C),g=L(w,C),r.phResolution.value.set(w,C),r.phGrid.value.set(u.width,u.height),r.phPeriod.value=v,r.phCurrent.value=u.texture);const M=e.phViewer.value;a.getWorldDirection(S);const b=m-Q;(q!==s||K!==_||b<0||b>.5||x.distanceTo(M)>4||S.dot(k)<.87)&&(y=0);const A=e.phProject.value;A.copy(a.matrixWorldInverse).setPosition(0,0,0).premultiply(a.projectionMatrix),r.phInverse.value.copy(A).invert(),r.phOffset.value.set(...me(v,y)),r.phValid.value=+(y>0),r.phPrior.value=c.texture;const B=r.phShift.value.subVectors(M,x).multiplyScalar(.001*P.uniforms.uDeckClimate.value.x);B.x+=e.phWind.value.x*(y?b:0),B.z+=e.phWind.value.y*(y?b:0),B.divideScalar(Math.max(.05,s.low?s.lowFloor*.001:s.mid?s.midFloor*.001:35)),U(V??(V=E(ye)),u),U(O??(O=E(Ce)),g);const oe=c;c=g,g=oe,e.phHistory.value=c.texture,e.phTemporal.value=1,Q=m,K=_,q=s,R.copy(A),x.copy(M),k.copy(S),y++}function ee(a,s,v,_){const m=P.current;if(!m.enabled||!m.cloudActive||!m.squallActive||(t??(t=Pe(p,e)),!t.sky))return W();const w=P.uniforms.uDeckClock.value;te(e,d,m,w,s,t.sky,_),e.phLower.value.w>0&&!n&&(n=new Y(ae(),256,256,H,z),n.minFilter=n.magFilter=J,n.wrapS=n.wrapT=$,n.needsUpdate=!0,e.phCurtain.value=n),e.phMode.value.x&&!l&&(l=new Y(he(),256,256,H,z),l.minFilter=l.magFilter=J,l.wrapS=l.wrapT=$,l.needsUpdate=!0,e.phMask.value=l),a.getWorldPosition(e.phViewer.value),o.position.copy(e.phViewer.value);const C=i.getRenderTarget();try{e.phMode.value.y?(h??(h=L(512,512,{format:H,type:z})),U(D??(D=E(we)),h),e.phMap.value=h.texture):h&&(h.dispose(),h=e.phMap.value=null);const M=m.Squall_CLOUDS_TEMPORAL_UPSCALING;M>1&&!v&&!e.phMode.value.x?Z(a,m,M,s,w):u&&j()}finally{i.setRenderTarget(C)}}return{prepare:ee,dispose:W}}export{Ge as offshorePass,me as sampleOffset};
