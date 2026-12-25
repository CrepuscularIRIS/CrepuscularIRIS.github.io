import{o as re,s as te,c as ae}from"./offshoreWeather-vGKG0CUq.js";import{V as k,a8 as G,a$ as ie,a6 as I,aV as $,aW as H,b0 as z,q as J,R as X,a2 as le,a3 as se,a4 as ne,w as pe,v as ue}from"./index-wv5RTnng.js";import{_ as ce,B as fe}from"./WorldCanvas-TD1WdZ26.js";import{b as he,w as ve,o as N}from"./offshoreSky-gOY4uRmH.js";import"./react-three-fiber.esm-DoLE-ogL.js";import"./sceneHours-BmMCDglZ.js";import"./tick-BCSVfEC_.js";import"./negative-BZi0380_.js";import"./filmGrade-ADPIDazy.js";import"./mats-Ch7AA2wC.js";import"./RoundedBoxGeometry-ppwTAcbU.js";import"./surfaces-BcMte6sc.js";import"./pbr-BsRhVpLG.js";import"./texlocal-DvjFRfs5.js";import"./decals-Iy5Wko5b.js";import"./sound-9-9IkfcM.js";const de=[[],[0],[0,3,1,2],[0,2,6,8,4,1,7,3,5],[0,2,8,10,5,7,13,15,1,3,9,11,4,6,12,14]];function me(p,d){const i=de[p][d%(p*p)];return[i%p,Math.floor(i/p)]}const we=`
varying vec2 vPass;
void main(){
  vPass=uv;
  gl_Position=vec4(position.xy,0.,1.);
}
`,ge=`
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
`,Y=`
uniform vec2 phOffset,phResolution,phGrid;
uniform float phPeriod;
uniform mat4 phInverse;
vec3 viewRay(vec2 uv){
  return normalize((phInverse*vec4(uv*2.-1.,1.,1.)).xyz);
}
`,ye=N(ce+fe)+Y+`
void main(){
  vec2 pos=floor(gl_FragCoord.xy)*phPeriod+phOffset+.5;
  vec3 d=viewRay(pos/phResolution);
  vec4 c=d.y<.018?vec4(0.):phDecks(d,normalize(bcLight()));
  gl_FragColor=vec4(c.rgb*c.a,c.a);
}
`,Ce=Y+`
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
`;function Pe(p,d){const i=new Set,T=[];let P;return p.traverse(e=>{var R,x,_,S;const o=e.material;if(!(!((R=o==null?void 0:o.defines)!=null&&R.WEATHER_DECK)||!o.defines.MARINE_VOLUME||i.has(o))){if(i.add(o),(x=o.uniforms)!=null&&x.uBcLit){const r=o.fragmentShader,t=!o.uniforms.uWT;o.fragmentShader=N(r,t),t&&(P=o.uniforms),Object.assign(o.uniforms,d),T.push(()=>{o.fragmentShader=r;for(const f of Object.keys(d))delete o.uniforms[f]})}else if((S=(_=e.geometry)==null?void 0:_.attributes)!=null&&S.wet){const r=o.onBeforeCompile;o.defines.PH_SQUALL=1,o.onBeforeCompile=function(t,f){r.call(this,t,f),t.fragmentShader=N(t.fragmentShader),Object.assign(t.uniforms,d)},T.push(()=>{o.onBeforeCompile=r,delete o.defines.PH_SQUALL})}o.needsUpdate=!0}}),{sky:P,restore(){for(const e of T)e();for(const e of i)e.needsUpdate=!0}}}function V(p,d,i={}){return new le(p,d,{type:se,depthBuffer:!1,...i})}function je(p,d,i,T,P){const e={...re(),phProject:{value:new G},phViewer:{value:new k},phTemporal:{value:0}},o=new ie,R=new G,x=new k,_=new k,S=new k,r={phPeriod:{value:0},phOffset:{value:new I},phResolution:{value:new I},phGrid:{value:new I},phInverse:{value:new G},phShift:{value:new k},phValid:{value:0},phPrevious:{value:R},phCurrent:{value:null},phPrior:{value:null}};let t,f,s,n,h,u,c,w,b,D,O,y=0,q,K,Q;function E(a){const l=new ne({vertexShader:we,fragmentShader:a,depthTest:!1,depthWrite:!1,defines:{MARINE_VOLUME:1,WEATHER_DECK:1},uniforms:{...t.sky,...r}});f??(f=new pe(2,2));const v=new ue(f,l);return v.frustumCulled=!1,v}function U(a,l){i.setRenderTarget(l),i.render(a,o)}function W(){u==null||u.dispose(),c==null||c.dispose(),w==null||w.dispose(),u=c=w=r.phCurrent.value=r.phPrior.value=e.phHistory.value=null,y=e.phTemporal.value=0}function j(){if(t){W(),t.restore(),h==null||h.dispose(),s==null||s.dispose(),n==null||n.dispose(),n=e.phCurtain.value=null,f==null||f.dispose();for(const a of[b,D,O])a==null||a.material.dispose();h=s=e.phMap.value=e.phMask.value=f=b=D=O=t=null}}function Z(a,l,v,F,m){const{width:g,height:C}=T.rtColor;(!u||g!==c.width||C!==c.height||r.phPeriod.value!==v)&&(W(),u=V(Math.ceil(g/v),Math.ceil(C/v)),c=V(g,C),w=V(g,C),r.phResolution.value.set(g,C),r.phGrid.value.set(u.width,u.height),r.phPeriod.value=v,r.phCurrent.value=u.texture);const M=e.phViewer.value;a.getWorldDirection(S);const L=m-Q;(q!==l||K!==F||L<0||L>.5||x.distanceTo(M)>4||S.dot(_)<.87)&&(y=0);const A=e.phProject.value;A.copy(a.matrixWorldInverse).setPosition(0,0,0).premultiply(a.projectionMatrix),r.phInverse.value.copy(A).invert(),r.phOffset.value.set(...me(v,y)),r.phValid.value=+(y>0),r.phPrior.value=c.texture;const B=r.phShift.value.subVectors(M,x).multiplyScalar(.001*P.uniforms.uDeckClimate.value.x);B.x+=e.phWind.value.x*(y?L:0),B.z+=e.phWind.value.y*(y?L:0),B.divideScalar(Math.max(.05,l.low?l.lowFloor*.001:l.mid?l.midFloor*.001:35)),U(D??(D=E(ye)),u),U(O??(O=E(Ce)),w);const oe=c;c=w,w=oe,e.phHistory.value=c.texture,e.phTemporal.value=1,Q=m,K=F,q=l,R.copy(A),x.copy(M),_.copy(S),y++}function ee(a,l,v,F){const m=P.current;if(!m.enabled||!m.cloudActive||!m.squallActive||(t??(t=Pe(p,e)),!t.sky))return j();const g=P.uniforms.uDeckClock.value;te(e,d,m,g,l,t.sky,F),e.phLower.value.w>0&&!n&&(n=new $(ae(),256,256,H,z),n.minFilter=n.magFilter=J,n.wrapS=n.wrapT=X,n.needsUpdate=!0,e.phCurtain.value=n),e.phMode.value.x&&!s&&(s=new $(he(),256,256,H,z),s.minFilter=s.magFilter=J,s.wrapS=s.wrapT=X,s.needsUpdate=!0,e.phMask.value=s),a.getWorldPosition(e.phViewer.value),o.position.copy(e.phViewer.value);const C=i.getRenderTarget();try{e.phMode.value.y?(h??(h=V(512,512,{format:H,type:z})),U(b??(b=E(ge)),h),e.phMap.value=h.texture):h&&(h.dispose(),h=e.phMap.value=null);const M=m.Squall_CLOUDS_TEMPORAL_UPSCALING;M>1&&!v&&!e.phMode.value.x?Z(a,m,M,l,g):u&&W()}finally{i.setRenderTarget(C)}}return{prepare:ee,dispose:j}}export{je as offshorePass,me as sampleOffset};
