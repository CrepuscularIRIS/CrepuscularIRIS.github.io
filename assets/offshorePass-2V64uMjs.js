import{o as ie,s as se,c as le}from"./offshoreWeather-BJZPjkj0.js";import{V as F,H as I,b5 as ne,$ as z,E as X,b0 as N,b6 as K,t as Y,R as Z,as as pe,at as ue,au as ce,K as fe,O as he}from"./index-B_hssQgy.js";import{y as ve,B as me}from"./tablePlan-CntqvbXO.js";import{b as de,w as ge,o as q}from"./offshoreSky-CHbMSR7q.js";import"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./mats-Dmom_CsZ.js";import"./surfaces-Dw-a4Hfm.js";import"./pbr-CQEwblQd.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const we=[[],[0],[0,3,1,2],[0,2,6,8,4,1,7,3,5],[0,2,8,10,5,7,13,15,1,3,9,11,4,6,12,14]];function ye(p,f){const i=we[p][f%(p*p)];return[i%p,Math.floor(i/p)]}const Ce=`
varying vec2 vPass;
void main(){
  vPass=uv;
  gl_Position=vec4(position.xy,0.,1.);
}
`,Pe=`
varying vec2 vPass;
uniform highp sampler3D uCloudField;
uniform float uDeckClock;
uniform vec4 uDeckClimate;
float seaNoise(vec3 p){return textureLod(uCloudField,p/64.,0.).r;}
${ge}
void main(){
  vec2 p=vPass*2.-1.;
  p*=15./max(.001,1.-.8*length(p));
  float c=phCover(p+cameraPosition.xz*(.001*uDeckClimate.x));
  gl_FragColor=vec4(c,0.,0.,1.);
}
`,ee=`
uniform vec2 phOffset,phResolution,phGrid;
uniform float phPeriod;
uniform mat4 phInverse;
vec3 viewRay(vec2 uv){
  return normalize((phInverse*vec4(uv*2.-1.,1.,1.)).xyz);
}
`,xe=q(ve+me)+ee+`
void main(){
  vec2 pos=floor(gl_FragCoord.xy)*phPeriod+phOffset+.5;
  vec3 d=viewRay(pos/phResolution);
  vec4 c=d.y<.018?vec4(0.):phDecks(d,normalize(bcLight()));
  gl_FragColor=vec4(c.rgb*c.a,c.a);
}
`,Se=ee+`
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
`;function Me(p,f){const i=new Set,b=[];let P;return p.traverse(e=>{var T,x,R,S;const o=e.material;if(!(!((T=o==null?void 0:o.defines)!=null&&T.WEATHER_DECK)||!o.defines.MARINE_VOLUME||i.has(o))){if(i.add(o),(x=o.uniforms)!=null&&x.uBcLit){const t=o.fragmentShader,r=!o.uniforms.uWT;o.fragmentShader=q(t,r),r&&(P=o.uniforms),Object.assign(o.uniforms,f),b.push(()=>{o.fragmentShader=t;for(const h of Object.keys(f))delete o.uniforms[h]})}else if((S=(R=e.geometry)==null?void 0:R.attributes)!=null&&S.wet){const t=o.onBeforeCompile;o.defines.PH_SQUALL=1,o.onBeforeCompile=function(r,h){t.call(this,r,h),r.fragmentShader=q(r.fragmentShader),Object.assign(r.uniforms,f)},b.push(()=>{o.onBeforeCompile=t,delete o.defines.PH_SQUALL})}o.needsUpdate=!0}}),{sky:P,restore(){for(const e of b)e();for(const e of i)e.needsUpdate=!0}}}function D(p,f,i={}){return new pe(p,f,{type:ue,depthBuffer:!1,...i})}function Ke(p,f,i,b,P){const e={...ie(),phProject:{value:new I},phViewer:{value:new F},phTemporal:{value:0}},o=new ne,T=new I,x=new F,R=new F,S=new F,t={phPeriod:{value:0},phOffset:{value:new z},phResolution:{value:new z},phGrid:{value:new z},phInverse:{value:new I},phShift:{value:new F},phValid:{value:0},phPrevious:{value:T},phCurrent:{value:null},phPrior:{value:null}};let r,h,l,n,v,u,c,g,O,V,E,y=0,Q,U,$,J;function j(a){const s=new ce({vertexShader:Ce,fragmentShader:a,depthTest:!1,depthWrite:!1,defines:{MARINE_VOLUME:1,WEATHER_DECK:1},uniforms:{...r.sky,...t}});h??(h=new fe(2,2));const m=new he(h,s);return m.frustumCulled=!1,m}function W(a,s){i.setRenderTarget(s),i.render(a,o)}function A(){u==null||u.dispose(),c==null||c.dispose(),g==null||g.dispose(),u=c=g=t.phCurrent.value=t.phPrior.value=e.phHistory.value=null,y=e.phTemporal.value=0}function B(){if(r){A(),r.restore(),v==null||v.dispose(),l==null||l.dispose(),n==null||n.dispose(),n=e.phCurtain.value=null,h==null||h.dispose();for(const a of[O,V,E])a==null||a.material.dispose();v=l=e.phMap.value=e.phMask.value=h=O=V=E=r=null}}function oe(a,s,m,k,_,d){const{width:w,height:C}=b.rtColor;(!u||w!==c.width||C!==c.height||t.phPeriod.value!==m)&&(A(),u=D(Math.ceil(w/m),Math.ceil(C/m)),c=D(w,C),g=D(w,C),t.phResolution.value.set(w,C),t.phGrid.value.set(u.width,u.height),t.phPeriod.value=m,t.phCurrent.value=u.texture);const M=e.phViewer.value;a.getWorldDirection(S);const L=_-$,re=f==="beach-1"&&!d&&k===U+1;(Q!==s||(d!==J||U!==k&&!re)||L<0||L>.5||x.distanceTo(M)>4||S.dot(R)<.87)&&(y=0);const G=e.phProject.value;G.copy(a.matrixWorldInverse).setPosition(0,0,0).premultiply(a.projectionMatrix),t.phInverse.value.copy(G).invert(),t.phOffset.value.set(...ye(m,y)),t.phValid.value=+(y>0),t.phPrior.value=c.texture;const H=t.phShift.value.subVectors(M,x).multiplyScalar(.001*P.uniforms.uDeckClimate.value.x);H.x+=e.phWind.value.x*(y?L:0),H.z+=e.phWind.value.y*(y?L:0),H.divideScalar(Math.max(.05,s.low?s.lowFloor*.001:s.mid?s.midFloor*.001:35)),W(V??(V=j(xe)),u),W(E??(E=j(Se)),g);const ae=c;c=g,g=ae,e.phHistory.value=c.texture,e.phTemporal.value=1,$=_,U=k,J=d,Q=s,T.copy(G),x.copy(M),R.copy(S),y++}function te(a,s,m,k,_=!1){const d=P.current;if(!d.enabled||!d.cloudActive||!d.squallActive||(r??(r=Me(p,e)),!r.sky))return B();const w=P.uniforms.uDeckClock.value;se(e,f,d,w,s,r.sky,k),e.phLower.value.w>0&&!n&&(n=new X(le(),256,256,N,K),n.minFilter=n.magFilter=Y,n.wrapS=n.wrapT=Z,n.needsUpdate=!0,e.phCurtain.value=n),e.phMode.value.x&&!l&&(l=new X(de(),256,256,N,K),l.minFilter=l.magFilter=Y,l.wrapS=l.wrapT=Z,l.needsUpdate=!0,e.phMask.value=l),a.getWorldPosition(e.phViewer.value),o.position.copy(e.phViewer.value);const C=i.getRenderTarget();try{e.phMode.value.y?(v??(v=D(512,512,{format:N,type:K})),W(O??(O=j(Pe)),v),e.phMap.value=v.texture):v&&(v.dispose(),v=e.phMap.value=null);const M=d.Squall_CLOUDS_TEMPORAL_UPSCALING;M>1&&!m&&!e.phMode.value.x?oe(a,d,M,s,w,_):u&&A()}finally{i.setRenderTarget(C)}}return{prepare:te,dispose:B}}export{Ke as offshorePass,ye as sampleOffset};
