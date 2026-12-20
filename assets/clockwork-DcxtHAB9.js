import{aF as V,R as U,l as q,L as Y,G as N,V as B,O as P,Y as H,Z as X,a0 as W,B as j,aq as Q,q as Z,i as J,n as K,a1 as $}from"./index-DaQwUq0f.js";import{t as ee}from"./intaglioTread-P5z_KgMG.js";function te(){const t=new Uint8Array(1048576);for(let s=0;s<512;s++)for(let c=0;c<512;c++){const b=c/32,l=s/18;let u=0,f=0,m=0;for(let T=0;T<=1;T++){const k=Math.floor(l)-T,A=b+k*.5,_=l-k,p=Math.hypot((A-Math.round(A))*1.72,_*.56);p>1||(u=Math.exp(-(((p-.91)*26)**2)),f=Math.exp(-(((p-.67)*29)**2)),m=p)}const h=4*(s*512+c);t[h]=Math.round(220*m),t[h+1]=Math.round(250*u),t[h+2]=Math.round(230*f),t[h+3]=Math.round(75+125*m+45*u-32*f)}const o=new V(t,512,512);return o.wrapS=o.wrapT=U,o.magFilter=q,o.minFilter=Y,o.generateMipmaps=!0,o.needsUpdate=!0,o}const D=`
vec3 roundNormal(vec3 n,vec3 axis,vec3 toward){
  float facing=clamp(dot(n,toward),0.,1.);
  return normalize(n+axis*inversesqrt(.001+facing));
}
vec3 brassTint(vec3 base,vec4 state){
  return mix(base,state.rgb,state.a);
}
float grassTag(vec3 n){
  return max(max(abs(n.x),abs(n.y)),abs(n.z))<.99?1.:0.;
}
`,ae=`
varying vec2 owlST;
varying vec3 owlT;
varying float owlSign;
uniform sampler2D ilSurface;
uniform vec4 relief,signalColour;
uniform vec3 toDay;
const float il_PARALLAX_QUALITY=40.,il_PARALLAX_MAX_REFINEMENTS=12.;
const float il_PARALLAX_SHADOW=1.,il_PARALLAX_SHADOW_QUALITY=20.;
`+D+ee+`
mat3 plumageAxes(vec3 pos,vec3 n){
  vec3 a=dFdx(pos),b=dFdy(pos);
  vec2 x=dFdx(owlST),y=dFdy(owlST);
  vec3 t=owlT-n*dot(n,owlT);
  t=dot(t,t)>1.e-12?normalize(t):normalize(cross(n,abs(n.y)<.98?vec3(0.,1.,0.):vec3(1.,0.,0.)));
  mat3 vertex=mat3(t,normalize(cross(n,t))*(owlSign<0.?-1.:1.),n);
  if(relief.z>.5||abs(x.x*y.y-x.y*y.x)<1.e-12)return vertex;
  vec3 plane=normalize(cross(a,b));
  vec3 p=cross(b,plane),q=cross(plane,a);
  return mat3(normalize(p*x.x+q*y.x),normalize(p*x.y+q*y.y),plane);
}
vec3 plumageColour(vec3 pos,inout vec3 n){
  mat3 basis=plumageAxes(pos,n);
  vec3 eye=-normalize(pos);
  vec3 dir=eye*basis;
  vec2 point=owlST*512.;
  vec2 dx=dFdx(owlST),dy=dFdy(owlST);
  vec2 p=point;
  float shade=1.;
  float size=relief.y;
  vec2 start=floor(point/size)*size;
  float amount=0.;
  vec3 bump=vec3(0.,0.,1.);
  vec3 l=mat3(viewMatrix)*toDay*basis;
  if(relief.x>.5&&dir.z>.02){
    float rate=max(1.e-6,max(length(dx),length(dy))*512./size);
    float rise=size*.25*.15;
    vec2 slope=-dir.xy/max(.15,dir.z)*rise;
    vec3 sun=vec3(l.xy*rise,max(l.z,.05));
    if(relief.x>1.5){
      vec2 tilt;
      ilSmooth(p,start,size,slope,sun,tilt,shade);
      amount=min(1.,pow(rate,-.1)/1.4);
      bump=normalize(vec3(tilt,2./rise));
    }else{
      ilStepped(p,start,size,slope,sun,bump,shade);
      amount=min(1.,.2*pow(rate,-.4));
    }
  }
  vec2 at=mix(point,p,amount)/512.;
  vec4 ink=textureGrad(ilSurface,at,dx,dy);
  vec2 tilt=vec2(textureGrad(ilSurface,at-vec2(1./512.,0.),dx,dy).a-textureGrad(ilSurface,at+vec2(1./512.,0.),dx,dy).a,
    textureGrad(ilSurface,at-vec2(0.,1./512.),dx,dy).a-textureGrad(ilSurface,at+vec2(0.,1./512.),dx,dy).a);
  vec3 local=normalize(vec3(tilt,.49));
  n=normalize(basis*mix(local,bump,.7*amount));
  if(relief.w>.5)n=roundNormal(n,basis[2],eye);
  vec3 coat=mix(vec3(.009,.037,.064),vec3(.035,.35,.33),ink.r);
  coat=brassTint(coat,signalColour);
  coat=mix(coat,vec3(.82,.385,.086),ink.g);
  return (coat+vec3(.05,.22,.3)*ink.b)*mix(1.,.3+.7*shade,amount);
}
`;function oe(n,t){Object.assign(n.uniforms,t),n.vertexShader=`attribute vec4 featherAxis;
    varying vec3 owlT;
    varying vec2 owlST;
    varying float owlSign;
  `+n.vertexShader.replace("#include <begin_vertex>",`
    #include <begin_vertex>
    owlT=mat3(modelViewMatrix)*featherAxis.xyz;
    owlSign=featherAxis.w;
    owlST=uv;
  `),n.fragmentShader=n.fragmentShader.replace("#include <common>",`#include <common>
`+ae).replace("#include <normal_fragment_maps>",`
    #include <normal_fragment_maps>
    diffuseColor.rgb*=plumageColour(-vViewPosition,normal);
  `)}function ne(n,t){n.uniforms.grassFix=t,n.vertexShader=D+`uniform bool grassFix;varying float grassClass;
`+n.vertexShader.replace("#include <begin_vertex>",`
    #include <begin_vertex>
    grassClass=grassFix?grassTag(normal):0.;
    transformed.x+=grassClass*.022*uv.y*uv.y;
  `),n.fragmentShader=`varying float grassClass;
`+n.fragmentShader.replace("#include <color_fragment>",`
    #include <color_fragment>
    diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.17,.44,.167),grassClass);
    totalEmissiveRadiance+=grassClass*vec3(.025,.057,.009);
  `)}const R=Math.PI*2;function re(){return{position:[1.94,1.38,-4.72],target:[2.44,1.06,-5.91],fov:39}}function ie(n){return[n.Clockwork_ENTITIES_PARALLAX?n.Clockwork_relief:0,n.Clockwork_ENTITIES_TEXTURE_RESOLUTION,+n.Clockwork_ENTITIES_VS_TBN,+n.Clockwork_ENTITIES_NORMAL_CLAMP]}function se(n){const t=new N,o=new N,s=new N;t.name="Evening watch",t.position.set(2.44,1.05,-5.91),t.rotation.y=-.48,t.add(o,s),o.position.y=.091,s.position.set(0,-.264,.035);const c={relief:{value:new P},signalColour:{value:new P},toDay:{value:new B},ilSurface:{value:te()}},b={value:!1},l=(e,a=.45,r=.33)=>new J({color:e,metalness:a,roughness:r}),u=l(15049809,.77),f=l(16764537,.54),m=l(1189685),h=l(8338473),T=l(16769186,.16),k=l(528152,.2,.16),A=l(14385971,.25),_=l(16777215,.22,.36);_.onBeforeCompile=e=>oe(e,c);const p=l(2586470,.04,.64);p.side=H,p.onBeforeCompile=e=>ne(e,b);const x=new X(1,40,24),v=new X(1,16,12);x.computeTangents(),x.setAttribute("featherAxis",x.getAttribute("tangent"));const M=new W(1,1,1,24),C=new j,L=new Q(1,1,6);function i(e,a,r,d,g,y,w=1,F=w,G=w){const S=new K(a,r);return S.position.set(d,g,y),S.scale.set(w,F,G),S.receiveShadow=!0,e.add(S),S}const I=(e,a,r,d,g,y,w)=>i(e,new $(y,w,10,64),a,r,d,g);i(t,M,m,0,-.636,-.13,.036,.82,.036),i(t,M,u,0,-.985,-.13,.096,.115,.096),i(t,M,m,0,-1.028,-.13,.144,.043,.144);for(const e of[-.33,-.91])i(t,M,u,0,e,-.13,.047,.037,.047);I(t,u,0,.032,-.11,.342,.014),I(t,f,0,.032,-.11,.314,.004);for(let e=0;e<24;e++){const a=e*R/24;i(t,C,e%3?u:f,.329*Math.sin(a),.032+.329*Math.cos(a),-.11,e%3?.005:.014,e%3?.019:.049,.01).rotation.z=-a}i(t,C,h,0,-.235,0,.53,.046,.13),i(t,C,f,0,-.259,0,.52,.006,.134),i(s,M,f,0,-.075,0,.005,.15,.005),i(s,v,u,0,-.15,0,.052,.052,.018),i(s,v,m,0,-.15,.016,.031,.031,.009),i(t,x,_,0,-.066,0,.181,.171,.14),i(o,x,_,0,.025,0,.199,.151,.143);const E=new Z(.03,.24,1,5),z=E.attributes.position;for(let e=0;e<z.count;e++){const a=E.attributes.uv.getY(e);z.setX(e,z.getX(e)*(1-a*a)),z.setZ(e,.12*a*a),z.setY(e,.24*a)}E.computeVertexNormals();for(const e of[-1,1]){const a=(r,d,g,y,w,F,G,S,O)=>i(r,d,g,e*y,w,F,G,S,O);a(o,L,m,.136,.135,-.01,.067,.153,.052).rotation.z=-e*.33,a(o,L,u,.153,.19,-.01,.022,.052,.022).rotation.z=-e*.33,a(t,x,_,.161,-.071,.049,.07,.142,.073).rotation.z=e*.31,a(o,v,T,.082,.026,.104,.102,.107,.036),a(o,v,m,.079,.019,.132,.079,.079,.019),I(o,u,.079*e,.019,.15,.069,.007),a(o,v,A,.079,.019,.151,.057,.057,.011),a(o,v,k,.079,.019,.161,.032,.04,.013),a(o,v,T,.079-.012*e,.038,.173,.009),a(o,x,m,.096,.102,.114,.105,.017,.021).rotation.z=e*.29;for(let r=0;r<3;r++)a(t,v,f,.052+.023*r,-.212,.053,.012,.025,.027);for(let r=0;r<9;r++)a(t,E,p,.211+.004*r,-.226,.006,1.14+.16*(r%3),.84+.057*r,.8).rotation.set(.09*e,e*(.2+r*.26),-e*(.33+.083*r))}return i(o,L,f,0,-.036,.157,.033,.072,.034).rotation.x=Math.PI,i(t,C,f,0,-.036,.14,.034,.034,.008).rotation.z=Math.PI/4,n.add(t),{update(e,a,r,d){const g=.5+.5*Math.cos(R*r/1440),y=1-Math.min(1,Math.max(0,(t.position.distanceTo(a.position)-1.6)/2.4));o.rotation.y=.24*Math.sin(d*.72),s.rotation.z=.36*Math.sin(3.2*d),A.emissive.setHex(16749347).multiplyScalar(e.Clockwork_EYES_LIGHTING?1.4+2*g:0),c.relief.value.fromArray(ie(e)),c.signalColour.value.set(.045,.48,.82,e.Clockwork_ENTITIES_STATUS_COLOR?.36*y:0),c.toDay.value.set(Math.sin(R*r/1440),.82,.52).normalize(),b.value=e.Clockwork_GENERAL_GRASS_FIX},dispose(){t.removeFromParent();const e=new Set([c.ilSurface.value]);t.traverse(a=>{a.isMesh&&(e.add(a.material),e.add(a.geometry))});for(const a of e)a.dispose()}}}function ue(n){let t;function o(){t==null||t.dispose(),t=null}return{shot:re(),update(s,c,b,l){if(!s.enabled||!s.clockworkActive)return o();t??(t=se(n)),t.update(s,c,b,l)},dispose:o}}export{ue as clockwork,re as clockworkView,ie as owlSettings};
