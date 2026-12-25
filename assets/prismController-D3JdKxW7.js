import{V as b,aP as te,bS as B,a2 as ae,aU as V,a3 as ie,a4 as oe,a9 as F}from"./index-uakagQcP.js";const re=[[.3,-.45,.154,.084,.007],[.3,.1,.066,.012,.003],[.3,.3,.088,.008,.004],[.3,.5,.11,.02,.125],[.3,.7,.108,.024,.15]],se=[[.18,-.3,-.41,.025,.012,.001],[.16,-.18,-.29,.05,.01,.002],[.15,.06,.19,.0375,.003,.0015],[.14,.15,.28,.027,.0015,.018],[.16,.24,.37,.015,.0015,.0375]],le=[[.08,-.28,-.39,.0375,.018,.0015],[.08,-.2,-.31,.025,.005,.001],[.12,.06,.19,.05,.004,.002],[.12,.15,.28,.027,.0015,.018],[.12,.24,.37,.01,.001,.025]],ne=[[.03,-.55,.5,.32,0],[.02,-.4,.375,.15,0],[.04,.43,.5,.12,.12],[.02,.6,.03,.09,.375],[.03,.67,.05,.4,.625]],L=c=>"vec3("+c.join(",")+")",ce=`
uniform vec4 optic; // light offset in UV, projection scale, aspect
uniform vec4 response; // multiplier, elevation, visible flux, lunar flag
uniform bool squareStop;
float pupil(vec2 delta){
  if(!squareStop)return length(delta);
  vec2 fourth=delta*delta;
  fourth*=fourth;
  return 3.*sqrt(length(fourth));
}
float blurStop(vec2 delta,float radius,float falloff){
  float w=clamp((1.-pupil(delta)/radius)*falloff,0.,1.);
  return w*w*w*w;
}
float rimStop(vec2 delta,float radius){
  float r=min(1.,pupil(delta)/radius);
  float q=r*r;
  q=1.-q*q*q*q*q;
  return q*q*q*q*q;
}
vec3 prismBand(vec2 delta,float radius,float width){
  float x=max(0.,1.-length(delta)/radius)/width;
  return 1.-smoothstep(vec3(0.),vec3(1.),abs(x-vec3(1.,1.5,2.)));
}
`;function pe(c){const t=c==="CU"||c==="CR",p=c==="LUX",u=[];for(const[l,a,...o]of[...re,t?[.3,.9,.007,.014,.175]:[.3,.95,.01,.02,.25]])u.push(L(o)+"*blurStop(p+a*("+a+"),"+l+",1.)");for(const[l,a,o,...n]of t?le:se)u.push(L(n)+"*blurStop(p+a*("+a+"),"+l+",2.)*blurStop(p+a*("+o+"),"+l+",2.)");ne.forEach(([l,a,...o],n)=>{t&&(o=n===4?[.0525,.0825,.225]:o.map(r=>r*.3));const v="p+a*("+a+")";u.push(L(o)+"*pointGain*(blurStop("+v+","+l+",1.5)+.5*blurStop("+v+","+4*l+",1.))")});for(const[l,a,o,...n]of t?[[.22,.44,.46,.15,.525,3.75],[.15,.98,.99,.375,1,6.375]]:[[.25,.43,.45,.15,.525,3.75],[.18,.98,.99,.375,2.5,6.375]])u.push(L(n)+"*ringGain*pow(clamp(rimStop(p+a*"+o+","+l+")-rimStop(p+a*"+a+","+l+"),0.,1.),1.5)");return ce+`
vec3 prismExposure(vec2 uv,vec3 pixel,float mask){
  vec2 aspect=vec2(optic.w,1.);
  vec2 axis=optic.xy*aspect;
  float distanceToAxis=length(axis);
  float exitFade=clamp(distanceToAxis*3.-1.5,0.,1.);
  if(exitFade>=.999||mask<=0.)return pixel;
  float zoom=optic.z/1.37373871;
  if(squareStop)zoom=sqrt(zoom);
  vec2 p=(uv-.5)*aspect/zoom;
  vec2 a=axis/zoom;
  float h=response.y;
  float day=h<0.?clamp(h+.375,0.,.75)*1.33333:clamp(h+.03125,0.,.0625)*16.;
  float pointGain=${t?"(.5+.5*day)":"1."};
  float ringGain=${t?"1.-length(uv-.5-optic.xy)":"1."};
  float roll=min(1.,distanceToAxis*${t?"8.":"10."});
  vec3 light=(roll*roll-exitFade)*(${u.join(`+
    `)});
  ${t?`float flux=response.x*mask;
  if(response.w>.5){
    light=.2*light+vec3(.3,.4,.6)*dot(light,vec3(.299,.587,.114));
    if(response.x>1.001)flux/=sqrt(response.x);
  }
  flux*=clamp(response.w>.5?1.-(h+.1)*5.:(h+.1)*5.,0.,1.);`:`
  vec2 offset=p-a;
  vec2 xy=abs(offset)*vec2(${p?".1":".07"},2.);
  float slit=max(0.,1.-4.*length(pow(xy,vec2(.85))));
  vec3 ray=vec3(.3,.7,1.)*slit*slit*slit*${p?".5":".35"};
  ray+=.05*(prismBand(offset,.525,.2)+prismBand(p+4.*a,2.,.1));
  light+=ray*(1.-exitFade);
  if(response.w>.5)light=mix(light,vec3(.33,.44,.65)*${p?".5":"1."}*dot(light,${p?"vec3(.2125,.7154,.0721)":"vec3(.299,.587,.114)"}),.98);
  float flux=mask*response.x*${p?".5":"(.25+.25*length(pixel))"};
  if(flux<=${p?".001":".01"})return pixel;
  flux*=flux*response.z;`}
  return pixel+(1.-pixel)*light*flux;
}`}const ue=`
uniform vec4 separation; // overall, static, defocus, adaptive
uniform vec3 opticsDepth; // near, far, manual focus distance
float windowDepth(float inverseMetres){
  return clamp(opticsDepth.y*(1.-opticsDepth.x*inverseMetres)/(opticsDepth.y-opticsDepth.x),0.,1.);
}
float apertureBlur(float z,float focus){
  float spread=abs(z-focus);
  return spread/(.8+spread)*(.07/1.37)*optic.z;
}
vec3 splitGlass(vec2 uv){
  vec3 colour=textureLod(tComp,uv,0.).rgb;
  if(separation.x<=0.)return colour;
  float z=windowDepth(textureLod(tND,uv,0.).a);
  if(z<.56)return colour;
  float focus=windowDepth(opticsDepth.z>0.?1./opticsDepth.z:textureLod(tND,vec2(.5),0.).a);
  float blur=apertureBlur(z,focus);
  vec2 off=uv-.5;
  vec2 shift=off*dot(off,off)*separation.x*(12.*blur*separation.z+.03*separation.y);
  for(int i=0;i<2;i++){
    vec2 tap=i==0?uv-shift:uv+shift;
    if(separation.w>0.){
      float edge=windowDepth(textureLod(tND,tap,0.).a);
      tap=mix(uv,tap,exp2(-separation.w*abs(blur-apertureBlur(edge,focus))));
    }
    if(i==0)colour.r=textureLod(tComp,tap,0.).r;
    else colour.b=textureLod(tComp,tap,0.).b;
  }
  return colour;
}`,fe=`
uniform vec4 optic,response; // glare, ghosts, fog, source flux
uniform vec3 irradiance;
vec3 distances(vec2 p,vec2 axis,float centre,float split){
  vec2 middle=p+centre*axis;
  vec2 gap=split*axis;
  return vec3(length(middle-gap),length(middle),length(middle+gap));
}
vec3 spot(vec2 p,vec2 axis,float centre,float split,float radius){
  vec3 dist=distances(p,axis,centre,split);
  return vec3(.85,1.,1.5)*max(vec3(0.),.01-.5*pow(dist,vec3(2.4))/radius);
}
vec3 orbital(vec2 p,vec2 a,float zoom){
  float r=length(p);
  vec2 dir=p/max(.000001,r);
  vec2 axis=a+dir*dot(dir,a)*(cos(r*2.221)-1.);
  vec3 light=vec3(0.);
  for(int i=1;i<=6;i++){
    float j=float(i);
    float radius=zoom*.01/(1.+j);
    vec3 tint=vec3(1.-j/12.,1.,.5+j/12.);
    light+=spot(p,axis,j/(j+.1),2.*radius,radius)*(.1*j)*tint;
  }
  light+=.05*spot(p,axis,.8,.05,.03*zoom);
  for(int i=-1;i<=1;i+=2){
    vec3 dist=distances(p*r,a,float(i),.02);
    light+=vec3(.008,.01,.015)/(1.+250.*pow(dist,vec3(1.4)));
  }
  const vec4 cells[10]=vec4[10](
    vec4(-2.,.05,.05,.5),vec4(-.9,.02,.03,.3),vec4(-.7,.01,.06,.5),vec4(-.55,.02,.02,.2),
    vec4(-.35,.02,.04,.7),vec4(-.25,.01,.15,0.),vec4(-.25,.02,.08,.2),vec4(.05,.01,.03,.1),
    vec4(.3,.02,.20,0.),vec4(1.2,.03,.1,.2));
  for(int i=0;i<10;i++){
    vec4 cell=cells[i];
    vec3 weight=i==5?vec3(.3,.4,.38):i==8?vec3(.2,.18,.14):vec3(cell.w);
    light+=weight*spot(p,axis,cell.x,cell.y,cell.z*zoom);
  }
  return light;
}
vec3 prismExposure(vec2 uv,vec3 pixel,float mask){
  if(response.w<=0.||mask<=0.)return pixel;
  vec2 ratio=vec2(optic.w,1.);
  vec2 p=(uv-.5)*ratio;
  vec2 a=optic.xy*ratio;
  float lens=max(2.,optic.z);
  vec3 air=vec3(0.);
  if(response.y>0.)air=.3*response.y*orbital(p,a,.5*lens);
  if(response.x>0.){
    vec2 v=p-a;
    float r=13.*length(v)/lens;
    float angle=r>0.?atan(v.y,v.x):0.;
    float spokes=sin(12.*(angle+.131))*clamp(2.5*r-.2,0.,1.);
    float lobe=2.-min(1.,r)+spokes;
    air+=response.x*min(200.,.00008*lobe*lobe/max(1e-12,r*r*r*r));
  }
  return pixel+air*irradiance*min(1.,exp2(1.-20.*response.z))*mask*response.w;
}`,ve={BSL:[6.3,1.48,-2.8],CU:[-1.3,1.5,-12.6],CR:[1.2,18,-3.8],LUX:[.3,1.67,-4],ITT:[1.5,6.35,-15.4]},de=`
uniform sampler2D depthField,history;
uniform vec2 centre,spacing;
uniform float blendRate,sourceWeight;
uniform bool wide,shadowTest;
float clearSky(vec2 uv){return step(textureLod(depthField,uv,0.).a,.00001);}
void main(){
  float live=shadowTest?1.:clearSky(centre);
  if(wide){
    const vec2 pattern[4]=vec2[4](vec2(1,0),vec2(-1,1),vec2(0,1),vec2(1,1));
    live=0.;
    for(int i=0;i<4;i++){
      vec2 d=(pattern[i]-.25)*spacing;
      live+=.125*(clearSky(centre+d)+clearSky(centre-d));
    }
  }
  live*=sourceWeight;
  if(live>0.&&blendRate<1.)live=mix(texture2D(history,vec2(.5)).r,live,blendRate);
  gl_FragColor=vec4(live);
}`;function X(c,t,p){return new oe({vertexShader:c.vertexShader,fragmentShader:t,uniforms:p,defines:{...c.defines},toneMapped:c.toneMapped,depthTest:!1,depthWrite:!1})}function me(c,t){const p=t==="ITT",u=t==="LUX",l=(p?fe:pe(t))+(u?ue:""),a="void main(){",o="#include <colorspace_fragment>",n=/vec3 col = textureLod\(tComp, (filmUV|vUv), 0\.0\).rgb;/,v="texture2D(prismMask,vec2(.5)).r";let r=c.fragmentShader;if(!r.includes(a)||!r.includes(o)||(p||u)&&!n.test(r))throw Error("Missing optical pass for "+t);return r=r.replace(a,`uniform sampler2D prismMask;
`+l+`
`+a),u&&(r=r.replace(n,"vec3 col = splitGlass($1);")),p?r=r.replace(n,`$&
 col=prismExposure($1,col,`+v+");"):r=r.replace(o,o+`
 gl_FragColor.rgb=prismExposure(vUv,gl_FragColor.rgb,`+v+");"),X(c,r,{...c.uniforms,prismMask:{value:null},optic:{value:new F},response:{value:new F},irradiance:{value:new b},squareStop:{value:!1},separation:{value:new F},opticsDepth:{value:new b}})}function he(c,t,p,u,l){t.set(p.position,u),t.near=.5,t.far=l,t.layers.mask=p.layers.mask;const a=[];return c.traverseVisible(o=>{var n,v,r;if(!(a.length||!o.isMesh||(v=(n=o.material)==null?void 0:n.uniforms)!=null&&v.uCloudLit)){t.intersectObject(o,!1,a);for(let E=a.length-1;E>=0;E--){const f=Array.isArray(o.material)?o.material[(r=a[E].face)==null?void 0:r.materialIndex]:o.material;(!(f!=null&&f.visible)||f.transparent||!f.depthWrite)&&a.splice(E,1)}}}),a.length>0}function we(c,t,p,u){const l=new Map,a=new b,o=new b,n=u==="ITT",v=u==="LUX",r=u==="CU"||u==="CR",E=n?new te:null;let f,d,g,h,T,z,q;c.traverse(e=>{var R;const s=(R=e.material)==null?void 0:R.uniforms;s!=null&&s.uMoonDir&&s.uSunDir&&s.uMoon&&s.uSunPower&&s.uCloudLit&&!s.uShallow&&(f=s)});const G=e=>f&&(e==null?void 0:e.enabled)&&e.opticsActive&&(e.Optics_LENS_FLARE||e.Optics_LENS_GLARE||e.Optics_LENSFLARE_MODE||e.Optics_CHROMATIC_ABBERATION),H=()=>f.uSunDir.value.y<=0||f.uSunPower.value<=0,$=()=>H()?f.uMoonDir.value:f.uSunDir.value;function Y(e){f&&(e.lookAt(o.copy(e.position).add($())),e.userData.prismEdge?e.rotateY(-Math.atan(.96*e.aspect*Math.tan(e.fov*Math.PI/360))):(e.rotateOnWorldAxis(e.up,.38),e.rotateX(-.18)))}function j(){d==null||d.dispose(),g==null||g.dispose(),h==null||h.dispose(),d=g=h=T=null;for(const e of l.values())e.dispose();l.clear()}function J(e,s,R,U,K){var P;const i=p();if(!G(i)||s.userData.lakeDive||s.userData.strandDive||s.userData.bayDive)return h&&j(),e;const D=H(),A=$(),C=i.Optics_LENSFLARE_MODE,N=n&&i.Optics_GLARE_FLARE_SHADOWBASED;a.copy(A).transformDirection(s.matrixWorldInverse);const y=-a.z;y>0&&a.applyMatrix4(s.projectionMatrix);const O=.5*a.x,M=.5*a.y,Q=Math.max(Math.abs(O),Math.abs(M))<.5,Z=n?!D:i.Optics_LENS_FLARE||C&&(!D||C%2===0),I=D?Math.min(1,f.uMoon.value*4):Math.min(1,A.y*16,f.uSunPower.value);let x=Z&&A.y>0&&I>0&&y>0&&(N||Q)?1:0;if(n&&x){const S=_=>1-B.smoothstep(Math.abs(_),.45,.5);x*=B.clamp((y-.2)/.4,0,1),N?x&&he(c,E,s,A,i.prismRange)&&(x=0):x*=S(O)*S(M)}else n||(x*=r?.65-.4*i.prismRain:1-i.prismRain);if(!x&&!i.Optics_CHROMATIC_ABBERATION)return T=null,e;h||(d=new ae(1,1,{type:ie,depthBuffer:!1,minFilter:V,magFilter:V}),g=d.clone(),h=X(e,de,{depthField:{value:t.rtND.texture},centre:{value:[0,0]},spacing:{value:[0,0]},wide:{value:r},shadowTest:{value:!1},sourceWeight:{value:1},history:{value:null},blendRate:{value:1}}));const w=h.uniforms;w.centre.value[0]=O+.5,w.centre.value[1]=M+.5,w.spacing.value[0]=40/t.rtND.width,w.spacing.value[1]=40/t.rtND.height,w.shadowTest.value=N,w.sourceWeight.value=x;const k=!n&&!r&&T===s&&z===R&&U>0&&q===i.prismRain;w.blendRate.value=k?v?.125:1-2**(-12.5*U):1,w.history.value=k?d.texture:null,K.call(t,h,g),T=x?s:null,z=R,q=i.prismRain;const ee=g;g=d,d=ee,l.has(e)||l.set(e,me(e,u));const W=l.get(e),m=W.uniforms;if(m.prismMask.value=d.texture,m.optic.value.set(O,M,s.projectionMatrix.elements[5],s.aspect),n){const S=1-(1-B.clamp((A.y-.2)/.8,0,.9875))**6,_=((P=f.uSunColor)==null?void 0:P.value)??f.uCloudLit.value;_.isColor?m.irradiance.value.set(_.r,_.g,_.b):m.irradiance.value.copy(_),m.irradiance.value.multiplyScalar(I),m.response.value.set(i.Optics_LENS_GLARE?i.Optics_GLARE_BRIGHTNESS:0,i.Optics_LENS_FLARE?i.Optics_FLARE_BRIGHTNESS:0,i.prismMist,.2+2*S)}else m.squareStop.value=C>=3,m.response.value.set(r?i.Optics_LENSFLARE_I:i.Optics_LENS_FLARE_STRENGTH,f.uSunDir.value.y,I,Number(D));if(v){const S=i.Optics_CHROMATIC_ABBERATION_MODE;m.opticsDepth.value.set(s.near,s.far,i.prismFocus),m.separation.value.set(i.Optics_CHROMATIC_ABBERATION?i.Optics_CHROMATIC_ABBERATION_STRENGTH:0,S===0?0:i.Optics_CHROMATIC_ABBERATION_STATIC_STRENGTH,S===1?0:1,i.Optics_CHROMATIC_ABBERATION_ADAPTIVE_STRENGTH?i.Optics_CHROMATIC_ABBERATION_ADAPTIVE_STRENGTH_RESPONSE:0)}return W}return{shot:{position:ve[u],target:[0,1,-25],fov:64},get needsDepth(){return!!G(p())},frame:Y,select:J,dispose:j}}export{we as prismController,he as shadowed};
