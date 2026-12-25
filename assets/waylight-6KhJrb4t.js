import{ab as j,b2 as X,a1 as S,al as A,az as F,n as N,a4 as z,a7 as R,a6 as P,as as K,B as Y,aR as Z,ag as E,v as J,ah as Q,a2 as $,a3 as ee,V as H,a9 as G,a8 as te}from"./index-wv5RTnng.js";import{l as ae}from"./sceneHours-BmMCDglZ.js";const oe={EP:[6,15768129,3283744],CU:[8,14858355,2310471],CR:[5,12282432,2169895],BSL:[4,13473128,1518898],BL:[8,9938345,2240058],SOL:[24,13188128,2690837],LUX:[12,14921319,1380391]},ie=`
varying vec2 v;
uniform vec3 dye;
uniform float power, ribs;
void main(){
  float fibre=fract(52.98*fract(dot(floor(v*vec2(420.,213.)),vec2(.06711,.00584))));
  float weave=.91+.09*fibre;
  float band=.5+.5*cos(v.y*6.28318*ribs);
  float edge=1.-pow(abs(2.*v.y-1.),3.);
  float hot=pow(max(0.,edge),3.);
  float lattice=.5+.5*cos(v.x*150.8);
  vec3 c=dye*(.15+.67*edge)+hot*vec3(.18,.125,.062);
  gl_FragColor=vec4(c*power*weave*(1.-.16*band-.06*lattice),1.);
}
`;function le(o){const[y,s,l]=oe[o],d=new j(44,1,.01,4),n=new X,a=new S,f=new S,p=new S;n.add(a),a.add(f,p);const m=new A(16771530,3.6),W=new A(11198463,4.7);m.position.set(-1,2,1),W.position.set(1,1,-1),n.add(m,W,new F(16772577,1.15));const L=new N({color:s,metalness:.65,roughness:.36}),b=new N({color:l,metalness:.34,roughness:.45}),e=new N({color:4762537,emissive:1393223,metalness:.51,roughness:.22,flatShading:!0}),u=new z({uniforms:{power:{value:1},ribs:{value:o==="SOL"?19:o==="BL"?5:11},dye:{value:new R}},vertexShader:"varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",fragmentShader:ie}),v=(t,i,w,_,M=0,I=0)=>{const C=new J(i,w);return C.position.set(M,_,I),t.add(C),C},T=(t,i,w,_,M)=>v(t,new Q(i,w,6,36),_,M),x=(t,i,w,_,M)=>v(f,new E(t,i,w,y),M,_),g=o==="SOL"?.076:o==="BL"?.051:.062,c=o==="BL"?.177:.142,r=t=>g-.026*(1-Math.sqrt(Math.max(0,1-(2*t/c)**2)));if(o==="SOL"){const t=Array.from({length:21},(i,w)=>{const _=c*(w/20-.5);return new P(r(_),_)});v(f,new K(t,y),u,0)}else x(g,g,c,0,u);const h=o==="SOL"?r(.5*c):g;for(const t of[-1,1]){const i=t*c*.5;x(h+.008,h+.008,.018,i,b),x(h+.009,h+.009,.003,i+t*.006,L),x(h+.006,h+.006,.003,i-t*.014,L)}if(x(.018,h+.014,.034,c*.5+.023,b),x(.017,.019,.011,c*.5+.041,L),x(h+.007,.03,.024,-c*.5-.019,b),T(f,.021,.0038,L,c*.5+.063),o!=="SOL")for(let t=0;t<y;t++){const i=t*2*Math.PI/y;v(f,new Y(.004,c,.004),t%2?b:L,0,g*Math.sin(i),g*Math.cos(i)).rotation.y=i}else for(let t=-5;t<=5;t++)T(f,r(t*.012),.0012,b,t*.012).rotation.x=Math.PI/2;return v(p,new Z(.057),e,0).scale.y=1.39,T(p,.085,.006,L,0),T(p,.072,.0025,L,0).rotation.y=.67,v(p,new E(.009,.013,.15,12),b,-.15),{draw(t,i,w){const{item:_,swayX:M,swayY:I,dye:C,power:O}=w;if(!_)return;f.visible=_===1,p.visible=_===2,d.aspect=i,d.updateProjectionMatrix();const[q,U]=[d.projectionMatrix.elements[0],d.projectionMatrix.elements[5]],k=Math.min(1,i);a.scale.setScalar(k),a.position.set((.74+M)/q,(-.765+I)/U,-1),a.rotation.set(-.21,.53,-.1),u.uniforms.dye.value.copy(C),u.uniforms.power.value=O,L.emissive.copy(C).multiplyScalar(.058*O);const V=t.autoClear;try{t.autoClear=!1,t.clearDepth(),t.render(n,d)}finally{t.autoClear=V}},dispose(){n.traverse(t=>{var i;return(i=t.geometry)==null?void 0:i.dispose()});for(const t of[b,L,e,u])t.dispose()}}}const ne=`
uniform sampler2D frameMap,depthMap;
uniform mat4 eyeWorld;
uniform vec4 lens,fixture[16],curve,direction,mode,sky;
uniform int count;
uniform vec3 localTint,nightTint,ambientTint;
float sq(float x){return x*x;}
vec3 sq3(vec3 v){return v*v;}
float wetNoise(vec2 p){
  vec2 i=floor(p);
  vec2 t=smoothstep(vec2(0.),vec2(1.),fract(p));
  vec4 h=fract(sin(dot(i,vec2(34.17,71.7))+vec4(0.,34.17,71.7,105.87))*4123.);
  return mix(mix(h.x,h.y,t.x),mix(h.z,h.w,t.x),t.y);
}
float mapLevel(vec3 p){
  float level=0.;
  for(int j=0;j<count;j++){
    vec3 delta=(p-fixture[j].xyz)*fixture[j].w;
    level=max(level,1.-dot(delta,delta));
  }
  return .94*level*level*level;
}
float wayCurve(float x){
  float x4=sq(sq(x)),x8=sq(x4);
  float contrast=curve.x,b=sky.y;
  float steep=(2.8-.6*b+contrast)*x8;
  float calm=(2.8+.6*b-contrast)*x;
  if(curve.y>0.){
    float high=curve.w;
    float shift=(high-1.)*(high>=1.01?1.:.1);
    float lift=2.*(10.-b)*sq(x8)+.8*(2.8+contrast-b)*x8+(2.8+contrast-.7*b)*x4;
    steep=max(0.,steep+shift*lift);
    calm*=curve.z;
  }
  return pow(max(0.,steep+calm),2.25);
}
vec3 wayLight(vec3 eyeDelta,vec3 n,vec3 pos,float level){
  float dist=length(eyeDelta);
  float held=mode.x;
  #if defined(EP) || defined(CU) || defined(CR)
    vec3 rgb=vec3(.1775,.104,.077)*localTint;
    if(direction.w>0.){
      vec2 at=pos.xz*direction.w*256.;
      rgb=.875*localTint*vec3(wetNoise(at*.00016),wetNoise(at*.00029),wetNoise(at*.00034));
    }
    float staticLight=wayCurve(level);
    float travel=length(eyeDelta+vec3(0.,.7,0.))*1.33;
    float handheld=wayCurve(max(0.,held-travel)*.065);
    if(direction.x>0.){
      vec3 grad=dFdx(pos)*dFdx(level)+dFdy(pos)*dFdy(level);
      vec3 normalV=n*mat3(eyeWorld);
      if(level>.035){
        vec3 v=length(grad)>1.e-9?normalize(grad):normalize(floor(pos+.001*n)+.5-pos+vec3(0.,.0001,0.));
        float alignment=clamp(1.+dot(n,v),0.,2.);
        staticLight*=mix(1.,pow(alignment,direction.y+.25),max(0.,1.-dist*.01));
      }
      vec3 toEye=vec3(.66,0.,0.)-eyeDelta*mat3(eyeWorld);
      float orientation=clamp(dot(normalV,normalize(toEye)),0.,1.);
      handheld*=sq(sq(1.+.25*direction.z*(2.*orientation-1.)));
    }
    vec3 beam=sq3(rgb*handheld)*mode.z;
    if(mode.y==1.)beam*=.065;
    return (staticLight*rgb+beam)*mode.w;
  #elif defined(BSL)
    if(held==0.)return vec3(0.);
    float reach=min(.9333,(held-2.*length(eyeDelta+vec3(0.,.5,0.)))/15.);
    float l=log2(exp2(32.*level)+exp2(32.*reach))/32.;
    return sq3(localTint)*(sq(1.6*pow(l,10.)+.6*l)-sq(1.6*pow(level,10.)+.6*level));
  #elif defined(SOL)
    float fall=clamp((32.-5.*dist)*.015,0.,1.);
    return held>0.?clamp(.5*localTint*fall*fall*fall*mode.w,vec3(0.),vec3(4.))*(1.-.5*sky.z):vec3(0.);
  #elif defined(LUX)
    float l=level;
    if(held>0.){
      float h=(held/15.)/(1.+sq(2.828*dist/(held+.5)));
      float x=1.-l+h;
      l=h+1.-pow(x/(x+pow(x,-12.5)),.08/1.08);
    }
    float block=sq(sq(l)+1.5*pow(l,10.));
    return sq3(localTint)*block+nightTint*sky.x*(.35+.65*max(0.,n.y))
      +vec3(.06*(1.-sky.z)*sky.w);
  #else
    if(held>0.)level=max(level,.9*pow(max(0.,1.-dist/mode.y),1.5));
    float light=2.*sq(1.-sqrt(1.-level));
    float gain=1.+29.*exp(-10.*sky.y);
    return ambientTint+localTint*light*mode.w*gain;
  #endif
}

uniform vec2 meter;
void main(){
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(frameMap,0));
  vec4 c=texture2D(frameMap,uv),nd=texture2D(depthMap,uv);
  vec3 ray=mat3(eyeWorld)*vec3((2.*uv-1.+lens.zw)/lens.xy,-1.);
  vec3 delta=2.*ray/max(1.e-5,nd.a);
  vec3 pos=2.*eyeWorld[3].xyz+delta;
  vec3 n=normalize(mat3(eyeWorld)*(nd.rgb*2.-1.));
  float level=mapLevel(.5*pos);
  vec3 light=wayLight(delta,n,pos,level);
  if(nd.a>0.){
    vec3 diffuse=clamp(sqrt(max(c.rgb,vec3(0.))),.105,.94);
    c.rgb+=diffuse*light*meter.x;
    #if defined(EP) || defined(CU) || defined(CR)
      #ifdef CR
        bool mark=level<.8;
        bool dark=level<.533334;
      #else
        bool mark=level<.034;
        bool dark=sky.z<.533334;
      #endif
      if(meter.y>0.&&n.y>.99&&mark){
        vec2 border=abs(fract(pos.xz)-.5);
        if(max(border.x,border.y)<.25)c.rgb=3.*(dark?vec3(.4,.05,.05):vec3(.3,.3,.05));
      }
    #endif
  }
  gl_FragColor=c;
}
`,se={EP:{position:[0,1.33,.8],target:[.1,.42,-1.15],fov:68},CU:{position:[6.6,1.46,8.6],target:[5.3,.5,5.2],fov:67},CR:{position:[0,1.45,1],target:[.9,.15,-2.1],fov:68},BSL:{position:[.2,1.49,1.5],target:[1.1,.35,-1.65],fov:69},SOL:{position:[0,1.45,0],target:[-1.35,.58,-2.6],fov:69},LUX:{position:[0,1.42,4.3],target:[-.4,.52,1.1],fov:66},BL:{position:[4,1.48,7.2],target:[3.2,.61,4.4],fov:65}},re={EP:.32,CU:.33,CR:.32,BSL:.48,SOL:1.35,LUX:.55,BL:.61},D=o=>o-Math.floor(o);function B(o,y){const s=n=>D(Math.sin(13.51*n+y)*1410.24),l=Math.floor(o),d=D(o);return s(l)+(s(l+1)-s(l))*d*d*(3-2*d)}function ce(o,y){const s=o.Waylight_item,l=o.Waylight_SHOW_LIGHT_LEVEL,d=[0,.5,1,2][o.Waylight_HAND_SWAYING??0],n=s===1,a=n&&o.Waylight_HELD_LIGHTING_MODE?(o.Waylight_HAND_BLOCKLIGHT_FLICKERING??0)*.1:0,f=.06*256*y,p=1-a**2*Math.max(0,1-1.7*Math.max(B(f,1.55),B(f,3.11)));return{item:s,flicker:p,marks:l===3||l===2&&n||l===1&&s===2,swayX:d*Math.sin(.86*y)/256,swayY:d*Math.cos(1.5*y)/64}}function de(o,y,s){const l=new $(1,1,{type:ee,depthBuffer:!0}),d=le(s),n=[];y.traverse(e=>{(e.isPointLight||e.isSpotLight)&&n.push({light:e,point:new H,distance:0})});const a={frameMap:null,depthMap:o.rtND.texture,eyeWorld:new te,lens:new G,fixture:Array.from({length:16},()=>new G),count:0,curve:new G,direction:new G,mode:new G,sky:new G,meter:new P,localTint:new H,nightTint:new H,ambientTint:new H},f=Object.fromEntries(Object.entries(a).map(([e,u])=>[e,{value:u}])),p=new z({defines:{[s]:1},uniforms:f,fragmentShader:ne,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",toneMapped:!1,depthWrite:!1,depthTest:!1});let m;const W=new R;function L(e,u,v){const{profile:T,current:{minute:x}}=u,g=ae(T,x);m=ce(e,v);const c=m.item===1,r=e.Waylight_DYNAMIC_HANDLIGHT,h=1-g.night;a.sky.set(g.night,.46+.26*h,.18+.69*h,1),a.meter.set(re[s],Number(m.marks)),m.dye=W,m.power=1.14;const t=a.localTint;switch(s){case"BSL":t.set(255,212,160).multiplyScalar(.85/255),a.mode.set(c&&r===2?15:0,0,0,1),m.power=r?.36+.9333:.27;break;case"SOL":{const i=1-.1*Math.cos(Math.sin(v*3)*5+v);t.set(1,.5**i,.15**i),a.mode.set(c&&r?15:0,0,0,e.Waylight_DYNAMIC_HANDLIGHT_STRENGTH),m.power=.8+Number(r)*.48**3*a.mode.w;break}case"BL":t.set(e.Waylight_TORCH_R,e.Waylight_TORCH_G,e.Waylight_TORCH_B),a.mode.set(c&&e.Waylight_Hand_Held_lights?15:0,e.Waylight_HANDHELD_LIGHT_RANGE,0,e.Waylight_TORCH_AMOUNT),a.ambientTint.set(e.Waylight_AmbientLight_R,e.Waylight_AmbientLight_G,e.Waylight_AmbientLight_B).multiplyScalar(.046+.065*h);break;case"LUX":t.set(e.Waylight_BLOCKLIGHT_R,e.Waylight_BLOCKLIGHT_G,e.Waylight_BLOCKLIGHT_B).multiplyScalar(e.Waylight_BLOCKLIGHT_I/255),a.mode.set(c&&r?15:0,0,0,1),a.nightTint.set(e.Waylight_LIGHT_NR,e.Waylight_LIGHT_NG,e.Waylight_LIGHT_NB).multiplyScalar(.3*e.Waylight_LIGHT_NI/255),a.sky.w=e.Waylight_MINLIGHT_FACTOR;break;default:{const i=e.Waylight_HELD_LIGHTING_MODE,w=e.Waylight_LIGHTMAP_CURVES;a.mode.set(c&&i?15:0,i,m.flicker,e.Waylight_XLIGHT_I??1),a.curve.set(e.Waylight_XLIGHT_CURVE??1,+!!w,e.Waylight_LOWER_LIGHTMAP_CURVE??1,e.Waylight_UPPER_LIGHTMAP_CURVE??1),a.direction.set(+!!e.Waylight_DIRECTIONAL_LIGHTMAP_NORMALS,e.Waylight_DIRECTIONAL_LIGHTMAP_NORMALS_BLOCK_STRENGTH_NEW??1,e.Waylight_DIRECTIONAL_LIGHTMAP_NORMALS_HANDHELD_STRENGTH??1,e.Waylight_RANDOM_BLOCKLIGHT?e.Waylight_RANDOM_BLOCKLIGHT_SIZE:0),t.set(e.Waylight_XLIGHT_R??1,e.Waylight_XLIGHT_G??1,e.Waylight_XLIGHT_B??1),m.power*=m.flicker}}W.setRGB(t.x,t.y,t.z),(s==="EP"||s==="CU"||s==="CR")&&W.multiply(new R(1,.57,.37))}function b(e,u,v){const{width:T,height:x}=e.image,g=u.projectionMatrix.elements;for(const r of n)r.light.getWorldPosition(r.point),r.distance=u.position.distanceToSquared(r.point);n.sort((r,h)=>r.distance-h.distance);let c=0;for(const{light:r,point:h}of n){if(!r.visible||r.intensity<=0||!r.parent)continue;const i=Math.max(.5,Math.min(s==="EP"?1.55:5,r.distance||4));if(a.fixture[c++].set(h.x,h.y,h.z,1/i),c===16)break}return f.count.value=c,f.frameMap.value=e,a.lens.set(g[0],g[5],g[8],g[9]),a.eyeWorld.copy(u.matrixWorld),l.setSize(T,x),v.call(o,p,l),d.draw(o.r,T/x,m),l.texture}return{update:L,paint:b,dispose(){p.dispose(),d.dispose(),l.dispose()}}}function me(o,y,s){let l;function d(){l==null||l.dispose(),l=null}return{shot:se[s],dispose:d,get active(){return!!l},begin(n,a,f){if(!o.params.enabled||!n.enabled||!n.waylightActive)return d();l??(l=de(o,y,s)),l.update(n,a,f)},finish(n,a,f,p){const m=n.tComp.value;try{return n.tComp.value=l.paint(m,a,f),p()}finally{n.tComp.value=m}}}}export{me as carriedLight,ce as lampState,se as lampViews};
