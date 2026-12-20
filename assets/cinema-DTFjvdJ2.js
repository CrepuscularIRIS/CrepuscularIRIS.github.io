import{O as D,K as Z,I as P,V as K,W as Q,L as J,H as $,z as W,ad as ee}from"./index-DaQwUq0f.js";const R=`
varying vec2 vUv;
vec3 energy(vec3 x){ x*=x; return x*x; }
float energy(float x){ x*=x; return x*x; }
vec3 encodeLight(vec3 v){ return sqrt(sqrt(max(v,vec3(0.)))); }
float luminanceAt(vec3 encoded){
  return max(6.4e-9,dot(energy(encoded),vec3(.2125,.7154,.0721))/128.);
}
`,te=R+`
uniform sampler2D negative,previousEV;
uniform float area,weighting,exponent,adapt;
void main(){
  ivec2 res=textureSize(negative,0);
  float level=min(6.,floor(log2(float(max(1,min(res.x,res.y))))));
  ivec2 tiles=textureSize(negative,int(level));
  float average=luminanceAt(textureLod(negative,vec2(.65),floor(log2(float(min(res.x,res.y))))).rgb);
  float power=weighting<.5?0.:weighting<2.5?.2+.5*clamp((1.55e-6-average)/1.4875e-6,0.,1.)
    :weighting<3.5?exponent:-exponent;
  vec2 sum=vec2(0.);
  for(int y=0;y<tiles.y;++y) for(int x=0;x<tiles.x;++x){
    float tile=luminanceAt(texelFetch(negative,ivec2(x,y),int(level)).rgb);
    vec2 offset=vec2(tiles)*.5-vec2(x,y)+.5;
    float radius=length(offset*exp2(level+1.)/vec2(res));
    float zone=1.;
    if(area==1.)zone=pow(max(0.,1.-radius/.7),2.);
    if(area==2.)zone=clamp(3.-radius*5.,0.,1.);
    sum+=vec2(tile,1.)*(zone*pow(average/tile,power));
  }
  float measure=sum.y>0.?sum.x/sum.y:average;
  float next=sqrt(sqrt(measure*128.));
  if(adapt>0.){
    float old=texelFetch(previousEV,ivec2(0),0).x;
    next=mix(old,next,min(1.,adapt*(old>=next?3.:1.)));
  }
  gl_FragColor=vec4(next,0.,0.,1.);
}
`,ae=R+`
uniform sampler2D negative,inverseZ,card,meter;
uniform mat4 toPrevious,unproject;
uniform vec4 exposureWindow,plaque;
uniform float roll;
vec3 integrate(){
  vec3 center=energy(texture2D(negative,vUv).rgb);
  if(exposureWindow.x==0.)return center;
  float inv=texture2D(inverseZ,vUv).a;
  vec4 ray=unproject*vec4(vUv*2.-1.,1.,1.);
  vec4 last=toPrevious*vec4(ray.xyz/-ray.z,inv);
  if(last.w<=0.)return center;
  vec2 velocity=vUv-(last.xy/last.w*.5+.5);
  if(length(velocity)<5.e-7)return center;
  float extent=exposureWindow.y;
  vec2 stepUV=clamp(velocity*exposureWindow.x/720.,vec2(-.1),vec2(.1))/(1.+extent);
  float shift=exposureWindow.z*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  vec3 value=vec3(0.);
  float total=0.;
  for(int k=-int(extent);k<=int(extent);++k){
    vec2 uv=vUv+(float(k)+shift)*stepUV;
    if(any(greaterThan(abs(uv-.5),vec2(.5))))continue;
    value+=energy(textureLod(negative,uv,0.).rgb);
    total+=1.;
  }
  return total>0.?value/total:center;
}
void main(){
  vec3 c=integrate();
  float opacity=0.;
  if(plaque.x>0.){
    // A tilted credit plate suspended in the view frustum.
    vec2 p=(vUv-.5)*vec2(plaque.y,1.);
    p.y-=plaque.z;
    float z=max(.2,1.+p.x*roll+p.y*plaque.w);
    vec2 coord=.5+vec2(p.x/z+roll*.18,p.y/z*3.)/exposureWindow.w;
    vec4 ink=texture2D(card,coord);
    float shade=exp2(-dot(p*p,vec2(4.,68.)));
    c*=1.-.67*plaque.x*shade;
    if(all(lessThan(abs(coord-.5),vec2(.5)))){
      opacity=ink.a*plaque.x;
      float level=energy(texelFetch(meter,ivec2(0),0).x);
      c=mix(c,max(.12,level*(1500./128.))*ink.rgb,opacity);
    }
  }
  gl_FragColor=vec4(encodeLight(c),opacity);
}
`,ne=R+`
uniform sampler2D source;
uniform float alpha;
uniform vec2 axis;
uniform int radius;
void main(){
  vec3 accum=vec3(0.);
  float scale=0.;
  if(radius==0){
    vec2 px=1./vec2(textureSize(source,0));
    for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x){
      int d=x*x+y*y;
      if(d==1||d==5)continue;
      float w=d==2?4.:d==4?2.:1.;
      accum+=w*energy(texture2D(source,vUv+vec2(x,y)*px).rgb);
    }
    scale=32.;
  }else{
    for(int i=-radius;i<=radius;++i){
      vec2 pos=vUv+axis*float(i);
      if(any(greaterThan(abs(pos-.5),vec2(.5))))continue;
      float w=exp2(-5.77*alpha*float(i*i));
      accum+=w*energy(texture2D(source,pos).rgb);
      scale+=w;
    }
  }
  gl_FragColor=vec4(encodeLight(accum/scale),1.);
}
`,re=`
vec3 displayLight(vec3 c,vec3 mode){
  if(mode.x>1.5)return pow(c,vec3(1./2.2));
  if(mode.z>.5)c.b+=.0072558*(c.b-c.r);
  if(mode.x>.5){
    vec3 v=mat3(.59719,.076,.0284, .35458,.90834,.13383, .04823,.01566,.83777)*(c*1.4);
    vec3 fit=(v*v+.0245786*v-.000090537)/(v*v+.432951*v+.238081);
    c=mat3(1.60475,-.10208,-.00327, -.53108,1.10813,-.07276, -.07367,-.00605,1.07602)*fit;
    return pow(max(c,vec3(0.)),vec3(1./2.2));
  }
  vec3 v=mat3(.84247906,.04232824,.04237565, .0784336,.87846864,.0784336, .07922375,.07916613,.87914297)*c;
  vec3 x=clamp(.5+log2(max(vec3(1.e-12),v*(2.3/.18)))/mode.y,0.,1.);
  vec3 x2=x*x;
  vec3 fit=(15.5*x2-40.14*x+31.96)*x2*x2+(.4298-6.868*x)*x2+.1191*x-.00232;
  return mat3(1.196879,-.05289685,-.05297164, -.09802088,1.15190313,-.09804345, -.09902974,-.09896118,1.15107367)*fit;
}
float developGain(float value,vec4 settings){
  if(settings.x>.5)return 150000.*exp2(-settings.y);
  float f=40.*energy(value);
  float slope=settings.w*(.4+.6*clamp(2.-f,0.,1.));
  return 8.5*exp2(settings.z)*pow(max(f,3.2768e-5),-slope);
}
`,ie=R+re+`
uniform sampler2D plate,meter,blurred[7];
uniform vec3 mode;
uniform vec4 settings;
uniform vec2 bounds;
uniform float bloomMix;
vec3 enlarge(sampler2D image){
  vec2 size=vec2(textureSize(image,0));
  vec2 local=vUv*size-.5,f=fract(local),g=1.-f;
  vec2 left=g*g*g,right=f*f*f;
  vec2 blend=(left+4.+f*f*(3.*f-6.))/6.;
  vec2 a=(floor(local)+.5-left/(6.*blend))/size;
  vec2 b=(floor(local)+1.5+right/(6.*(1.-blend)))/size;
  vec3 lo=mix(texture2D(image,vec2(b.x,a.y)).rgb,texture2D(image,a).rgb,blend.x);
  vec3 hi=mix(texture2D(image,b).rgb,texture2D(image,vec2(a.x,b.y)).rgb,blend.x);
  return energy(mix(hi,lo,blend.y));
}
void main(){
  vec4 scene=texture2D(plate,vUv);
  vec3 c=energy(scene.rgb);
  if(bloomMix>0.){
    vec3 glow=vec3(0.);
    `+Array.from({length:7},(a,e)=>"glow+=enlarge(blurred["+e+"])*"+Math.pow(5/6,e).toFixed(9)+";").join(`
`)+`
    c=mix(c,glow*.2774,clamp(max(bloomMix,.1*(1.-scene.a)),0.,1.));
  }
  c*=developGain(texelFetch(meter,ivec2(0),0).x,settings);
  vec3 printRGB=displayLight(c,mode);
  if(any(greaterThan(abs(vUv*2.-1.),bounds)))printRGB=vec3(0.);
  gl_FragColor=sRGBTransferEOTF(vec4(clamp(printRGB,0.,1.),1.));
  #include <colorspace_fragment>
}
`;function oe(){const a=document.createElement("canvas");a.width=1536,a.height=512;const e=a.getContext("2d"),x="#fdc886",u="#fff5df";function o(i,f,m,p){e.beginPath(),e.moveTo(i,f),e.lineTo(m,p),e.stroke()}function v(i,f,m,p,d){e.font=f,e.fillStyle=d;const C=[...i].map(s=>e.measureText(s).width);let l=(a.width-C.reduce((s,g)=>s+g)-(i.length-1)*p)/2;[...i].forEach((s,g)=>{e.fillText(s,l,m),l+=C[g]+p})}e.lineWidth=3.5,e.strokeStyle=x,e.beginPath(),e.arc(768,108,37,0,Math.PI*2),e.stroke(),e.beginPath(),e.ellipse(768,108,79,12,-.32,0,2*Math.PI),e.stroke();for(const i of[-1,1])o(768+i*104,108,768+i*221,108),e.fillStyle=u,e.beginPath(),e.arc(768+i*240,108,5,0,Math.PI*2),e.fill();v("NEVERLAND","156px Georgia, serif",320,34,u),v("CREPUSCULAR  CITADEL","bold 34px sans-serif",421,13,x);const c=new ee(a);return c.name="Neverland · opening credits",c}const F=a=>a*a*(3-2*a);function B(a){const e=Math.min(1,Math.max(0,a/7));return{yaw:(1-F(e))*.132,pitch:.042*(1-F(e)),alpha:1-F(Math.min(1,Math.max(0,(a-4)/3)))}}function q(a,e,x){const{yaw:u,pitch:o}=B(x);return a.copy(e,!1),e.userData.orbitShot&&(a.fov=61,a.updateProjectionMatrix(),a.rotateX(.079)),a.rotateY(u),a.rotateX(o),a.updateMatrixWorld(),a}function le(a){const e=[],x=new Map,u=n=>(e.push(n),n),o=(n=!1)=>u(new Q(1,1,{type:$,depthBuffer:!1,...n?{generateMipmaps:!0,minFilter:J}:{}})),v=o(!0),c=o();let i=o(),f=o(),m=!1;const p=o(),d=Array.from({length:7},()=>o()),C=d.map((n,r)=>r?o():null),l=a.materials().final.vertexShader;function s(n,r,y){const T=Object.fromEntries(Object.entries(y).map(([h,t])=>[h,{value:t}]));return u(new W({name:"Orbital "+n,vertexShader:l,fragmentShader:r,uniforms:T,depthTest:!1,depthWrite:!1,toneMapped:!1}))}function g(n){if(!x.has(n)){const r=n.fragmentShader.indexOf("gl_FragColor = vec4(col, 1.0);");if(r<0)throw Error("Missing film output");const y=n.fragmentShader.slice(0,r)+"gl_FragColor=vec4(sqrt(sqrt(clamp(col*.055,0.,512.))),1.);}";x.set(n,u(new W({name:"Orbital negative",vertexShader:n.vertexShader,fragmentShader:y,uniforms:{...n.uniforms},defines:{...n.defines},depthTest:!1,depthWrite:!1,toneMapped:!1})))}return x.get(n)}const E=s("meter",te,{negative:v.texture,previousEV:null,area:0,weighting:0,exponent:0,adapt:0}),_=s("shutter",ae,{negative:v.texture,inverseZ:a.rtND.texture,card:u(oe()),meter:null,toPrevious:new Z,unproject:null,exposureWindow:new D,plaque:new D,roll:0}),b=s("halation",ne,{axis:new P,radius:0,alpha:0,source:null}),I=s("print",ie,{plate:c.texture,meter:null,bounds:new P,mode:new K,settings:new D,bloomMix:0,blurred:d.map(n=>n.texture)});function V(n){const r=b.uniforms;p.setSize(Math.max(1,a.w>>1),Math.max(1,a.h>>1)),d[0].setSize(Math.max(1,a.w>>2),Math.max(1,a.h>>2)),r.radius.value=0,r.source.value=c.texture,n(b,p),r.source.value=p.texture,n(b,d[0]);const y=[0,.16,.035,.0085,.002,5e-4,15e-5],T=[0,2,5,12,28,50,90],h=d[0];for(let t=1;t<7;t++){const U=d[t],S=C[t];U.setSize(Math.max(1,h.width>>t),Math.max(1,h.height>>t)),S.setSize(U.width,h.height),r.radius.value=T[t],r.alpha.value=y[t],r.source.value=h.texture,r.axis.value.set(.5/h.width,0),n(b,S),r.source.value=S.texture,r.axis.value.set(0,.5/h.height),n(b,U)}}function k(n,r,y,T,h,t,U,S,G){const z=(X,Y)=>h.call(a,X,Y),{w:M,h:w}=a;(v.width!==M||v.height!==w)&&(m=!1,v.setSize(M,w),c.setSize(M,w)),z(g(n),v);const L=E.uniforms;L.previousEV.value=i.texture,L.area.value=t.Cinema_AE_MODE,L.weighting.value=t.Cinema_LUMINANCE_WEIGHT_MODE,L.exponent.value=t.Cinema_LUMINANCE_WEIGHT_STRENGTH,L.adapt.value=m&&!G&&!t.Cinema_MANUAL_EXPOSURE&&t.Cinema_SMOOTH_EXPOSURE?T/t.Cinema_EXPOSURE_TIME:0,z(E,f),[i,f]=[f,i],m=!t.Cinema_MANUAL_EXPOSURE;const O=_.uniforms,{yaw:j,alpha:H}=B(U);O.meter.value=i.texture,O.toPrevious.value.multiplyMatrices(y.projectionMatrix,y.matrixWorldInverse).multiply(r.matrixWorld),O.unproject.value=r.projectionMatrixInverse;const N=t.Cinema_SEREEN_RATIO||M/w;O.exposureWindow.value.set(S&&t.Cinema_MOTION_BLUR?t.Cinema_MOTION_BLUR_SUTTER_ANGLE:0,t.Cinema_MOTION_BLUR_QUALITY,+t.Cinema_MOTION_BLUR_DITHER,Math.min(.96,N*.79,M/w*.79)),O.plaque.value.set(t.Cinema_TITLE?H:0,M/w,-.109,.1-.5*Math.asin(Math.min(1,Math.max(-1,-r.matrixWorld.elements[9])))),O.roll.value=(j-.066)*1.5,z(_,c),t.Cinema_BLOOM&&V(z);const A=I.uniforms;return A.bloomMix.value=t.Cinema_BLOOM?t.Cinema_BLOOM_AMOUNT*(1+.5*t.Cinema_NETHER_END_BLOOM_BOOST):0,A.meter.value=i.texture,A.mode.value.set(t.Cinema_TONEMAP_OPERATOR,t.Cinema_AGX_EV,+t.Cinema_ABNEY_EFFECT_CORRECTION),A.bounds.value.set(Math.min(1,N*w/M),Math.min(1,M/w/N)),A.settings.value.set(+t.Cinema_MANUAL_EXPOSURE,t.Cinema_EV_VALUE,t.Cinema_AE_OFFSET,t.Cinema_AE_CURVE),I}return{select:k,dispose(){for(const n of e)n.dispose()}}}function se(a,e){let x,u,o,v,c=0,i=!1,f=!0,m=0;const p=()=>{var l;return!!((l=e.current)!=null&&l.enabled&&e.current.cinemaActive)};function d(){o==null||o.dispose(),o=null,i=!1,v=null}function C(l,s,g){if(!p())return d(),l;const E=e.current.Cinema_time,_=E<0&&e.panelHidden&&!g;f=v!==l||_!==i||g,m=E>=0?1/24:_&&!f?Math.min(.5,Math.max(0,s)):0;const b=c;return c=E>=0?E:_?f?0:Math.min(c+m,7):7,_&&!f&&(m=c-b),v=l,i=_,x??(x=l.clone(!1)),u??(u=l.clone(!1)),q(u,l,Math.max(0,c-m)),q(x,l,c)}return{frame:C,active:p,dispose:d,select(l,s,g){return p()?(o??(o=le(a)),o.select(l,x,u,s,g,e.current,c,m,f)):l}}}export{se as cinema,B as shot};
