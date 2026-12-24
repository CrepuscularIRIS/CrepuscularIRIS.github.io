import{a8 as D,a7 as Z,a5 as I,V as Q,a1 as J,L as K,a2 as $,a3 as W,as as ee}from"./index-CVQZXZsH.js";const R=`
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
    // Normalise by the mip dimensions. Odd image sizes do not divide evenly by 64.
    vec2 offset=(vec2(x,y)+.5)/vec2(tiles)-.5;
    float radius=length(offset*2.);
    float zone=1.;
    if(area==1.)zone=pow(max(0.,1.-radius/.7),2.);
    if(area==2.)zone=clamp(3.-radius*5.,0.,1.);
    sum+=vec2(tile,1.)*(zone*pow(average/tile,power));
  }
  float measure=sum.y>0.?sum.x/sum.y:average;
  float next=sqrt(sqrt(measure*128.));
  if(adapt>=0.){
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
    `+Array.from({length:7},(t,e)=>"glow+=enlarge(blurred["+e+"])*"+Math.pow(5/6,e).toFixed(9)+";").join(`
`)+`
    c=mix(c,glow*.2774,clamp(max(bloomMix,.1*(1.-scene.a)),0.,1.));
  }
  c*=developGain(texelFetch(meter,ivec2(0),0).x,settings);
  vec3 printRGB=displayLight(c,mode);
  if(any(greaterThan(abs(vUv*2.-1.),bounds)))printRGB=vec3(0.);
  gl_FragColor=sRGBTransferEOTF(vec4(clamp(printRGB,0.,1.),1.));
  #include <colorspace_fragment>
}
`;function oe(){const t=document.createElement("canvas");t.width=1536,t.height=512;const e=t.getContext("2d"),u="#fdc886",c="#fff5df";function o(i,m,x,p){e.beginPath(),e.moveTo(i,m),e.lineTo(x,p),e.stroke()}function f(i,m,x,p,d){e.font=m,e.fillStyle=d;const C=[...i].map(v=>e.measureText(v).width);let l=(t.width-C.reduce((v,g)=>v+g)-(i.length-1)*p)/2;[...i].forEach((v,g)=>{e.fillText(v,l,x),l+=C[g]+p})}e.lineWidth=3.5,e.strokeStyle=u,e.beginPath(),e.arc(768,108,37,0,Math.PI*2),e.stroke(),e.beginPath(),e.ellipse(768,108,79,12,-.32,0,2*Math.PI),e.stroke();for(const i of[-1,1])o(768+i*104,108,768+i*221,108),e.fillStyle=c,e.beginPath(),e.arc(768+i*240,108,5,0,Math.PI*2),e.fill();f("NEVERLAND","156px Georgia, serif",320,34,c),f("CREPUSCULAR  CITADEL","bold 34px sans-serif",421,13,u);const s=new ee(t);return s.name="Neverland · opening credits",s}const F=t=>t*t*(3-2*t);function B(t){const e=Math.min(1,Math.max(0,t/7));return{yaw:(1-F(e))*.132,pitch:.042*(1-F(e)),alpha:1-F(Math.min(1,Math.max(0,(t-4)/3)))}}function q(t,e,u){const{yaw:c,pitch:o}=B(u);return t.copy(e,!1),e.userData.orbitShot&&(t.fov=61,t.updateProjectionMatrix(),t.rotateX(.079)),t.rotateY(c),t.rotateX(o),t.updateMatrixWorld(),t}function le(t,e,u,c){return!u||c||t.Cinema_MANUAL_EXPOSURE||!t.Cinema_SMOOTH_EXPOSURE?-1:Math.max(0,e)/t.Cinema_EXPOSURE_TIME}function ce(t){const e=[],u=new Map,c=n=>(e.push(n),n),o=(n=!1)=>c(new J(1,1,{type:$,depthBuffer:!1,...n?{generateMipmaps:!0,minFilter:K}:{}})),f=o(!0),s=o();let i=o(),m=o(),x=!1;const p=o(),d=Array.from({length:7},()=>o()),C=d.map((n,r)=>r?o():null),l=t.materials().final.vertexShader;function v(n,r,_){const T=Object.fromEntries(Object.entries(_).map(([h,a])=>[h,{value:a}]));return c(new W({name:"Orbital "+n,vertexShader:l,fragmentShader:r,uniforms:T,depthTest:!1,depthWrite:!1,toneMapped:!1}))}function g(n){if(!u.has(n)){const r=n.fragmentShader.indexOf("gl_FragColor = vec4(col, 1.0);");if(r<0)throw Error("Missing film output");const _=n.fragmentShader.slice(0,r)+"gl_FragColor=vec4(sqrt(sqrt(clamp(col*.055,0.,512.))),1.);}";u.set(n,c(new W({name:"Orbital negative",vertexShader:n.vertexShader,fragmentShader:_,uniforms:{...n.uniforms},defines:{...n.defines},depthTest:!1,depthWrite:!1,toneMapped:!1})))}return u.get(n)}const E=v("meter",te,{negative:f.texture,previousEV:null,area:0,weighting:0,exponent:0,adapt:-1}),y=v("shutter",ae,{negative:f.texture,inverseZ:t.rtND.texture,card:c(oe()),meter:null,toPrevious:new Z,unproject:null,exposureWindow:new D,plaque:new D,roll:0}),b=v("halation",ne,{axis:new I,radius:0,alpha:0,source:null}),P=v("print",ie,{plate:s.texture,meter:null,bounds:new I,mode:new Q,settings:new D,bloomMix:0,blurred:d.map(n=>n.texture)});function V(n){const r=b.uniforms;p.setSize(Math.max(1,t.w>>1),Math.max(1,t.h>>1)),d[0].setSize(Math.max(1,t.w>>2),Math.max(1,t.h>>2)),r.radius.value=0,r.source.value=s.texture,n(b,p),r.source.value=p.texture,n(b,d[0]);const _=[0,.16,.035,.0085,.002,5e-4,15e-5],T=[0,2,5,12,28,50,90],h=d[0];for(let a=1;a<7;a++){const S=d[a],U=C[a];S.setSize(Math.max(1,h.width>>a),Math.max(1,h.height>>a)),U.setSize(S.width,h.height),r.radius.value=T[a],r.alpha.value=_[a],r.source.value=h.texture,r.axis.value.set(.5/h.width,0),n(b,U),r.source.value=U.texture,r.axis.value.set(0,.5/h.height),n(b,S)}}function k(n,r,_,T,h,a,S,U,G){const z=(X,Y)=>h.call(t,X,Y),{w:M,h:w}=t;(f.width!==M||f.height!==w)&&(x=!1,f.setSize(M,w),s.setSize(M,w)),z(g(n),f);const L=E.uniforms;L.previousEV.value=i.texture,L.area.value=a.Cinema_AE_MODE,L.weighting.value=a.Cinema_LUMINANCE_WEIGHT_MODE,L.exponent.value=a.Cinema_LUMINANCE_WEIGHT_STRENGTH,L.adapt.value=le(a,T,x,G),z(E,m),[i,m]=[m,i],x=!a.Cinema_MANUAL_EXPOSURE;const O=y.uniforms,{yaw:j,alpha:H}=B(S);O.meter.value=i.texture,O.toPrevious.value.multiplyMatrices(_.projectionMatrix,_.matrixWorldInverse).multiply(r.matrixWorld),O.unproject.value=r.projectionMatrixInverse;const N=a.Cinema_SEREEN_RATIO||M/w;O.exposureWindow.value.set(U&&a.Cinema_MOTION_BLUR?a.Cinema_MOTION_BLUR_SUTTER_ANGLE:0,a.Cinema_MOTION_BLUR_QUALITY,+a.Cinema_MOTION_BLUR_DITHER,Math.min(.96,N*.79,M/w*.79)),O.plaque.value.set(a.Cinema_TITLE?H:0,M/w,-.109,.1-.5*Math.asin(Math.min(1,Math.max(-1,-r.matrixWorld.elements[9])))),O.roll.value=(j-.066)*1.5,z(y,s),a.Cinema_BLOOM&&V(z);const A=P.uniforms;return A.bloomMix.value=a.Cinema_BLOOM?a.Cinema_BLOOM_AMOUNT*(1+.5*a.Cinema_NETHER_END_BLOOM_BOOST):0,A.meter.value=i.texture,A.mode.value.set(a.Cinema_TONEMAP_OPERATOR,a.Cinema_AGX_EV,+a.Cinema_ABNEY_EFFECT_CORRECTION),A.bounds.value.set(Math.min(1,N*w/M),Math.min(1,M/w/N)),A.settings.value.set(+a.Cinema_MANUAL_EXPOSURE,a.Cinema_EV_VALUE,a.Cinema_AE_OFFSET,a.Cinema_AE_CURVE),P}return{select:k,dispose(){for(const n of e)n.dispose()}}}function ue(t,e){let u,c,o,f,s=0,i=!1,m=!0,x=0;const p=()=>{var l;return!!((l=e.current)!=null&&l.enabled&&e.current.cinemaActive)};function d(){o==null||o.dispose(),o=null,i=!1,f=null}function C(l,v,g){if(!p())return d(),l;const E=e.current.Cinema_time,y=E<0&&e.panelHidden&&!g;m=f!==l||y!==i||g,x=E>=0?1/24:y&&!m?Math.min(.5,Math.max(0,v)):0;const b=s;return s=E>=0?E:y?m?0:Math.min(s+x,7):7,y&&!m&&(x=s-b),f=l,i=y,u??(u=l.clone(!1)),c??(c=l.clone(!1)),q(c,l,Math.max(0,s-x)),q(u,l,s)}return{frame:C,active:p,dispose:d,select(l,v,g){return p()?(o??(o=ce(t)),o.select(l,u,c,v,g,e.current,s,x,m)):l}}}export{ue as cinema,le as exposureStep,B as shot};
