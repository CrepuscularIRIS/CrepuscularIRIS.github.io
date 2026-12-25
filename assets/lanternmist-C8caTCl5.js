import{a1 as Re,B as de,a7 as G,v as pe,ae as ve,au as he,n as Ge,ao as Be,ag as Pe,V as j,a8 as Y,aV as Oe,a6 as ge,a9 as U,a2 as We,a3 as De,a4 as je,d7 as He,d8 as we}from"./index-wv5RTnng.js";import{l as Ne,s as qe}from"./sceneHours-BmMCDglZ.js";import{s as Ue}from"./stormCycle-DLZSJ31r.js";import{s as Ve}from"./stormColumns-C1S7Awib.js";import{m as Ke}from"./tick-BCSVfEC_.js";import{v as xe,a as Ye}from"./radianceGrid-gCqSilv7.js";const Je={CR:{position:[-8.25,1.46,-4.36],target:[-6.74,1.42,-7.55],fov:61},CU:{position:[-.02,1.14,-1.04],target:[-1.28,.96,-3.73],fov:54},EP:{position:[7.05,1.18,.42],target:[8.25,1.17,-3.08],fov:55},BSL:{position:[.23,1.48,1.2],target:[.08,2.36,-5.4],fov:66}},Qe={position:[-6.45,1.26,-.12],target:[-7.66,1.09,-3.68],fov:56},Ze=[[-7.76,.15,-2.94],[-7.76,.15,-4.42],[-7.76,.15,-5.9],[-7.76,.15,-7.38]],ye={CR:[16730484,7203583,16755777],CU:[16737316,16759385,16660824],EP:[1498623,16728775,9542399]},Xe={CR:[[-6.92,.01,-6.42],[-5.42,.01,-7.21],[-3.92,.01,-7.97],[-2.42,.01,-8.73]],CU:[[-1.97,.036,-3.35],[-2.2,.036,-4.56],[-2.55,.036,-5.78],[1.46,.026,-5.95]],EP:[[8.12,.15,-2.68],[9.47,.15,-2.68],[10.82,.15,-2.68],[12.17,.15,-2.68]]};function $e(f,m,b=!1){const L=b?Ze:Xe[m],v=new Re,u=[],d=[],h=[],y=[];v.name="Lantern walk";const p=m==="EP"?2110282:5846572,g=m==="CU"?9142912:3229782;function z(e,t,r,o,n,s=0){e.translate(t,r,o);const a=new G(n).multiplyScalar(s||1),l=new Float32Array(3*e.attributes.position.count);for(let _=0;_<l.length;_+=3)a.toArray(l,_);e.setAttribute("color",new Be(l,3)),(s?d:u).push(e)}const C=(e,t,r,o,n,s,a,l)=>z(new de(o,n,s),e,t,r,a,l),w=(e,t,r,o,n,s,a,l=o,x=12)=>z(new Pe(l,o,n,x),e,t,r,s,a),T=(e,t,r,o,n,s,a)=>z(new ve(o,16,10).scale(1,n/o,1),e,t,r,s,a),c=(e,t,r,o,n=!1)=>h.push({position:new j(e,t,r),color:new G(o),wax:n});if(m==="BSL")for(let e=0;e<6;e++){const t=-1.95-2.6*e,o=e===1||e===4?5.83:2.69+e*.09;for(let n=-13;n<13;n++){const s=(n+.5)/10,a=new de(.24,.012,.012).rotateZ(.38*s);z(a,s*2.2,o+.39*s*s+.29,t,p)}for(let n=-2;n<=2;n++){const s=.81*n,a=o+.39*(s/2.2)**2,l=[16729640,16746298,16762240,5424316][(n+2+e)%4];w(s,a+.257,t,.012,.095,p),T(s,a,t,.145,.219,l,2.75);for(let x=-2;x<=2;x++)w(s,a+x*.069,t,.147*Math.sqrt(1-(x*.32)**2),.009,p);for(const x of[-1,1])w(s,a+x*.205,t,.081,.046,p);w(s,a-.29,t,.017,.14,13450011,0,.009),c(s,a,t,l)}}else{for(const[t,[r,o,n]]of L.entries()){const s=ye[m][t%3],a=o+(m==="EP"?.91:m==="CU"?.77:.68)+.07*(t%2);if(C(r,o+.07,n,.44,.14,.44,g),C(r,(a+o)/2,n,.24,a-o,.24,g),C(r,a,n,.44,.082,.44,p),m==="EP")for(const l of[-1,1])C(r+l*.122,a-.351,n,.016,.58,.051,s,2.8);else if(m==="CU"){w(r,a-.115,n,.154,.156,g,0,.243,8);for(const l of[-.158,.158])for(const x of[-.158,.158])C(r+l,a+.25,n+x,.03,.44,.03,p);w(r,a+.51,n,.464,.154,g,0,.17,4),w(r,a+.63,n,.082,.113,p,0,.056),T(r,a+.71,n,.048,.075,g)}else{w(r,a-.13,n,.159,.16,s,0,.199);for(let l=0;l<10;l++)T(r+.17*Math.sin(l*.628),a-.125,n+.17*Math.cos(l*.628),.025,.025,16764534,3)}for(let l=0;l<3;l++){const x=r+(l-1)*.094,_=n+(l===1?-.069:.04),M=[.132,.216,.092][l];w(x,a+.044+M/2,_,.041,M,s,.61),w(x,a+M+.057,_,.007,.032,p),T(x,a+M+.105,_,.019,.047,16759888,6)}c(r,a+.21,n,s,!0)}const e=L[0];for(let t=0;t<3;t++){const r=new G(ye[m][(t+1)%3]),o=new pe(new ve(.018,8,6),new he({color:r.clone().multiplyScalar(5)}));v.add(o),h.push({position:o.position,color:r,mobile:!0}),y.push(n=>o.position.set(e[0]+.52*Math.cos(n*.86+2*t),e[1]+.89+.38*Math.sin(n+3*t),e[2]+.59*Math.sin(n*.86+2*t)))}}for(const[e,t]of[[u,new Ge({vertexColors:!0,metalness:.26,roughness:.52})],[d,new he({vertexColors:!0})]]){const r=new pe(Ke(e),t);r.receiveShadow=e===u,v.add(r);for(const o of e)o.dispose()}return f.add(v),{lights:h,update(e){for(const t of y)t(e)},dispose(){v.removeFromParent();for(const e of v.children)e.geometry.dispose(),e.material.dispose()}}}const F=[96,40,96],J=12,Q=4,et={CR:[-64,-4,-72],CU:[-48,-4,-64],EP:[-24,-4,-72],BSL:[-48,-4,-76]};function tt(f,m,b,L=!1){const v=L?[-80,-4,-72]:et[m],u=new Uint8Array(4*F[0]*F[1]*F[2]);for(let c=0;c<u.length;c+=4)u[c]=u[c+1]=u[c+2]=255;const d=(c,e,t)=>Ye(c,e,t,F,J),h=new Y,y=[];f.updateMatrixWorld(!0),f.traverseVisible(c=>{var s;if((c.isPointLight||c.isSpotLight)&&y.push(c),((s=c.parent)==null?void 0:s.name)!=="baked-static"||!c.isMesh||c.isSkinnedMesh)return;const e=c.material;if(!(e!=null&&e.color)||!e.visible||e.alphaTest>0||e.opacity<.08)return;const t=e.transparent&&e.opacity<.97,r=!e.emissiveMap&&e.emissive&&e.emissiveIntensity*Math.max(...e.emissive.toArray())>.35,o=(r?e.emissive:e.color).toArray().map(a=>Math.round(255*Math.min(1,r?a*e.emissiveIntensity:t?1-e.opacity*(1-Math.sqrt(a)):0)));function n(a,l,x){const _=d(a,l,x);if(!(_<0||u[_+3]&&!r)){for(let M=0;M<3;M++)u[_+M]=r?o[M]:Math.min(u[_+M],o[M]);r&&(u[_+3]=255)}}if(c.isInstancedMesh)for(let a=0;a<c.count;a++)c.getMatrixAt(a,h),xe(c,h.premultiply(c.matrixWorld),v,F,Q,n);else xe(c,c.matrixWorld,v,F,Q,n)});const p=u.slice(),g=new Oe(p,F[0]*J,F[1]*F[2]/J),z=b.slice(),C=new G(16755798);for(const c of y)z.push({lamp:c,position:new j,color:new G});let w="";function T(c,e){const t=[];for(const o of z){if(o.mobile&&!e)continue;if(o.lamp){if(!o.lamp.visible||o.lamp.intensity<=0)continue;o.lamp.getWorldPosition(o.position),o.color.copy(o.lamp.color).multiplyScalar(Math.min(1,o.lamp.intensity*.3))}const n=o.position.toArray().map((l,x)=>Math.floor(l*Q)-v[x]),s=d(...n);if(s<0)continue;const a=o.wax&&!c?C:o.color;t.push([s,...a.toArray().map(l=>Math.round(255*Math.min(l,1))),o.mobile?128:255])}const r=JSON.stringify(t);if(w===r)return!1;w=r,p.set(u);for(const[o,n,s,a,l]of t)p.set([n,s,a,l],o);return g.needsUpdate=!0,!0}return{texture:g,update:T,lower:new j(...v)}}const ae=`
const ivec3 cells=ivec3(`+F.join(",")+`);
const int columns=`+J+`;
const float density=`+Q+`.;
uniform sampler2D field;
uniform vec3 origin,halfWidth;
uniform mat4 cameraWorld;
ivec2 tile(int z){return ivec2(z%columns,z/columns)*cells.xy;}
float biggest(vec3 v){return max(v.x,max(v.y,v.z));}
float sq(float x){return x*x;}
`,ot=ae+`
uniform sampler2D materialMap;
uniform bool resetField,shuffle;
vec4 nearCell(ivec3 p){
  if(any(lessThan(p,ivec3(0)))||any(greaterThanEqual(p,cells)))return vec4(0.);
  return texelFetch(field,tile(p.z)+p.xy,0);
}
void main(){
  ivec2 uv=ivec2(gl_FragCoord.xy),slice=uv/cells.xy;
  ivec3 p=ivec3(uv%cells.xy,slice.x+columns*slice.y);
  vec3 site=(vec3(p)+.5+origin)*8./density;
  vec3 delta=site-floor(cameraWorld[3].xyz*8.);
  if(biggest(abs(delta)-halfWidth)>=0.){gl_FragColor=vec4(0.);return;}
  vec4 m=texelFetch(materialMap,uv,0);
  if(m.a>.1){
    #ifdef PAPER
      if(shuffle){
        float hue=fract(dot(floor(site),vec3(.7548777,.5698403,.381966)));
        m.rgb=clamp(abs(fract(hue+vec3(0.,.66667,.33333))*6.-3.)-1.,0.,1.);
      }
      gl_FragColor=vec4(m.rgb,0.);
    #else
      float boost=m.a<.8?min(1.,pow(dot(m.rgb,vec3(.11)),2.75)):0.;
      gl_FragColor=vec4(m.rgb*m.rgb,boost);
    #endif
    return;
  }
  if(resetField||biggest(m.rgb)==0.){gl_FragColor=vec4(0.);return;}
  ivec3 x=ivec3(1,0,0),y=ivec3(0,1,0),z=ivec3(0,0,1);
  vec4 sum=nearCell(p+x)+nearCell(p-x)+nearCell(p+y)+nearCell(p-y)+nearCell(p+z)+nearCell(p-z);
  #ifdef PAPER
    sum*=.995/6.;
  #else
    sum/=6.42;
  #endif
  gl_FragColor=sum*vec4(m.rgb,1.);
}`,be=`
uniform sampler2D sceneImage,normals;
uniform vec4 projection;
uniform sampler2D bounce;
vec3 viewRay(vec2 uv){return mat3(cameraWorld)*vec3((2.*uv-1.+projection.zw)/projection.xy,-1.);}
float depthAt(vec2 uv){return 8./max(texture(normals,uv).a,.0001);}
`,at=ae+be+`
uniform mat4 lastView;
uniform bool restart,antiBleed,extend;
uniform float spin;
void main(){
  vec2 size=vec2(textureSize(bounce,0)),uv=gl_FragCoord.xy/size;
  float d=depthAt(uv);
  if(d>=80000.){gl_FragColor=vec4(0.);return;}
  vec3 delta=viewRay(uv)*d;
  vec4 clip=lastView*vec4(cameraWorld[3].xyz+delta*.125,1.);
  vec3 prev=vec3(0.);
  if(!restart&&clip.w>0.){
    vec2 center=.5+.5*clip.xy/clip.w;
    float edge=clamp(2.-2.*max(abs(center.x-.5),abs(center.y-.5)),0.,1.);
    float theta=spin+6.283185*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
    vec2 shift=vec2(cos(theta),sin(theta))*size.y*(1.25/1.37)*projection.y/clamp(d,2.,128.);
    for(int i=0;i<4;i++){
      vec2 tap=round(shift)/size;
      float w=antiBleed?1.-sq(min(1.,abs(depthAt(uv+tap)-d)/8.)):1.;
      prev+=texture(bounce,center+tap).rgb*w;
      shift=vec2(-shift.y,shift.x);
    }
    prev=prev*prev*(.0625*edge);
  }
  vec3 c=max(texture(sceneImage,uv).rgb,vec3(0.));
  vec3 e=c*smoothstep(.76,1.7,biggest(c));
  if(extend&&biggest(abs(delta)/halfWidth)<.9)e=vec3(0.);
  gl_FragColor=vec4(sqrt(.9*prev+e*e),1.);
}`,nt=ae+be+`
#include <packing>
uniform sampler2D roof,keyMap;
uniform mat4 keyView;
uniform vec2 roofMin;
uniform vec3 keyDir,keyRGB,horizon;
uniform vec4 sun; // visibility, noon, vertical, rain
uniform vec4 rays; // tint shift, gain, extreme mode, pale garden
uniform vec4 veil; // attenuation, distance, ceiling, border
uniform vec4 local; // effective radius, saturation, scattering, vertical scale
uniform vec2 cave;
uniform int samples;
uniform float exposureSky,shadowRange;
uniform bool screenLight,extend;
const float farBlocks=288.;
float skyAt(vec3 pos){
  vec2 u=(pos.xz-roofMin)/64.;
  if(any(lessThan(u,vec2(0.)))||any(greaterThan(u,vec2(1.))))return 1.;
  return smoothstep(-.22,.05,pos.y-texture(roof,u).r);
}
float lit(vec3 pos){
  vec3 p=(keyView*vec4(pos,1.)).xyz;
  if(biggest(abs(p-.5))>.5)return skyAt(pos);
  return step(p.z-.00024,unpackRGBAToDepth(textureLod(keyMap,p.xy,0.)));
}
vec4 lookup(vec3 pos){
  vec3 p=pos*density-origin;
  if(any(lessThan(p,vec3(0.)))||any(greaterThanEqual(p,vec3(cells))))return vec4(0.);
  vec2 uv=clamp(p.xy,vec2(.5),vec2(cells.xy)-.5);
  float slice=clamp(p.z-.5,0.,float(cells.z-1));
  int k=int(slice);
  vec2 dx=1./vec2(textureSize(field,0));
  return mix(textureLod(field,(uv+vec2(tile(k)))*dx,0.),textureLod(field,(uv+vec2(tile(min(k+1,cells.z-1))))*dx,0.),fract(slice));
}
float lum(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
vec3 reflected(vec3 point,vec3 normal,vec3 delta,vec2 uv){
  vec3 energy=vec3(0.);
  #ifdef PAPER
    float edge=clamp(-biggest(abs(delta+fract(cameraWorld[3].xyz*8.))-halfWidth)/8.,0.,1.);
    if(edge>0.){
      vec3 v=lookup(point+normal*(.5/density)).rgb;
      vec3 hue=normalize(v+.00001);
      energy=2.*hue*hue*edge*min(1.,4.*length(v));
    }
    if(screenLight){
      vec3 h=texture(bounce,uv).rgb;
      float f=min(1.,dot(h,vec3(2048.)))*(extend?1.-edge:1.);
      vec3 tint=1.25*(.125+.875*normalize(h*h+.000001));
      energy=mix(energy,tint*max(length(energy),min(.8,1.6*length(h))),f);
    }
  #else
    if(local.x>0.){
      vec4 v=sqrt(lookup(point+normal*(.55/density)));
      float gain=min(2.5,length(v.rgb)+v.a*10.);
      vec3 warm=vec3(1.,.56,.235);
      vec3 chroma=v.rgb*(1.+50.*v.a)+warm*.05;
      chroma*=lum(warm)/max(.001,lum(chroma));
      float cut=biggest(abs(delta)*vec3(1.,local.w,1.))/local.x;
      energy=gain*mix(warm,chroma,local.y*(1.-sq(min(1.,cut))));
    }
  #endif
  return max(vec3(0.),energy);
}
vec3 mistColour(vec3 dir,float range,float jitter){
  vec3 total=vec3(0.);
  if(local.z<=0.||local.x<=0.)return total;
  float end=min(local.x,farBlocks);
  #ifdef PAPER
    float stride=end/16.;
  #else
    float stride=8.;
  #endif
  for(float t=jitter*stride;t<end&&t<range;t+=stride){
    vec3 delta=t*dir;
    if(biggest(abs(delta)-halfWidth)>0.)break;
    vec3 v=lookup(cameraWorld[3].xyz+.125*delta).rgb;
    #ifdef PAPER
      vec3 dye=normalize(v+.00001);
      total+=stride*length(v)*dye*dye;
    #else
      total+=v*max(0.,1.-length(delta*vec3(1.,local.w,1.))/end)*sq(min(1.,t/32.));
    #endif
  }
  #ifdef PAPER
    return total*local.z*.5/end*(1.+3.*sun.w*exposureSky)/7.;
  #else
    return sqrt(sqrt(total/max(1.,floor(end/8.))));
  #endif
}
vec3 shafts(vec3 dir,float range,float jitter){
  if(samples==0)return vec3(0.);
  float mode=rays.z,wet=sun.w,pale=rays.w;
  float reach=mix(min(farBlocks,shadowRange)*.98,100.,mode);
  float end=min(range,reach),sum=0.,last=0.;
  for(int i=0;i<samples;i++){
    float f=float(i)/float(samples),stepSize=1./float(samples);
    float t=pow(f+jitter*stepSize,2.-.5*mode)*end;
    float next=smoothstep(0.,1.,pow(pow(f+stepSize,2.-.5*mode)*end/reach,mix(.9,.5,max(mode,wet))));
    sum+=(next-last)*lit(cameraWorld[3].xyz+.125*t*dir);
    last=next;
  }
  vec3 tint=keyRGB;
  float gain=rays.y*(1.+3.*pale*(1.-sun.x));
  if(sun.x<.5){
    gain*=mix(.3+.4*sq(wet)+.5*max(0.,1.-range/farBlocks),1.,pale);
    tint=.115*normalize(pow(tint+.00001,vec3(1.+wet)));
  }
  float up=smoothstep(0.,1.,mix(sq(1.-max(0.,dir.y)),1.,.5*mode));
  float phase=pow(max(.001,up),min(1.,range/farBlocks)*(3.-2.*mode))*(.5+.5*dot(dir,keyDir));
  gain*=mix(phase,1.,.4*wet*(1.-sun.x))*clamp((abs(sun.z)-.05)/.15,0.,1.);
  gain*=mix(.875*sq(1.-sun.y)+.125,1.,max(mode,sq(wet)))*(1.4-.4*wet);
  return sum*gain*pow(tint,vec3(.5+(.5+rays.x*sun.x)*(1.-sun.y)*(1.-wet)+.3*wet));
}
float layer(float y){return sq(1.-clamp((y-veil.z-.1)/60.,0.,1.));}
vec3 atmosphere(vec3 base,vec3 point,float d){
  float wet=sun.w;
  float height=layer(cameraWorld[3].y*8.+63.);
  float mask=mix(.1+.9*layer(point.y*8.+63.),1.,.8*layer(cameraWorld[3].y*8.+78.));
  float od=pow(d*(.001-.0007*wet),2.-sq(wet))*d*(192./farBlocks)*100./veil.y;
  float f=(1.-exp(-od))*(veil.x-.1-.15*(1.-wet))*mask*(1.-.5*height*(1.-wet));
  base=mix(base,horizon,f);
  base=mix(base,vec3(.13,.13,.15),cave.y*(1.-exposureSky)*.9*(1.-exp(-.015*d)));
  // The outer buildings are behind the wheel. Keep the haze boundary
  // at the edge of the plaza, independent of the shorter shaft march.
  float edge=1.-exp(-3.*pow(min(d/512.,1.),16.));
  return mix(base,horizon,veil.w*edge);
}
void main(){
  ivec2 pix=ivec2(gl_FragCoord.xy);
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(sceneImage,0));
  vec4 src=texelFetch(sceneImage,pix,0),nd=texelFetch(normals,pix,0);
  vec3 ray=viewRay(uv),dir=normalize(ray);
  float d=nd.a>0.?length(ray)*8./nd.a:farBlocks;
  vec3 point=cameraWorld[3].xyz+dir*.125*d;
  float jitter=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
  if(nd.a>0.){
    vec3 n=normalize(mat3(cameraWorld)*(2.*nd.xyz-1.));
    vec3 albedo=clamp(sqrt(max(src.rgb,vec3(0.))),.14,.92);
    src.rgb+=.83*albedo*reflected(point,n,dir*d,uv);
    if(cave.x>0.)src.rgb+=albedo*cave.x*vec3(.45,.475,.6)*(1.-skyAt(point+n*.19));
    if(veil.x>0.)src.rgb=atmosphere(src.rgb,point,d);
  }
  vec3 fog=mistColour(dir,d,jitter);
  #ifdef PAPER
    src.rgb+=fog;
  #else
    float factor=local.z*(.2+.6*(1.-sun.x*(1.-sun.w)*exposureSky));
    src.rgb=src.rgb/(1.+2.*sq(lum(fog))*factor)+fog*factor*.5;
    src.rgb+=.145*shafts(dir,d,jitter);
  #endif
  gl_FragColor=src;
}`,oe=f=>Math.max(0,Math.min(1,f)),V=(f=1,m=1)=>new We(f,m,{depthBuffer:!1,type:De});function rt(f,m){const b=m?f.Lanternmist_MULTICOLORED_BLOCKLIGHT?f.Lanternmist_MCBL_DISTANCE:0:we(f)?f.Lanternmist_COLORED_LIGHTING:0,L=Math.min(256,m&&!f.Lanternmist_MCBL_HALF_HEIGHT?b:b*.5),v=f.latticeActive?f.Lattice_shadowDistance??192:192;return{w:b,h:L,limit:v,radius:m?b*.5:Math.min(b*.5,v),stretch:b<=512?2:b/256}}function it(f,m,b,L,v,u){const d=f.Lanternmist_LIGHTSHAFT_BEHAVIOUR??1,h=[0,6,10,15,30][f.Lanternmist_LIGHTSHAFT_QUALI_DEFINE??2],y=d===3?1:d===1?u:0,p=v+(1-v)*(b<.5?0:y),g=w=>.01*(f["Lanternmist_LIGHTSHAFT_"+w+"_I"]??100),z=g("SUNSET")*(1-m**3)+g("NOON")*m**3,C=(b*z+(1-b)*g("NIGHT"))*(1-L+L*g("RAIN"));return{extreme:p,gain:C,count:we(f)&&d?Math.floor(h*(1+.5*p)):0}}function st(f,m,b,L,v){const u=L.lanternmist,d=u==="BSL";let h;m.traverse(i=>{i.isDirectionalLight&&i.castShadow&&(h=i)});const y=Ve(b),p=$e(m,u,v),g=tt(m,u,p.lights,v),{width:z,height:C}=g.texture.image,w=[V(z,C),V(z,C)],T=d?[V(),V()]:[],c=V(),e={materialMap:g.texture,field:null,cameraWorld:new Y,origin:g.lower,halfWidth:new j,projection:new U,sceneImage:null,normals:f.rtND.texture,roof:y.map,roofMin:new ge,keyView:new Y,keyMap:null,keyDir:new j,keyRGB:new G,horizon:new G,sun:new U,local:new U,veil:new U,rays:new U,cave:new ge,lastView:new Y,bounce:null},t=Object.fromEntries(Object.entries(e).map(([i,S])=>[i,{value:S}]));for(const i of["resetField","shuffle","restart","antiBleed","extend","spin","samples","screenLight","exposureSky","shadowRange"])t[i]={value:0};const r=i=>new je({defines:d?{PAPER:1}:{},uniforms:t,fragmentShader:i,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",toneMapped:!1,depthWrite:!1,depthTest:!1}),o=r(ot),n=d?r(at):null,s=r(nt),a=p.lights[0].position,l=new j,x=new G;let _=0,M,Z=0,H=0,X,ne,B,$,re,ie;function _e(i,S,ee,P,W,N){B=N,p.update(W);const{profile:q,current:{minute:k}}=ee,A=Ne(q,k),O=Date.UTC(P.getFullYear(),P.getMonth(),P.getDate())/864e5,E=i.downpourActive?Ue(L.downpour,i,k,O,S.position.y).rain:i.Lanternmist_rain,I=Math.max(0,Math.sin(2*Math.PI*qe(q,A))),se=Math.sin(A.elevation*Math.PI/180),le=oe(.5+8*se);e.sun.set(le,I,se,E),e.horizon.set(A.a.horizon).lerp(x.set(A.b.horizon),A.t);const{w:te,h:Me,radius:Ce,stretch:ze,limit:Se}=rt(i,d);e.halfWidth.set(te/2,Me/2,te/2);const Ae=d?i.Lanternmist_MCBL_FOG?i.Lanternmist_MCBL_FOG_STRENGTH:0:i.Lanternmist_COLORED_LIGHT_FOG?i.Lanternmist_COLORED_LIGHT_FOG_I:0;e.local.set(Ce,(i.Lanternmist_COLORED_LIGHT_SATURATION??100)*.01,Ae,ze),$=te>0,re=He(i)&&i.Lanternmist_COLORED_DYNAMIC_LIGHTING,ie=i.Lanternmist_COLORED_CANDLE_LIGHT,t.shuffle.value=!!i.Lanternmist_MCBL_RANDOM,t.screenLight.value=!!i.Lanternmist_MCBL_SS,t.extend.value=$&&i.Lanternmist_MCBL_SS_MODE===0,t.antiBleed.value=!!i.Lanternmist_MCBL_SS_ANTI_BLEED,y.move(S.position,e.roofMin);const Te=Math.floor((S.position.x-e.roofMin.x)*8),ke=Math.floor((S.position.z-e.roofMin.y)*8),K=(R,D)=>y.map.image.data[(ke+D)*512+Te+R]-S.position.y;let ce=0,fe=0,me=0;for(let R=-2;R<=2;R++)for(let D=-2;D<=2;D++)K(R,D)>.12&&ce++,K(R,D)>.75&&fe++;for(const R of[-16,-8,0,8,16])K(R,0)<.12&&me++;t.exposureSky.value=1-ce/25,t.shadowRange.value=Se;const ue=i.Lanternmist_SPECIAL_PALE_GARDEN_LIGHTSHAFTS?oe((5-S.position.distanceTo(a))/2):0,{extreme:Ee,gain:Fe,count:Ie}=it(i,I,le,E,ue,fe/25*(1-me/5));e.rays.set(i.Lanternmist_LIGHTSHAFT_SUNSET_SATURATION??.25,Fe,Ee,ue),t.samples.value=Ie,e.cave.set((i.Lanternmist_CAVE_LIGHTING??0)*.01*(.005625+.043*.5),i.Lanternmist_CAVE_FOG?oe(K(0,0)*8/63):0),u==="CR"&&e.veil.set(i.Lanternmist_ATM_FOG_MULT,i.Lanternmist_ATM_FOG_DISTANCE,i.Lanternmist_ATM_FOG_ALTITUDE,+i.Lanternmist_BORDER_FOG)}function Le(i,S,ee){const P=(k,A)=>ee.call(f,k,A),W=S.projectionMatrix.elements;e.projection.set(W[0],W[5],W[8],W[9]),e.cameraWorld.copy(S.matrixWorld),t.sceneImage.value=i,h!=null&&h.shadow.map&&h.castShadow?(t.keyMap.value=h.shadow.map.texture,e.keyView.copy(h.shadow.matrix),h.getWorldPosition(e.keyDir).sub(h.target.getWorldPosition(l)).normalize(),e.keyRGB.copy(h.color)):t.samples.value=0;const N=S.position,q=[Math.floor(N.x*8),Math.floor(N.y*8),Math.floor(N.z*8),e.halfWidth.x,e.halfWidth.y,t.shuffle.value].join();if($){const k=g.update(ie,re)||M!==q||ne!==B,A=M===void 0||k&&B;k&&(Z=0);const O=A?32:B||Z>=56?0:2;for(let E=0;E<O;E++)t.resetField.value=A&&E===0,t.field.value=w[_].texture,_=1-_,P(o,w[_]);Z+=O,M=q}else M=void 0;if(ne=B,t.field.value=w[_].texture,t.screenLight.value){const k=Math.ceil(f.w/4),A=Math.ceil(f.h/4),O=[k,A,t.extend.value,t.antiBleed.value,e.halfWidth.x,e.halfWidth.y].join(),E=B||O!==X;X=B?void 0:O,E&&(H=0);for(const I of T)I.setSize(k,A);for(let I=0;I<(E?12:1);I++)t.spin.value=2.39996*(H%256),t.restart.value=E&&I===0,t.bounce.value=T[H%2].texture,P(n,T[++H%2]),e.lastView.multiplyMatrices(S.projectionMatrix,S.matrixWorldInverse);t.bounce.value=T[H%2].texture}else X=void 0;return c.setSize(f.w,f.h),P(s,c),c.texture}return{update:_e,paint:Le,dispose(){for(const i of[...w,...T,c,g.texture,y,p,o,s,n])i==null||i.dispose()}}}function pt(f,m,b,L,v){const u=v&&L.lanternmist==="EP";let d;function h(){d==null||d.dispose(),d=null}return{shot:u?Qe:Je[L.lanternmist],get active(){return!!d},begin(y,...p){if(!f.params.enabled||!y.enabled||!y.lanternmistActive){h();return}d??(d=st(f,m,b,L,u)),d.update(y,...p)},finish(y,p,g,z){const C=y.tComp.value;try{return y.tComp.value=d.paint(C,p,g),z()}finally{y.tComp.value=C}},dispose:h}}export{pt as lanternmist,it as shaftSettings,rt as volumeSize};
