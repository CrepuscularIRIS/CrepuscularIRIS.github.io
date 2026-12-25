import{a2 as y,a3 as b,V as g,a9 as _,aN as E,a4 as w}from"./index-wv5RTnng.js";const z=`
float coronaRadius(float age){return 70.*.02*age*exp(age*.1);}
vec3 swellLight(float level,vec3 amber,float shadow,float gain){
  return 1.+(.12*.82*level+.18*amber)*shadow*gain;
}
vec2 stormEnergy(vec3 delta,vec3 normal,float reach,float floorLight,bool leaf){
  float attenuation=exp(-15.*min(1.,length(delta)/reach));
  float cosine=clamp(dot(normalize(delta),normal),0.,1.);
  float lambert=mix(cosine,1.,floorLight);
  return attenuation*vec2(lambert*(leaf?.75*exp(attenuation-1.):1.),1.);
}
float boltAttenuation(float d,float span,float rate){
  return exp(-rate*min(1.,d/span));
}
vec3 iceFlash(vec3 rel,vec3 n){
  return vec3(77.,153.,255.)*boltAttenuation(length(rel),300.,10.)*clamp(dot(rel,n),0.,1.);
}
vec2 flecks(vec3 position){
  uvec3 axes=uvec3(1597334673u,3812015801u,2798796415u);
  uvec3 bins=axes*uvec3(ivec3(position));
  return vec2(axes.xy*(bins.z^bins.x^bins.y))/4294967295.;
}
`,A=`
uniform sampler2D frame,normalDepth;
uniform mat3 cameraBasis;
uniform vec4 projection;
uniform vec3 eye,origin;
uniform float phase,power;
uniform bool illuminate;
float coronaBell(float r){return exp(-r*r);}
`,B=`
uniform int mode;
uniform float level,voxel;
uniform vec3 amber,violet;
vec3 sparks(vec3 p,float age,float size,float noise){
  if(voxel>0.)p=(floor(p*voxel/8.)+.5)*8./voxel;
  float radius=length(p)/size;
  float a=radius*5./log(1.+.6*age);
  p.xz=mat2(cos(a),sin(a),-sin(a),cos(a))*p.xz;
  vec3 id=floor(.8*p*noise+2.7*sign(p)*exp(age*.3));
  vec2 f=pow(max(vec2(.000001),flecks(id)),vec2(40.*radius*radius))*max(0.,1.-radius);
  f+=vec2(.4,.1)*exp(-vec2(8.,3.)*radius*radius);
  return .1*(f.x*violet+f.y*sqrt(amber));
}
vec3 release(vec3 start,vec3 dir,float distanceLimit){
  float age=22.*phase;
  float tail=clamp(2.2-.1*age,0.,1.);
  float along=-dot(start,dir);
  float d=length(start+dir*clamp(along,0.,distanceLimit));
  if(tail<.99){
    float decay=28.*(1.-exp(-distanceLimit/280.))*exp(-10.*(1.-tail)-d*d/4900.)*tail;
    return (sqrt(amber)+.5*violet)*decay;
  }
  float size=coronaRadius(age);
  if(size<.001||d>=size)return vec3(0.);
  float halfSpan=sqrt(max(0.,size*size-d*d));
  float begin=max(0.,along-halfSpan),end=min(distanceLimit,along+halfSpan);
  float jitter=fract(dot(floor(gl_FragCoord.xy),vec2(.75487767,.5698403)));
  float at=begin+.5*jitter;
  vec3 c=vec3(0.);
  float noise=1.+.15*(1.+sin(age*5.));
  for(int i=0;i<150;i++){
    if(at>end)break;
    c+=sparks(start+dir*at,age,size,noise);
    at+=.5;
  }
  return c*.5;
}
// March toward the flash in the same projection that filled the depth buffer.
float visibleToSource(vec3 p,vec3 toLight){
  vec3 start=transpose(cameraBasis)*(p-eye),ray=transpose(cameraBasis)*toLight;
  float open=1.;
  for(int i=1;i<=24;i++){
    float t=float(i)/25.;
    vec3 q=start+ray*t*t;
    if(q.z>=-.04)break;
    vec2 uv=.5+.5*(projection.xy*q.xy/(-q.z)-projection.zw);
    if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))break;
    float gap=-q.z-1./max(.00001,texture2D(normalDepth,uv).a);
    if(gap>.018&&gap<.24)open=min(open,smoothstep(.04,.24,gap));
  }
  return open;
}
vec3 hall(vec3 colour,vec3 dir,float distanceLimit,vec3 n){
  if(power<=0.)return colour;
  vec3 p=eye+distanceLimit*dir,delta=origin-p;
  float range=length(delta),lambert=max(0.,dot(n,delta/max(.0001,range)));
  if(level>0.&&range<8.){
    float shadow=lambert*visibleToSource(p+.013*n,delta);
    colour*=swellLight(level,amber,shadow,power*exp(-.43*range));
  }
  float along=dot(origin-eye,dir);
  if(along<=0.)return colour;
  vec3 q=eye+min(along,distanceLimit)*dir-origin;
  float radial=length(q);
  if(mode!=1&&radial<1.65){
    float angle=atan(q.y,q.x)+phase*.64;
    float beams=pow(abs(cos(11.*angle+1.7*sin(7.*angle))),32.);
    float lengthScale=.51+.35*sin(5.*angle+2.*phase);
    colour+=power*(.11+amber)*(.76*beams*coronaBell(radial/lengthScale)+1.5*coronaBell(radial/.105));
  }
  if(mode!=0){
    vec3 volume=release((eye-origin)*68.,dir,distanceLimit*68.);
    float fade=clamp(2.2-2.2*phase,0.,1.);
    colour+=.27*volume;
    if(fade<.99){
      float diffuse=stormEnergy(delta*68.,n,800.,0.,false).x;
      vec3 tint=sqrt(amber);
      tint=mix(vec3(max(tint.r,max(tint.g,tint.b))),tint,.5);
      colour+=.024*tint*diffuse*(35.*fade*exp(-3.*(1.-fade)))*power;
    }
  }
  return colour;
}
`,L=`
float bend(float x){
  float t=floor(x);
  vec2 a=fract(sin(vec2(t,t+1.)*17.15+1.96)*18638.6);
  return mix(a.x,a.y,fract(x))-.5;
}
float channel(float y){
  return .54*bend(y*1.4)+.27*bend(y*3.7)+.09*bend(y*13.2)+.043*bend(y*39.)+.012*bend(y*132.);
}
float filament(vec2 p){
  float shaft=abs(p.x-channel(p.y));
  float forks=0.;
  for(int j=0;j<7;j++){
    float i=float(j),start=.75+i*.54;
    float z=start-p.y;
    if(z<=0.||z>1.2)continue;
    float axis=mod(i,2.)<1.?1.:-1.;
    float drift=axis*(.35+.54*fract(i*.71))*z;
    float d=p.x-channel(start)-drift-.49*(channel(z+i)-channel(i));
    forks+=.64*coronaBell(d/.005)*exp(-3.*z);
  }
  return (1.75*coronaBell(shaft/.009)+.21*coronaBell(shaft/.068)+forks)*smoothstep(0.,.65,p.y);
}
vec3 thunder(vec3 c,vec3 dir,float depth,vec3 n){
  if(power<=0.)return c;
  vec3 toBolt=origin-eye;
  float horizon=length(toBolt.xz);
  vec2 front=toBolt.xz/horizon;
  float along=dot(dir.xz,front);
  vec3 p=eye+dir*depth;
  float d=horizon/max(.001,along);
  vec3 q=eye+dir*d-origin;
  vec2 uv=vec2(dot(q.xz,vec2(-front.y,front.x)),q.y)*.23;
  vec3 hue=vec3(.56,.72,1.);
  if(along>0.&&q.y>0.&&depth>d)c+=filament(uv)*power*hue;
  if(!illuminate)return c;
  float sky=smoothstep(.0,.18,dir.y)*smoothstep(horizon*.94,horizon*2.6,depth);
  float scatter=sky*coronaBell(length(q.xz)/12.)*smoothstep(0.,.15,along);
  vec3 cloud=eye+dir*min(depth,d);
  vec3 delta=(origin-p)*2.;
  float grain=dot(clamp(c,0.,1.),vec3(.299,.587,.114));
  #ifdef BAY
    // Photon adds to the ambient in-cloud term and to the integrated sky.
    vec3 ambient=(.008+.037*grain)*hue;
    c+=4.*power*(ambient*sky+(.031+.071*grain)*scatter*hue);
  #elif defined GROVE
    vec3 ground=delta;
    ground.y=clamp(0.,delta.y+16.,delta.y+116.);
    vec3 m=(origin-cloud)*2.;
    m.y=clamp(0.,m.y,m.y+116.);
    float haze=boltAttenuation(length(m),300.,15.);
    float sheet=boltAttenuation(length(m),400.,10.);
    c+=power*(iceFlash(ground,n)*(.00047+.00093*grain)+vec3(77.,153.,255.)*
      (.00063*sheet*sky+.000125*haze*min(1.,depth/9.)));
  #else
    delta.y=max(0.,delta.y)+2.;
    bool leaf=c.g>max(c.b,c.r)*1.16;
    vec2 energy=10.*stormEnergy(delta,n,550.,.12,leaf)+.1*min(1.,length(delta)/550.);
    vec3 cloudDelta=(origin-cloud)*2.;
    cloudDelta.y=max(0.,cloudDelta.y)+2.;
    vec2 skyEnergy=stormEnergy(cloudDelta,vec3(1.),550.,0.,false);
    float indirect=.5*skyEnergy.y+.1*energy.y*(1.-grain);
    c+=power*hue*((.004+.014*grain)*(energy.x+indirect)+.09*sky*skyEnergy.x+.064*scatter);
  #endif
  return c;
}
`;function S(r){const a=r==="EP";return(r==="PH"?`#define BAY
`:r==="BL"?`#define GROVE
`:"")+A+z+(a?B:L)+`
void main(){
  ivec2 i=ivec2(gl_FragCoord.xy);
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(frame,0));
  vec4 c=texelFetch(frame,i,0),nd=texelFetch(normalDepth,i,0);
  vec3 ray=cameraBasis*vec3((uv*2.-1.+projection.zw)/projection.xy,-1.);
  float farEdge=min(600.,length(ray)/max(.0001,nd.a));
  vec3 normal=cameraBasis*(nd.rgb*2.-1.);
  normal=length(normal)>.001?normalize(normal):-normalize(ray);
  gl_FragColor=vec4(${a?"hall":"thunder"}(c.rgb,normalize(ray),farEdge,normal),c.a);
}
`}function k(r,a=!1){const s=a?-3.5:2;switch(r){case"EP":return{position:[0,1.05,4.85],target:[0,1.45,.55],fov:52};case"BL":return{position:[-.5,1.4,2.4],target:[-2.2,2.05,-9],fov:68};case"PH":return{position:[5,3,-27],target:[2,5.8,-17],fov:62};default:return{position:[s,1.62,2],target:[s-.83,2.6,-8.3],fov:65}}}function M(r){let a,s,d,f=0;return(e,u,t,o,i,l)=>{const n=e.enabled&&e.surgeActive?e.Surge_source:-1;if((n!==a||u<f)&&(f=n===2&&r?-1/0:u),r&&n===2&&!t&&a===n&&(s===!1&&i||o&&d!=null&&o.step>d)&&(f=u),a=n,s=i,d=o==null?void 0:o.step,n<0)return 0;if(!n||t)return e.Surge_phase;const m=u-f;return n===1?Math.min(1,m%12/8):r?Math.min(1,m/4.8):e.downpourActive&&(e.Downpour_DISABLE_LOCAL_PRECIPITATION||!e.Downpour_climate)&&(!e.Downpour_passing||l%60<36)?Math.min(1,m%21/6):0}}function D(r,a,s){const d=a==="EP"?[0,1.89,.69]:a==="BL"?[-5,.1,-19]:a==="PH"?[.45,0,1.4]:[s?-3.5:2,0,-14],f=new y(1,1,{type:b,depthBuffer:!1}),e={origin:{value:new g(...d)},eye:{value:new g},cameraBasis:{value:new E},projection:{value:new _},frame:{value:f.texture},normalDepth:{value:r.rtND.texture},amber:{value:new g},violet:{value:new g},voxel:{value:0},level:{value:0},mode:{value:0},phase:{value:0},power:{value:0},illuminate:{value:!0}},u=new w({uniforms:e,depthTest:!1,depthWrite:!1,toneMapped:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:S(a)});return{set(t,o){e.phase.value=o;const i=o>0&&o<1?Math.sin(Math.PI*o)**2:0;if(e.power.value=a==="PH"&&o>.5?i*2**(-(o-.5)*6/.75):i,a==="EP"){e.mode.value=t.Surge_DRAGON_DEATH_EFFECT,e.level.value=t.Surge_END_FLASH_SHADOW,e.voxel.value=t.beaconActive?t.Beacon_END_CRYSTAL_VOXEL_PIXEL:0;const l=t.curtainActive?t.Curtain_E_BEAMS_AMBIENT_INFLUENCE:0,n=e.violet.value,m=e.amber.value;for(const[c,v]of["R","G","B"].entries()){const p=t.curtainActive?t["Curtain_E_BEAM_"+v+"_NEW"]:[.54,.24,1][c];n.setComponent(c,((1-l)*p+l*[.28,.21,.43][c])**3),m.setComponent(c,t.curtainActive?t["Curtain_E_DRAGON_BEAM_"+v+"_NEW"]*t.Curtain_E_DRAGON_BEAM_I:[1,.3,0][c])}n.normalize().multiplyScalar(2.5*(t.curtainActive?t.Curtain_E_BEAM_I:1));for(let c=0;c<3;c++)n.setComponent(c,Math.sqrt(n.getComponent(c)))}else e.illuminate.value=a==="Rain"?t.Surge_RAIN_ATMOSPHERE:t.Surge_LIGHTNING_FLASH},select(t,o,i){const l=o.projectionMatrix.elements;return e.projection.value.set(l[0],l[5],l[8],l[9]),e.eye.value.setFromMatrixPosition(o.matrixWorld),e.cameraBasis.value.setFromMatrix4(o.matrixWorld),f.setSize(r.w,r.h),i.call(r,t,f),u},dispose(){f.dispose(),u.dispose()}}}function C(r,a,s){const d=M(a==="EP"),f=typeof matchMedia=="function"&&matchMedia("(prefers-reduced-motion: reduce)");let e,u=!1,t=!1;function o(){e==null||e.dispose(),e=null}return{shot:k(a,s),get active(){return!!e},get breakHistory(){return u},prepare(i,l,n,m,c,v){const p=d(i,l,n||f.matches,m,c,v),h=i.enabled&&i.surgeActive&&r.params.enabled,x=h&&a==="Rain"&&i.Surge_RAIN_ATMOSPHERE&&p>0&&p<1;if(u=x||t,t=x,!h)return o();e??(e=D(r,a,s)),e.set(i,p)},select(i,l,n){return(e==null?void 0:e.select(i,l,n))??i},dispose:o}}export{M as pulseClock,C as surge,k as surgeView};
