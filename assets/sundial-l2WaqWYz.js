import{a2 as m,a3 as v,V as c,a8 as x,a9 as d,a6 as p,a4 as h}from"./index-uakagQcP.js";import{f as S}from"./recessShader-L98RuaNu.js";const y=`
float longBlock(float gap,float n){
  float t=4.+.5*n;
  return smoothstep(0.,.5,gap)*(1.-smoothstep(t,t+1.,gap));
}
float sill(float sky,float threshold){
  float x=smoothstep(threshold,1.,sky);
  return x*x;
}
float shelter(float eye,float surface){
  float x=eye+surface;
  return min(1.,x*x);
}
`,_=`
float horizon(vec3 p,vec3 light,float jitter){
  float d=exp2(.5*jitter-2.),transmit=1.;
  for(int i=0;i<16;i++){
    vec3 q=p+d*light;
    vec2 uv=onDial(q);
    if(outside(uv)||q.z>=-planes.x)break;
    transmit*=1.-longBlock(-q.z-axialAO(uv),float(i));
    if(transmit<.001)break;
    d*=sqrt(2.);
  }
  return transmit;
}
`,z=`
float fine(vec3 p,vec3 n,vec3 light,float jitter){
  float fov=degrees(2.*atan(1./lens.y));
  float pixel=1./min(pixels.x,pixels.y);
  vec3 stride=light*max(-p.z*3e-5*fov,.06*settings.z/settings.w);
  vec3 origin=p+stride*1000.*pixel+n*(.008*fov*(-p.z)*pixel/max(.01,dot(light,n)));
  float jump=1.;
  for(int i=0;i<12;i++){
    vec3 q=origin+stride*(jump*jitter);
    vec2 uv=onDial(q);
    if(outside(uv)||q.z>=-planes.x)break;
    float gap=-q.z-axialAO(uv);
    if(gap>0.&&gap<.025-.0125*p.z)return 0.;
    origin+=stride*jump;
    jump+=.3;
  }
  return 1.;
}
`,O=`
// Project in reciprocal depth, where the light ray is a line.
float contact(vec3 p,vec3 light,float jitter){
  float z=-p.z;
  vec2 dir=.5*pixels*lens.xy*(light.xy*z+p.xy*light.z);
  float stride=(z>24.?6.:3.)/max(.001,max(abs(dir.x),abs(dir.y)));
  vec2 stepUV=dir*stride/pixels;
  float stepInv=light.z*stride;
  for(int i=0;i<16;i++){
    float k=float(i)+jitter;
    vec2 uv=gl_FragCoord.xy/pixels+k*stepUV;
    float iz=1./z+k*stepInv;
    if(outside(uv)||iz<=0.||iz>=1./planes.x)break;
    float front=geometryAO(uv).a;
    float delta=front-iz;
    if(delta>.0001*iz&&delta<=abs(stepInv)+.0001*front&&delta<.035*front)return 0.;
  }
  return 1.;
}
`,A=`
float corner(vec3 p,vec3 n,vec2 uv,float noise){
  float sum=0.;
  for(int i=0;i<12;i++){
    float k=float(i);
    vec2 at=uv+polarAO(2.4*k+noise*6.28)*(.04+.037*k)*lens.xy/max(.7,-p.z);
    if(outside(at))continue;
    vec3 offset=viewAO(at,axialAO(at))-p;
    float d=length(offset);
    sum+=max(0.,dot(n,offset)/max(.005,d)-.075)*(1.-smoothstep(.35,1.5,d));
  }
  return min(1.,sum/5.);
}
`;function w(e){const t=e==="BSL",n=e==="BL";return S+y+`
uniform vec3 toSun;
uniform float ink;
bool outside(vec2 uv){return any(greaterThan(abs(uv-.5),vec2(.5)));}
vec2 onDial(vec3 p){return .5+.5*(lens.xy*p.xy/max(.0001,-p.z)-lens.zw);}
`+(t||n?A:"")+(n?O:e==="ITT"?z:_)+`
vec3 dialShade(vec2 uv){
  vec4 cell=geometryAO(uv);
  if(cell.a<.00001)return vec3(1.);
  vec3 p=viewAO(uv,1./cell.a),n=normalize(cell.xyz*2.-1.);
  vec3 light=toSun*mat3(worldFromEye);
  float jitter=grainAO(gl_FragCoord.xy);
  float direct=smoothstep(-.02,.45,dot(n,light));
  vec3 tint=vec3(1.);
`+(n||t?`
  float ao=corner(p,n,uv,jitter);
  float up=(mat3(worldFromEye)*n).y;
  float sky=satAO(.8+.2*up-.74*ao);
`:"")+(n?`
  if(settings.x>0.)tint*=1.-direct*(1.-contact(p,light,jitter));
  if(settings.y>0.){
    float openSky=0.;
    for(int i=0;i<6;i++)openSky+=smoothstep(6.,24.,axialAO(vec2((float(i)+.5)/6.,.94)));
    tint*=shelter(openSky/12.,sky);
  }
`:t?`
  float farMask=smoothstep(4.,20.,length(p));
  tint*=1.-settings.z*ao;
  tint*=1.-.42*direct*farMask*(1.-sill(sky,settings.y));
  if(settings.x>0.)tint*=mix(vec3(1.),vec3(.4,.48,.61),direct*farMask*(1.-horizon(p,light,jitter)));
`:e==="SOL"?`
  tint-=.5*direct*(1.-horizon(p,light,jitter))*vec3(.84,.78,.64);
`:`
  tint*=1.-direct*(1.-fine(p,n,light,jitter));
`)+`
  return mix(vec3(1.),tint,ink);
}
void main(){
  vec2 uv=gl_FragCoord.xy/pixels;
  gl_FragColor=texture2D(frameLit,uv)*vec4(dialShade(uv),1.);
}
`}function L(e){const[t,n]={PH:[[.68,1.28,.06],[-.68,.44,-4.9]],ITT:[[-.4,1.6,8],[1.9,1,-3]],BSL:[[6.4,1.6,1.6],[6.6,.82,-8]],BL:[[1.08,1.04,-3.2],[-.22,.63,-7.2]],SOL:[[1.2,1.42,-3.8],[.25,.68,-6.8]]}[e];return{position:t,target:n,fov:68}}function k(e,t){return!t.enabled||!t.sundialActive||!t.Sundial_ink?null:e==="ITT"&&t.Sundial_SCREEN_SPACE_SHADOWS?[1,0,t.meridianActive?t.Meridian_shadowDistance:192,t.Sundial_shadowMapResolution]:e==="SOL"&&t.Sundial_SS_SHADOWS?[1,0,0,0]:e==="BL"&&(t.Sundial_SCREENSPACE_CONTACT_SHADOWS||t.Sundial_OLD_LIGHTLEAK_FIX)?[+t.Sundial_SCREENSPACE_CONTACT_SHADOWS,+t.Sundial_OLD_LIGHTLEAK_FIX,0,0]:e==="BSL"?[+t.Sundial_SHADOW_LOD,t.Sundial_SHADOW_SKY_FALLOFF,t.Sundial_ambientOcclusionLevel,0]:null}function j(e,t,n){const i=new m(1,1,{type:v,depthBuffer:!1}),f=new c,o={pixels:new p,planes:new p,lens:new d,settings:new d,worldFromEye:new x,toSun:new c,frameND:e.rtND.texture,frameLit:i.texture,ink:1},a=Object.fromEntries(Object.entries(o).map(([s,r])=>[s,{value:r}])),l=new h({uniforms:a,toneMapped:!1,depthTest:!1,depthWrite:!1,fragmentShader:w(t),vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}"});return{configure(s,r){o.settings.fromArray(s),a.ink.value=r},select(s,r,g){const u=r.projectionMatrix.elements;return o.pixels.set(e.w,e.h),o.planes.set(r.near,r.far),o.lens.set(u[0],u[5],u[8],u[9]),o.worldFromEye.copy(r.matrixWorld),n.getWorldPosition(o.toSun).sub(n.target.getWorldPosition(f)).normalize(),i.setSize(e.w,e.h),g.call(e,s,i),l},dispose(){i.dispose(),l.dispose()}}}function E(e,t,n){let i,f;e.traverse(a=>{a.isDirectionalLight&&(!f||a.castShadow)&&(f=a)});function o(){i==null||i.dispose(),i=null}return{shot:L(n),get active(){return!!i},prepare(a){const l=k(n,a);if(!f||!l||!t.params.enabled)return o();i??(i=j(t,n,f)),i.configure(l,a.Sundial_ink)},select(a,l,s){return(i==null?void 0:i.select(a,l,s))??a},dispose:o}}export{k as raySettings,E as sundial,L as sundialView};
