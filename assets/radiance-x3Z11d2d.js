import{l as H}from"./sceneHours-BmMCDglZ.js";import{V as v,aN as W,a9 as j,a2 as k,a3 as U,a4 as B}from"./index-wv5RTnng.js";import{l as X}from"./radianceGrid-gCqSilv7.js";const N=`
uniform sampler2D previousField;
uniform vec3 cells,windowMin;
uniform float columns,windowSize;
vec2 tile(float z){return vec2(mod(z,columns),floor(z/columns))*cells.xy;}
bool outside(vec3 p){
  vec3 rel=p-windowMin;
  return any(lessThan(rel,vec3(0.)))||any(greaterThanEqual(rel,vec3(windowSize)))||
    any(lessThan(p,vec3(0.)))||any(greaterThanEqual(p,cells));
}
`,K=N+`
uniform sampler2D cellData;
uniform bool firstStep;
vec4 neighbour(vec3 p){
  vec3 q=clamp(p,windowMin,windowMin+windowSize-1.);
  if(outside(q))return vec4(0.);
  return texelFetch(previousField,ivec2(tile(q.z)+q.xy),0);
}
vec4 propagate(vec4 centre,vec4 faces,vec4 tint){
  return (1.05*centre+faces)*(1./7.35)*tint*tint;
}
void main(){
  vec2 f=floor(gl_FragCoord.xy);
  vec2 index=floor(f/cells.xy);
  vec3 p=vec3(f-index*cells.xy,index.x+index.y*columns);
  if(outside(p)){gl_FragColor=vec4(0.);return;}
  vec4 cell=texelFetch(cellData,ivec2(f),0);
  if(cell.a>.5){
    vec3 e=cell.rgb*(255./32.);
    gl_FragColor=vec4(e*e,dot(e*e,vec3(.2627,.678,.0593)));
    return;
  }
  if(firstStep||max(max(cell.r,cell.g),cell.b)==0.){gl_FragColor=vec4(0.);return;}
  vec3 d=vec3(1.,0.,0.);
  vec4 faces=neighbour(p+d.xyz)+neighbour(p-d.xyz)+neighbour(p+d.yxz)+neighbour(p-d.yxz)+neighbour(p+d.zyx)+neighbour(p-d.zyx);
  gl_FragColor=propagate(neighbour(p),faces,vec4(cell.rgb,dot(cell.rgb,vec3(.2627,.678,.0593))));
}
`,Y=N+`
uniform sampler2D sceneLight,normalDepth;
uniform vec3 eyeCell,ambientTint;
uniform float cellsPerMetre;
uniform mat3 rotation;
uniform vec4 lens;
uniform float blockGain,fillMode,mistStrength;
uniform int mistCount,region;
vec4 layer(vec2 p,float z){
  vec2 coord=tile(z)+clamp(p,vec2(.5),cells.xy-.5);
  return texture2D(previousField,coord/vec2(textureSize(previousField,0)));
}
vec4 lookup(vec3 p){
  if(outside(p))return vec4(0.);
  float z=clamp(p.z-.5,0.,cells.z-1.);
  return mix(layer(p.xy,floor(z)),layer(p.xy,min(floor(z)+1.,cells.z-1.)),fract(z));
}
`,Z=Y+`vec3 lampFill(vec3 coloured,vec3 base,float mode){
  const vec3 weights=vec3(.2627,.678,.0593);
  vec3 extra=base;
  if(mode>1.5)extra=.25*(base+dot(base,weights))*base;
  return coloured+extra*exp2(-4.*dot(coloured,weights));
}
vec3 surfaceLight(vec3 p,vec3 normal){
  if(outside(p))return vec3(0.);
  vec4 field=lookup(p+.5*normal);
  vec3 lit=sqrt(max(vec3(0.),field.rgb))*1.25*blockGain;
  vec3 warm=vec3(1.,.75,.63)*sqrt(max(field.a,0.));
  if(fillMode>.5)lit=lampFill(lit,warm,fillMode);
  vec3 d=abs(p-eyeCell);
  float fade=clamp((2.*max(max(d.x,d.y),d.z)/windowSize-.75)*4.,0.,1.);
  return mix(lit,warm,fade);
}
vec3 transport(vec3 optical){
  return (1.-exp(-optical))/max(optical,vec3(.000001));
}
void coefficients(float h,out vec3 scatter,out vec3 extinction){
  if(region>=2){
    scatter=vec3(mistStrength*(region==2?.05:.06));
    extinction=scatter*exp2(-4.*ambientTint);
  }else if(region==1){
    extinction=vec3(.025*mistStrength);
    scatter=.95*extinction;
  }else{
    vec2 density=.5*exp2(min(vec2(0.),(1.-h)/vec2(8.,2.)));
    vec3 air=vec3(.0008,.0013,.002)*density.x;
    scatter=8.*mistStrength*max(vec3(.001),air+.004*density.y);
    extinction=8.*mistStrength*max(vec3(.001),air+.0046*density.y);
  }
}
vec3 radianceMist(vec3 dir,float farCell){
  if(mistCount==0||mistStrength<=0.)return vec3(0.);
  vec3 lo=max(vec3(0.),windowMin),hi=min(cells,windowMin+windowSize);
  vec3 inv=mix(vec3(-1.),vec3(1.),step(vec3(0.),dir))/max(abs(dir),vec3(1e-6));
  vec3 nearT=min((lo-eyeCell)*inv,(hi-eyeCell)*inv);
  vec3 farT=max((lo-eyeCell)*inv,(hi-eyeCell)*inv);
  float s=max(0.,max(max(nearT.x,nearT.y),nearT.z));
  float stop=min(farCell,min(min(farT.x,farT.y),farT.z));
  if(stop<=s)return vec3(0.);
  float segment=(stop-s)*.1/(pow(1.1,float(mistCount))-1.);
  vec3 sum=vec3(0.),visibility=vec3(1.);
  float jitter=.32+.36*fract(dot(floor(gl_FragCoord.xy),vec2(.7548777,.5698403)));
  for(int i=0;i<32;i++){
    if(i>=mistCount)break;
    float t=s+jitter*segment;
    vec3 p=eyeCell+t*dir;
    vec3 glow=pow(max(lookup(p).rgb,vec3(0.)),vec3(.625));
    float weight=segment*(.1+.9*min(1.,t*t/1024.));
    vec3 scatter,extinction;
    coefficients((p.y-eyeCell.y)/cellsPerMetre+1.6,scatter,extinction);
    vec3 optical=weight*extinction;
    sum+=glow*visibility*transport(optical)*scatter*weight;
    visibility*=exp(-optical);
    s+=segment;
    segment*=1.1;
  }
  return sum*.07957747;
}
void main(){
  ivec2 pixel=ivec2(gl_FragCoord.xy);
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(sceneLight,0));
  vec4 colour=texelFetch(sceneLight,pixel,0);
  vec4 nd=texelFetch(normalDepth,pixel,0);
  vec3 ray=rotation*vec3((uv*2.-1.+lens.zw)/lens.xy,-1.);
  float distanceCells=length(ray)*cellsPerMetre/max(.00001,nd.a);
  vec3 dir=normalize(ray);
  if(nd.a>0.){
    vec3 p=eyeCell+dir*distanceCells;
    vec3 n=normalize(rotation*(nd.rgb*2.-1.));
    vec3 albedo=clamp(sqrt(max(colour.rgb,vec3(0.))),.11,.93);
    colour.rgb+=.64*albedo*surfaceLight(p,n);
  }
  colour.rgb+=8.*radianceMist(dir,distanceCells);
  gl_FragColor=colour;
}
`,$={OVERWORLD:0,UNDERGROUND:1,NETHER:2,END:3},J="void main(){gl_Position=vec4(position.xy,0.,1.);}",C=(n,a)=>new k(n,a,{type:U,depthBuffer:!1});function G(n,a,t,e,i){const c=Math.max(Math.abs(t.x),Math.abs(t.y),Math.abs(t.z)),r=i||!c?0:.35*e/c;return n.set(Math.floor(a.x)-e/2-Math.floor(t.x*r),Math.floor(a.y)-e/2-Math.floor(t.y*r),Math.floor(a.z)-e/2-Math.floor(t.z*r))}function P(n,a,t,e){const i=(e==null?void 0:e.field)??X(a,t),{width:c,height:r}=i.texture.image,u=[C(c,r),C(c,r)],f=C(1,1),p=new v,s=new v,g=new v,q=new v(...i.lower),S=new W,z=new j,l={...e==null?void 0:e.uniforms,sceneLight:{value:f.texture},normalDepth:{value:n.rtND.texture},cellData:{value:i.texture},previousField:{value:null},firstStep:{value:!0},windowMin:{value:s},windowSize:{value:0},cells:{value:new v(...i.n)},columns:{value:i.columns},cellsPerMetre:{value:i.scale},eyeCell:{value:p},rotation:{value:S},lens:{value:z},ambientTint:{value:t==="END"?new v(.19,.1,.32):new v(.45,.08,.035)},blockGain:{value:0},fillMode:{value:0},mistStrength:{value:0},mistCount:{value:0},region:{value:$[t]}},L=m=>new B({uniforms:l,fragmentShader:m,vertexShader:J,depthWrite:!1,depthTest:!1,toneMapped:!1}),T=L((e==null?void 0:e.propagation)??K),F=L((e==null?void 0:e.lighting)??Z);let w,d=0,b=0,O=!1;return{select(m,x,o,R,h,A){const _=e?e.configure(o):o.Radiance_VOXEL_VOLUME_SIZE,y=x.projectionMatrix.elements;z.set(y[0],y[5],y[8],y[9]),S.setFromMatrix4(x.matrixWorld),g.setFromMatrixColumn(x.matrixWorld,2),p.setFromMatrixPosition(x.matrixWorld).multiplyScalar(i.scale).sub(q),G(s,p,g,_,!!e||o.Radiance_VOXEL_VOLUME_CENTER===1),l.windowSize.value=_;const D=[s.x,s.y,s.z,_].join("/"),E=i.update(e?o:A)||w!==D||O!==h;E&&(b=0);const V=w===void 0||h&&E;w=D,O=h;const I=V?28:h||b>=48?0:2;for(let M=0;M<I;M++)l.firstStep.value=V&&M===0,l.previousField.value=u[d].texture,d=1-d,R.call(n,T,u[d]);return b+=I,l.previousField.value=u[d].texture,e||(l.blockGain.value=o.Radiance_BLOCKLIGHT_I,l.fillMode.value=o.Radiance_COLORED_LIGHTS_VANILLA_LIGHTMAP_CONTRIBUTION?1+o.Radiance_COLORED_LIGHTS_VANILLA_LIGHTMAP_CONTRIBUTION_FALLOFF:0,l.mistStrength.value=o["Radiance_LPV_VL_INTENSITY_"+t],l.mistCount.value=o.Radiance_LPV_VL?o.Radiance_LPV_VL_STEPS:0),f.setSize(n.w,n.h),R.call(n,m,f),F},dispose(){T.dispose(),F.dispose(),f.dispose(),i.texture.dispose();for(const m of u)m.dispose()}}}function Q(n,a,t){let e,i;function c(){e==null||e.dispose(),e=null}return{prepare(r){i=r,!n.params.enabled||!r.enabled||!r.Radiance_COLORED_LIGHTS?c():e??(e=P(n,a,t))},get needsDepth(){return!!e},select(r,u,f,p,s){if(!e)return r;const g=t==="OVERWORLD"?H(s.profile,s.current.minute).night:1;return e.select(r,u,i,f,p,g)},dispose:c}}const re=Object.freeze(Object.defineProperty({__proto__:null,radiance:Q,volume:P,windowOrigin:G},Symbol.toStringTag,{value:"Module"}));export{N as g,Y as l,re as r,P as v};
