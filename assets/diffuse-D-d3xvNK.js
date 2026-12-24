import{a6 as y,a7 as R,a8 as A,a5 as F,a1 as G,a2 as L,a3 as k,aV as T}from"./index-CVQZXZsH.js";import{a as M,l as j}from"./sceneHours-BmMCDglZ.js";import{f as C}from"./recessShader-L98RuaNu.js";import{b as E}from"./recessHorizon-zNiSuk-F.js";const I=C+`
void main(){
  vec2 uv=(gl_FragCoord.xy*4.+.5)/pixels;
  gl_FragColor=vec4(geometryAO(uv).a);
}
`,N=`
float cornerCurve(float amount){
  float a=clamp(1.-amount*amount,0.,1.);
  return a*a*a*a*a;
}
float spiralCurve(float corner,float visibility){
  float a=visibility*visibility;
  return min(corner,a*a*a);
}
vec2 spiralPoint(float index,float seed){
  float turn=index+.897*seed;
  return vec2(cos(2.26*3.14159265*turn),sin(2.26*3.14159265*turn))*turn/(6.+.897*seed);
}
float skyWeight(float h,float light){
  return .05+.95*max(h,(1.-light)*(1.-light));
}
`,S=C+`
uniform int method;
uniform bool smoothing;
uniform sampler2D transferMap;
vec2 points(){return ceil(.5*pixels);}
`,P=S+N+`
#define BOUNCE_BLISS
`+E+`
uniform sampler2D grid;
uniform bool longRange,useGrid,directional,outside;
uniform int countRays;
uniform float gain,level,aoGain;
uniform vec3 zenith,rim;

float spiralShade(vec2 uv,vec3 p,vec3 n,float seed){
  float d=p.z*p.z,scale=lens.y/(3.*(1.+min(5.,d*.02)));
  float limit=10.*d*scale/mix(4.,50.,satAO(d-.1));
  float total=0.,valid=0.;
  for(int i=0;i<7;i++){
    vec2 q=uv+spiralPoint(float(i),seed)*.3*scale*vec2(1.,pixels.x/pixels.y);
    if(any(lessThan(q,vec2(0.)))||any(greaterThanEqual(q,vec2(1.))))continue;
    q=(floor(q*pixels)+.5)/pixels;
    vec3 v=viewAO(q,axialAO(q))-p;
    float r=dot(v,v);
    if(r<=.00001)continue;
    valid++;
    total+=satAO(dot(n,v)*inversesqrt(r))*satAO(1.-r/limit);
  }
  return max(0.,1.-aoGain*total/max(1.,valid));
}
// Use a fixed local neighbourhood for the corner term. Game meshes have no block AO channel.
float cornerShade(vec2 uv,vec3 p,vec3 n){
  float shade=0.;
  for(int i=0;i<8;i++){
    vec2 q=uv+polarAO(float(i)*piAO*.25)*max(vec2(2.)/pixels,.098*lens.xy/(-p.z));
    vec3 v=viewAO(q,axialAO(q))-p;
    float d=length(v);
    shade+=satAO(dot(v,n)/max(.001,d)-.045)*satAO(1.-d/.75);
  }
  return cornerCurve(level*shade*.125);
}
bool tracePoint(vec3 p,vec3 dir,float offset,out vec2 hit){
  int steps=longRange?50:10;
  float reach=longRange?22.:4.5;
  float last=-p.z;
  for(int i=0;i<steps;i++){
    float k=(float(i)+.5+.5*offset)/float(steps);
    vec3 q=p+dir*(.035+reach*k*k);
    if(q.z>=-planes.x||q.z<=-planes.y)break;
    hit=planeAO(q);
    if(any(lessThan(hit,vec2(0.)))||any(greaterThanEqual(hit,vec2(1.))))break;
    float z=useGrid?1./max(1./planes.y,texelFetch(grid,ivec2(hit*pixels)/4,0).r):axialAO(hit);
    if(z< -q.z&&z>min(last,-q.z)-(.045+.008*z))return true;
    last=-q.z;
  }
  return false;
}
vec3 gatherLight(vec3 p,vec3 n,vec2 seed,vec3 base){
  vec3 t=rightAO(n),b=cross(n,t),result=vec3(0.);
  float exposure=outside?.86:.21;
  float floorLight=.1+.9*(1.-exposure)*(1.-exposure);
  for(int i=0;i<countRays;i++){
    vec2 pair=fract(seed+float(i)*vec2(.754877666,.569840296));
    vec2 disk=polarAO(2.*piAO*pair.x)*sqrt(pair.y);
    vec3 dir=t*disk.x+b*disk.y+n*sqrt(1.-pair.y);
    vec2 hit;
    if(tracePoint(p+n*(.025-.002*p.z),dir,seed.x,hit)){
      if(method==4){
        vec3 source=clamp(texture2D(frameLit,hit).rgb,0.,3.);
        result+=gain*source*(.085+.54*sqrt(clamp(base,0.,1.)));
      }
    }else{
      float h=(mat3(worldFromEye)*dir).y;
      if(directional){
        vec3 sky=mix(rim,zenith,smoothstep(.0,.85,h));
        vec3 tint=2.5*pow(max(vec3(0.),sky),vec3(.7));
        result+=base*mix(vec3(.78),tint,exposure*.52)+.04*exposure*tint;
      }else result+=base*max(floorLight,skyWeight(h,exposure));
    }
  }
  return result/float(countRays);
}
void main(){
  vec2 uv=(floor(gl_FragCoord.xy/points()*pixels)+.5)/pixels;
  vec4 g=geometryAO(uv);
  gl_FragColor=vec4(0.);
  if(g.a<=1./planes.y)return;
  vec3 p=viewAO(uv,1./g.a),n=normalize(2.*g.rgb-1.);
  vec2 seed=vec2(grainAO(gl_FragCoord.xy),grainAO(gl_FragCoord.yx+249.));
  if(method<3){
    float v=cornerShade(uv,p,n);
    if(method==1)v=spiralCurve(v,spiralShade(uv,p,n,seed.x));
    if(method==2){
      vec3 bent;
      v=min(v,arcVisibility(uv,p,n,seed,bent).x);
    }
    gl_FragColor=vec4(vec3(v),-p.z);
  }else{
    vec3 base=max(vec3(0.),texture2D(frameLit,uv).rgb);
    gl_FragColor=vec4(gatherLight(p,n,seed,base)-base,-p.z);
  }
}
`,U=S+`
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 colour=texelFetch(frameLit,px,0);
  gl_FragColor=colour;
  float inverseZ=texelFetch(frameND,px,0).a;
  if(inverseZ<=1./planes.y)return;
  float z=1./inverseZ;
  vec3 sum=vec3(0.);
  float weights=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    if(method==1&&(!smoothing||i*j==0)&&(i!=0||j!=0))continue;
    ivec2 q=clamp(px/2+ivec2(i,j),ivec2(0),ivec2(points())-1);
    vec4 tap=texelFetch(transferMap,q,0);
    if(tap.a<=0.)continue;
    float dz=abs(tap.a-z);
    float w=method==1?float(dz<.005*planes.y):
      exp(-dz/(.012+.028*z))/(1.+.5*float(i*i+j*j));
    weights+=w;
    sum+=tap.rgb*w;
  }
  if(weights<.001)return;
  vec3 transfer=sum/weights;
  vec3 delta=method<3?colour.rgb*(transfer-1.):transfer;
  // Preserve emissive accents and the direct component of the composite.
  float highlight=max(colour.r,max(colour.g,colour.b));
  float share=(method<3?.67:.37)*(1.-smoothstep(.62,1.7,highlight));
  gl_FragColor=vec4(max(vec3(0.),colour.rgb+share*delta),colour.a);
}
`;function B(i){return i==="Cedar"?{position:[1.08,1.04,-3.2],target:[-.22,.63,-7.2],fov:59}:{position:[.15,1.22,8.48],target:[-1.05,1,3.95],fov:64}}function V(i,u){const a=u==="Cedar",v=M[a?"shrine-1":"izakaya-1"],r=e=>new G(1,1,{depthBuffer:!1,type:L,...e}),l=r(),n=r(),p=new y,s={pixels:new F,planes:new F,lens:new A,settings:new A(2,2,3,2),worldFromEye:new R,zenith:new y,rim:new y,outside:a,frameND:i.rtND.texture,frameLit:l.texture,transferMap:n.texture,grid:null,gain:1,level:1,aoGain:1,method:1,smoothing:!0,longRange:!1,directional:!1,useGrid:!1,countRays:4},t=Object.fromEntries(Object.entries(s).map(([e,f])=>[e,{value:f}])),g=e=>new k({vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:e,uniforms:t,toneMapped:!1,depthTest:!1,depthWrite:!1}),b=g(P),z=g(U);let o,c;function _(){o==null||o.dispose(),c==null||c.dispose(),o=c=t.grid.value=null}return{set(e){t.method.value=e.Diffuse_indirect_effect,t.level.value=e.Diffuse_ambientOcclusionLevel,t.gain.value=e.Diffuse_GI_Strength,t.aoGain.value=e.Diffuse_AO_Strength,t.longRange.value=e.Diffuse_HQ_SSGI,t.smoothing.value=e.Diffuse_LIGHTING_EFFECTS_BLUR_FILTER,t.directional.value=e.Diffuse_SKY_CONTRIBUTION_IN_SSRT,t.countRays.value=e.Diffuse_RAY_COUNT,t.useGrid.value=t.method.value>=3&&e.Diffuse_UseQuarterResDepth,t.useGrid.value?(o??(o=r({format:T})),c??(c=g(I)),t.grid.value=o.texture):_()},select(e,f,x,D){const{w:d,h}=i,{a:O,b:q,t:w}=j(v,D);s.zenith.set(O.top).lerp(p.set(q.top),w),s.rim.set(O.horizon).lerp(p.set(q.horizon),w);const m=f.projectionMatrix.elements;return s.lens.set(m[0],m[5],m[8],m[9]),s.worldFromEye.copy(f.matrixWorld),s.planes.set(f.near,f.far),s.pixels.set(d,h),l.setSize(d,h),n.setSize(Math.ceil(d/2),Math.ceil(h/2)),o&&(o.setSize(Math.ceil(d/4),Math.ceil(h/4)),x.call(i,c,o)),x.call(i,e,l),x.call(i,b,n),z},dispose(){_();for(const e of[l,n,b,z])e.dispose()}}}function Q(i,u){let a;function v(){a==null||a.dispose(),a=null}return{shot:B(u),get active(){return!!a},prepare(r){if(!i.params.enabled||!r.enabled||!r.diffuseActive)return v();a??(a=V(i,u)),a.set(r)},select(r,l,n,p){return(a==null?void 0:a.select(r,l,n,p))??r},dispose:v}}export{Q as diffuseLight,B as diffuseView};
