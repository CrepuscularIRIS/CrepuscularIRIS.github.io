import{c0 as U,au as k,aU as X,aV as Y,q as K,a8 as I,V as $,aH as J,ad as Z,at as ee,aN as te}from"./index-KLsOy6sE.js";import{r as ie}from"./receiverVariants-Cn4CmRew.js";import{d as ae}from"./directionalFootprint-Ep2aUA3I.js";const re=`
uniform vec4 gridQuality; // quality, offset, pixel scale, cells per metre (-1=off, 0=texel)
uniform vec4 gridLocal;   // local light snapping, flicker, surface AO, AO snapping
uniform vec4 gridWorld;   // reach, metres/block, leaf, leaf shortcut
#ifdef GRID_GROUND
uniform sampler2D gridGround;
uniform vec4 gridExtent;
#endif

// Screen-space displacement to the centre of a scaled material texel.
// Reject a nearly singular UV Jacobian at grazing angles.
vec2 latticeOffset(vec2 uv,vec2 size){
  vec2 u=dFdx(uv),v=dFdy(uv);
  float det=u.x*v.y-u.y*v.x;
  if(det*det<=.01*dot(u,u)*dot(v,v))return vec2(0.);
  vec2 delta=(.5-fract(uv*size))/size;
  return vec2(dot(delta,vec2(v.y,-v.x)),dot(delta,vec2(-u.y,u.x)))/det;
}
vec3 latticeCentre(vec3 p,float scale,float bias){
  return (floor(p*scale+bias)+.5)/scale-p;
}
vec3 latticeTexel(vec3 world){
  #ifdef USE_MAP
    vec2 size=vec2(textureSize(map,0))*gridQuality.z;
    vec2 delta=latticeOffset(vMapUv,size);
    return clamp(dFdx(world)*delta.x+dFdy(world)*delta.y,-1.,1.);
  #else
    return latticeCentre(world,16.*gridQuality.z,.001);
  #endif
}
#ifdef GRID_GROUND
float latticeOcclusion(vec3 world){
  vec2 uv=(world.xz-gridExtent.xy)*gridExtent.zw;
  float height=1.-smoothstep(.05,1.5,abs(world.y));
  float terrain=texture2D(gridGround,clamp(uv,0.,1.)).r;
  vec2 edge=min(uv,1.-uv);
  float contact=1.-height*terrain*smoothstep(0.,.035,min(edge.x,edge.y));
  return pow(min(1.,contact+.08),1.5*gridLocal.z);
}
#endif
`,ne=`
#if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
vec2 latticeTap(float phase,float count){
  float angle=3.1415*fract(phase*2.427);
  return vec2(cos(angle),sin(angle))*(1.4*phase/count);
}
float latticeSample(sampler2D tex,vec2 size,vec3 p){
  #ifdef GRID_SOL
    float z=unpackRGBAToDepth(texture2D(tex,p.xy));
    return clamp((z-p.z)*65536.,0.,1.);
  #else
    vec2 plane=p.xy*size-.5,f=fract(plane);
    vec2 base=(floor(plane)+.5)/size;
    vec2 dx=vec2(1./size.x,0.),dy=vec2(0.,1./size.y);
    return mix(mix(texture2DCompare(tex,base,p.z),texture2DCompare(tex,base+dx,p.z),f.x),
      mix(texture2DCompare(tex,base+dy,p.z),texture2DCompare(tex,base+dx+dy,p.z),f.x),f.y);
  #endif
}
float latticeFilter(sampler2D tex,vec2 size,vec3 p,float metres){
  float quality=gridQuality.x;
  float radius=gridQuality.y;
  float sum=0.;
  if(quality<2.){
    vec3 d=vec3(radius,0.,0.);
    sum=latticeSample(tex,size,p+d)+latticeSample(tex,size,p-d)
       +latticeSample(tex,size,p+d.yxz)+latticeSample(tex,size,p-d.yxz);
    if(quality<1.)return sum*.25;
    return (sum+latticeSample(tex,size,p))*.2;
  }
  float pairs=exp2(quality-1.);
  #ifndef GRID_SOL
    if(gridWorld.z>.5&&metres<10.)pairs*=2.;
    radius*=1.3875;
  #endif
  float seed=fract(52.9829189*fract(dot(floor(p.xy*size),vec2(.06711056,.00583715))));
  for(int i=0;i<32;i++){
    if(float(i)>=pairs)break;
    float phase=float(i)+seed;
    vec3 d=vec3(latticeTap(phase,pairs)*radius,0.);
    vec3 centre=p;
    centre.z-=gridWorld.z*.12*radius*phase/pairs;
    sum+=latticeSample(tex,size,centre+d)+latticeSample(tex,size,centre-d);
  }
  return sum/(2.*pairs);
}
float latticeVisibility(sampler2D tex,vec2 size,float strength,float bias,vec4 coord,vec3 offset,vec3 eyeDelta,float sky){
  float metres=length(eyeDelta);
  if(gridQuality.x<0.)return 1.;
  vec3 p=(coord.xyz+offset)/coord.w;
  p.z+=bias;
  if(any(lessThan(p,vec3(0.)))||any(greaterThan(p,vec3(1.))))return 1.;
  float blocks=metres/gridWorld.y;
  #ifdef GRID_SOL
    float distanceMax=max(max(abs(eyeDelta.x),abs(eyeDelta.y)),abs(eyeDelta.z));
    float fade=1.-pow(clamp(distanceMax/(gridWorld.x*gridWorld.y),0.,1.),6.);
  #else
    float fade=clamp((gridWorld.x*(11./12.)-blocks)/16.,0.,1.);
  #endif
  if(fade<=0.)return 1.;
  if(gridWorld.w>.5&&sky<=.95)return 1.-strength*fade;
  float vis=latticeFilter(tex,size,p,metres);
  if(gridWorld.w>.5)vis*=sqrt(clamp((sky-.95)*20.,0.,1.));
  return mix(1.,vis,strength*fade);
}
#endif
`,oe=`
vec3 gridPoint=cameraPosition-vViewPosition*mat3(viewMatrix);
vec3 gridTexel=latticeTexel(gridPoint);
vec3 gridLamp=-vViewPosition+mat3(viewMatrix)*gridTexel*gridLocal.x;
vec3 gridShift=vec3(0.);
float gridSky=1.;
#ifdef GRID_GROUND
  if(gridWorld.w>.5)gridSky=latticeOcclusion(gridPoint)*(.94+.06*abs((normal*mat3(viewMatrix)).y));
#endif
if(gridQuality.w>=0.){
  #ifdef GRID_SOL
    gridShift=latticeCentre(gridPoint,gridQuality.w,.01);
  #else
    gridShift=gridQuality.w==0.?gridTexel:latticeCentre(gridPoint,gridQuality.w,.001);
  #endif
}
`,ce=`
#ifdef GRID_GROUND
  if(gridLocal.z>0.){
    float contact=latticeOcclusion(gridPoint+gridTexel*gridLocal.w);
    reflectedLight.indirectDiffuse*=contact;
    reflectedLight.indirectSpecular*=contact;
  }
#endif
`,le=U.lights_fragment_begin.replace("pointLight, geometryPosition, directLight );",`pointLight, gridLamp, directLight );
 directLight.color*=gridLocal.y;`).replace("spotLight, geometryPosition, directLight );",`spotLight, gridLamp, directLight );
 directLight.color*=gridLocal.y;`).replace("getShadow( directionalShadowMap","latticeVisibility( directionalShadowMap").replace("directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] )","vDirectionalShadowCoord[ i ],mat3(directionalShadowMatrix[ i ])*gridShift,gridPoint-cameraPosition,gridSky )"),se=U.lights_fragment_maps.replace("vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );",`
    vec2 gridLMSize=vec2(textureSize(lightMap,0))*gridQuality.z;
    vec2 gridLMUV=mix(vLightMapUv,(floor(vLightMapUv*gridLMSize)+.5)/gridLMSize,gridLocal.x);
    vec4 lightMapTexel=texture2D(lightMap,gridLMUV)*gridLocal.y;`),de=U.aomap_fragment.replace("float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;",`
  vec2 gridAOSize=vec2(textureSize(aoMap,0))*gridQuality.z;
  vec2 gridAOUV=mix(vAoMapUv,(floor(vAoMapUv*gridAOSize)+.5)/gridAOSize,gridLocal.w);
  float gridRaw=texture2D(aoMap,gridAOUV).r;
  float ambientOcclusion=gridLocal.z<=0.?1.:pow(clamp(1.+(gridRaw-1.)*aoMapIntensity,0.,1.),gridLocal.z);`);function fe(e,t,c){Object.assign(e.uniforms,t);const i=c?"#define GRID_SOL":"#define GRID_GROUND";e.fragmentShader=e.fragmentShader.replace("#include <shadowmap_pars_fragment>",`#include <shadowmap_pars_fragment>
${i}
${re}
${ne}`).replace("#include <lights_fragment_begin>",oe+le).replace("#include <lights_fragment_maps>",se).replace("#include <aomap_fragment>",c?"#include <aomap_fragment>":de+ce)}const ue={EP:[-26,-53,64,64],CU:[-16,-26,32,32],CR:[-22,-30,44,44]};function pe(e,t){const[c,i,a,u]=ue[t],r=512,f=new Uint8Array(r*r),l=new k,s=o=>Math.max(0,Math.min(r,Math.floor(r*(o-c)/a))),n=o=>Math.max(0,Math.min(r,Math.floor(r*(o-i)/u)));e.traverse(o=>{var w;if(!o.isMesh||!o.castShadow||o.isSkinnedMesh||((w=o.parent)==null?void 0:w.name)!=="baked-static")return;o.isInstancedMesh?(o.boundingBox||o.computeBoundingBox(),l.copy(o.boundingBox)):(o.geometry.boundingBox||o.geometry.computeBoundingBox(),l.copy(o.geometry.boundingBox)),l.applyMatrix4(o.matrixWorld);const{min:p,max:g}=l,_=g.y-p.y;if(p.y>.42||g.y<.16||_<.22||(g.x-p.x)*(g.z-p.z)>40)return;const y=Math.min(.95,.22+.28*_),z=Math.min(104,50+32*_)*Math.max(.3,1-p.y);for(let S=n(p.z-y);S<n(g.z+y);S++){const O=i+(S+.5)*u/r,M=Math.max(p.z-O,0,O-g.z);for(let L=s(p.x-y);L<s(g.x+y);L++){const A=c+(L+.5)*a/r,T=Math.max(p.x-A,0,A-g.x),b=Math.max(0,1-Math.sqrt(T*T+M*M)/y),E=S*r+L;f[E]=Math.max(f[E],Math.min(128,z*b*b))}}});const v=new X(f,r,r,Y);return v.minFilter=v.magFilter=K,v.needsUpdate=!0,{map:v,extent:new I(c,i,1/a,1/u)}}function ge(e,t){return e<2?t<3?2048:1024:e===5||t<3?4096:2048}function me(e,t){var c;for(let i=t;i;i=i.parent){const a=i.name;if(a.startsWith("npc:")||a==="gondola"||a==="cart"||a==="crane-arm"||a==="overpassTrain")return 1;if(e==="CU"&&["street-toolbox","street-aircon","street-utility","street-shelves"].includes(a)||a==="shoe"||a==="shack-door"||a==="truck-console"||a==="lidded-bin"||a==="painted_wooden_bench")return 2;if(e==="EP"&&((c=i.parent)==null?void 0:c.name)==="coastal planting")return 3}return 0}function xe(){const e=new J(new Z(1,12,8),new ee({transparent:!0,depthWrite:!1,colorWrite:!1}),6);e.name="walker shadow",e.castShadow=!0,e.raycast=()=>{};const t=new te;return[[0,1.59,.13,.16,.14],[0,1.13,.225,.39,.145],[-.247,1.08,.072,.36,.075],[.247,1.08,.072,.36,.075],[-.115,.455,.094,.477,.105],[.115,.455,.094,.477,.105]].forEach(([i,a,u,r,f],l)=>{t.position.set(i,a,0),t.scale.set(u,r,f),t.updateMatrix(),e.setMatrixAt(l,t.matrix)}),e}const he=[0,3e-4,5e-4,75e-5,98e-5];function ve(e,t,c){const i=t?e.Lattice_REALTIME_SHADOWS?2:-1:e.Lattice_SHADOW_QUALITY,a=t?e.Lattice_shadowMapResolution:ge(i,e.Lattice_SHADOW_SMOOTHING),u=e.Lattice_PIXEL_SCALE??1,r=2**(u<0?-u:1-u),f=t?e.Lattice_SHADOW_PIXEL||-1:e.Lattice_PIXELATED_SHADOWS?e.Lattice_PIXELATED_SHADOWS_MODE??0:-1,l=t?.001:he[i===0?4:e.Lattice_SHADOW_SMOOTHING]*(f<0?1:.75),s=c*.06*256,n=1-((e.Lattice_BLOCKLIGHT_FLICKERING??0)*.1)**2*(1-Math.min(1,1.7*Math.max(.42+.35*Math.sin(s),.37+.31*Math.sin(1.71*s))));return{q:i,size:a,texels:r,cell:f,radius:l,flicker:t?1:n}}function _e(e,t,c,i,a,u){const r=t==="SOL";let f,l=!1,s,n,v="";if(e.traverse(m=>{m.isDirectionalLight&&m.castShadow&&(f=m)}),!f)return null;const o=ae(f,a,()=>i.invalidate(2)),p=f.shadow.camera.right/192,g=new I,_=new I,y=new I,z={value:null};function w(){return{uniforms:{gridQuality:{value:g},gridLocal:{value:_},gridWorld:{value:new I},gridGround:z,gridExtent:{value:y}}}}const S=w(),O=w(),M=ie(e,"lattice-"+t,m=>{var D;return((D=m.parent)==null?void 0:D.name)==="coastal planting"},(m,D)=>fe(m,D,r),S,O),L=[],A=new $,T=new k;function b(){M.clear(),s==null||s.map.dispose(),s=null,z.value=null,n&&(n.removeFromParent(),n.material.dispose(),n.geometry.dispose(),n.dispose(),n=null),o(null),i.invalidate(2),l=!1,v=""}function E(m,D){const d=c();if(!d.enabled||!d.latticeActive){l&&b();return}l=!0;const{q:W,size:N,texels:V,cell:Q,radius:B,flicker:q}=ve(d,r,D),R=d.Lattice_shadowDistance;o(W<0?null:{size:N,scale:R/192}),!r&&!s&&(s=pe(e,t),z.value=s.map,y.copy(s.extent)),g.set(W,B,V,Q),_.set(+!!d.Lattice_PIXELATED_BLOCKLIGHT,q,(d.Lattice_VANILLAAO_I??100)*.01,+!!d.Lattice_PIXELATED_AO),S.uniforms.gridWorld.value.set(R,p,0,0),O.uniforms.gridWorld.value.set(R,p,r?0:1,+(d.Lattice_LEAF_SHADOW_OPTIMISATION_DEFINE===1));const j=r?d.Lattice_SHADOW_ENTITIES?1:-1:d.Lattice_ENTITY_SHADOW,C=(d.Lattice_entityShadowDistanceMul??d.Lattice_ENTITY_SHADOW_DISTANCE??.125)*R,h=W>=0&&d.Lattice_PLAYER_SHADOW===1?u.pose():null;let G="";if(W>=0&&e.traverse(x=>{if(!x.isMesh||!x.castShadow)return;const P=me(t,x);if(P){if(P===3){if(!d.Lattice_DISCARD_FOLIAGE_SHADOW)return}else if(j>=P&&(T.setFromObject(x).getCenter(A),A.distanceToSquared(m.position)<=C*C))return;G+=x.id+",",L.push(x),x.castShadow=!1}}),h){n??(n=xe());const x=u.eye;n.scale.y=x/1.6,n.position.set(h.x,h.y-x,h.z),n.rotation.y=h.yaw,e.add(n),n.updateMatrixWorld(!0),G+="@"+[h.x,h.y,h.z,h.yaw,x].join(",")}G!==v&&i.invalidate(2),v=G}function F(){l&&M.begin()}function H(){M.end();for(const m of L)m.castShadow=!0;L.length=0,n==null||n.removeFromParent()}return{prepare:E,begin:F,end:H,dispose(){H(),l&&b()}}}export{ve as gridSettings,_e as lattice,me as latticeCaster,ge as latticeMap,xe as walker};
