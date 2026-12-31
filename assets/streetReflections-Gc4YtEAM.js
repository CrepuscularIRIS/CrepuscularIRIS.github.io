import{V as F,H as oe,w as Q,cT as ne,v as le,a$ as re,b8 as ve,au as se,D as me,I as fe,O as de,R as ue,av as J,as as pe,ei as ie,b4 as he}from"./index-B_hssQgy.js";import{r as ye}from"./planarWaterReflection-n_MV9PSs.js";import{t as ge}from"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const E=[192,112,256],j=[1,E[0],E[0]*E[1]],te=f=>Math.round(255*Math.sqrt(Math.min(1,Math.max(0,f)*.25)));function xe(f,M){const r=new F(M?-29:-24,-.25,-46),c=new Uint8Array(E[2]*j[2]*4),C=[new F,new F,new F],l=new F,a=new F,e=new oe,m=new Q,s=new Q,o=new Q;let v,u,p,g,H=0;function O(t){c[t+3]>g||(c[t+3]||H++,c[t]=v,c[t+1]=u,c[t+2]=p,c[t+3]=g)}function W(t,n,b){l.subVectors(n,t).cross(a.subVectors(b,t));const T=Math.abs(l.x),L=Math.abs(l.y),_=Math.abs(l.z),x=T>L&&T>_?0:L>_?1:2,y=(x+1)%3,i=(x+2)%3,d=t.getComponent(y),z=t.getComponent(i),S=t.getComponent(x),D=n.getComponent(y),I=n.getComponent(i),k=n.getComponent(x),A=b.getComponent(y),U=b.getComponent(i),B=b.getComponent(x),K=Math.max(0,Math.floor(Math.min(d,D,A))),G=Math.min(E[y]-1,Math.floor(Math.max(d,D,A))),Y=Math.max(0,Math.floor(Math.min(z,I,U))),X=Math.min(E[i]-1,Math.floor(Math.max(z,I,U)));if(G<K||X<Y||Math.max(S,k,B)<0||Math.min(S,k,B)>=E[x])return;const V=l.getComponent(x);if(Math.abs(V)<1e-7)return;let w=!1;for(let P=Y;P<=X;P++)for(let N=K;N<=G;N++){const q=N+.5-d,ae=P+.5-z,$=(q*(U-z)-ae*(A-d))/V,Z=(ae*(D-d)-q*(I-z))/V;if($<0||Z<0||$+Z>1)continue;const ee=Math.floor(S+(k-S)*$+(B-S)*Z);ee<0||ee>=E[x]||(O((N*j[y]+P*j[i]+ee*j[x])*4),w=!0)}if(!w){const P=Math.floor((d+D+A)/3),N=Math.floor((z+I+U)/3),q=Math.floor((S+k+B)/3);P>=0&&P<E[y]&&N>=0&&N<E[i]&&q>=0&&q<E[x]&&O((P*j[y]+N*j[i]+q*j[x])*4)}}f.updateMatrixWorld(),f.traverseVisible(t=>{const n=t.material;if(!t.isMesh||t.isSkinnedMesh||n!=null&&n.transparent||!(n!=null&&n.color)||!n.visible||n.isMeshToonMaterial)return;for(let y=t;y;y=y.parent)if(/traffic|pedestrian|passing|vehicle|npc-/i.test(y.name))return;const{index:b,attributes:{position:T,color:L}}=t.geometry,_=(b==null?void 0:b.count)??T.count,x=n.emissive&&n.emissiveIntensity>0&&n.emissive.r+n.emissive.g+n.emissive.b>0;for(let y=0;y<(t.isInstancedMesh?t.count:1);y++){e.copy(t.matrixWorld),m.copy(n.color),t.isInstancedMesh&&(t.getMatrixAt(y,e),e.premultiply(t.matrixWorld),t.instanceColor&&(t.getColorAt(y,o),m.multiply(o)));for(let i=0;i+2<_;i+=3){s.copy(m),L&&n.vertexColors&&s.multiply(o.fromBufferAttribute(L,b?b.getX(i):i)),g=96,n.isMeshBasicMaterial&&(g=200),x&&(s.add(o.copy(n.emissive).multiplyScalar(n.emissiveIntensity)),g=255),v=te(s.r),u=te(s.g),p=te(s.b);for(let d=0;d<3;d++)C[d].fromBufferAttribute(T,b?b.getX(i+d):i+d).applyMatrix4(e).sub(r).multiplyScalar(4);W(C[0],C[1],C[2])}}});const h=new ne(c,...E);return h.format=le,h.minFilter=h.magFilter=re,h.needsUpdate=!0,{texture:h,origin:r,count:H}}const we=`
varying vec3 worldNormal;
void main(){
  vec4 p=vec4(position,1.);
  vec3 n=normal;
  #ifdef USE_INSTANCING
    p=instanceMatrix*p;
    mat3 m=mat3(instanceMatrix);
    n=m*(n/max(vec3(.00001),vec3(dot(m[0],m[0]),dot(m[1],m[1]),dot(m[2],m[2]))));
  #endif
  worldNormal=(normalMatrix*n)*mat3(viewMatrix);
  gl_Position=projectionMatrix*modelViewMatrix*p;
}
`,Me=`
varying vec3 worldNormal;
uniform vec3 finish;
void main(){
  vec3 n=worldNormal*(gl_FrontFacing?1.:-1.);
  float len=dot(abs(n),vec3(1.));
  if(len<.00001)discard;
  n/=len;
  vec2 oct=n.z>=0.?n.xy:(1.-abs(n.yx))*mix(vec2(-1.),vec2(1.),step(vec2(0.),n.xy));
  float tag=floor(15.*finish.x+.5)+16.*floor(14.*finish.y+.5);
  if(finish.z>0.)tag=240.+floor(15.*finish.z+.5);
  gl_FragColor=vec4(oct*.5+.5,tag/255.,1./(1.+.1/gl_FragCoord.w));
}
`;function be(f){const M=new ve,r=new Map,c=[],C=new Q;function l(a){const e=a.material,m=a.geometry;if(!a.isMesh||a.isSkinnedMesh||!(e!=null&&e.color)||!m.attributes.normal||e.isMeshToonMaterial||e.transparent&&(e.map||e.opacity>.5||e.color.b<=e.color.r||e.opacity<=0))return;if(!r.has(e)){const v=new F(e.roughness??1,e.metalness??0,e.transparent?e.opacity:0);r.set(e,new se({vertexShader:we,fragmentShader:Me,side:e.transparent?me:e.side,uniforms:{finish:{value:v}}}))}const s=r.get(e),o=a.isInstancedMesh?new fe(m,s,0):new de(m,s);a.isInstancedMesh&&(o.instanceMatrix=a.instanceMatrix),o.matrixAutoUpdate=!1,o.layers.mask=a.layers.mask,M.add(o),c.push([o,a])}return f.traverseVisible(l),{draw(a,e,m){for(const[v,u]of c){v.visible=u.visible&&u.material.visible&&!!u.parent;for(let g=u.parent;v.visible&&g;g=g.parent)v.visible=g.visible;if(!v.visible)continue;v.matrix.copy(u.matrixWorld),v.matrixWorldNeedsUpdate=!0,u.isInstancedMesh&&(v.count=u.count,v.frustumCulled=!1),v.material.uniforms.finish.value.set(u.material.roughness??1,u.material.metalness??0,u.material.transparent?u.material.opacity:0)}const s=a.getRenderTarget(),o=a.getClearAlpha();a.getClearColor(C);try{a.setRenderTarget(m),a.setClearColor(0,0),a.clear(),a.render(M,e)}finally{a.setClearColor(C,o),a.setRenderTarget(s)}},dispose(){for(const a of r.values())a.dispose();M.clear(),c.length=0,r.clear()}}}const ce=`
uniform sampler2D finishes;
uniform vec4 rayModel,rayPolish,rayOptics,rayFilter;
vec3 paneNormal(vec2 xy){
  vec2 p=xy*2.-1.;
  vec3 n=vec3(p,1.-dot(abs(p),vec2(1.)));
  if(n.z<0.)n.xy=(1.-abs(p.yx))*mix(vec2(-1.),vec2(1.),step(vec2(0.),p));
  return normalize(n);
}
float paneDepth(float a){return 10./max(.0001,a)-10.;}
float grain(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
`,Ce=`
uniform highp sampler3D fabric;
uniform vec3 gridMin,skyLow,skyHigh,sunRay,discTint;
uniform sampler2D reflectedSky,oldRays,oldFinishes;
uniform vec3 priorEye;
uniform mat4 previousClip;
uniform vec4 timeFilter;

vec3 sky(vec3 d,bool pane){
  if(rayOptics.x>1.5||(pane&&rayOptics.x>.5)){
    float a=(dot(d.xz,d.xz)<.000001?0.:atan(d.z,d.x))/6.2831853+.5;
    return textureLod(reflectedSky,vec2(a,asin(clamp(d.y,0.,1.))*.63662),0.).rgb;
  }
  return mix(skyLow,skyHigh,1.-exp(-3.4*max(d.y,0.)));
}
vec3 blocks(vec3 origin,vec3 d,vec3 background,inout float reach){
  vec3 start=(origin-gridMin)*4.;
  vec3 dir=mix(vec3(-1.),vec3(1.),step(vec3(0.),d));
  vec3 delta=1./max(abs(d),vec3(.000001));
  ivec3 cell=ivec3(floor(start)),size=textureSize(fabric,0);
  vec3 side=(.5+dir*(.5-fract(start)))*delta;
  for(int i=0;i<192;i++){
    vec3 axis=step(side,side.yzx)*step(side,side.zxy);
    float t=min(side.x,min(side.y,side.z))*.25;
    side+=delta*axis;
    cell+=ivec3(dir*axis);
    if(any(lessThan(cell,ivec3(0)))||any(greaterThanEqual(cell,size))||t>reach)break;
    vec4 data=texelFetch(fabric,cell,0);
    if(data.a<.01)continue;
    vec3 albedo=4.*data.rgb*data.rgb;
    vec3 lit=vec3(.05)+skyLow*.67+discTint*.32*max(0.,dot(-axis*dir,sunRay));
    vec3 hit=origin+d*t;
    for(int j=0;j<6;j++){
      if(j>=uCount)break;
      vec3 offset=hit-uSources[j].xyz;
      lit+=uLuminance[j]*3./(1.+dot(offset,offset));
    }
    reach=t;
    return mix(albedo*(data.a>.7?vec3(1.):min(lit,vec3(3.))),background,smoothstep(23.,53.,t)*.55);
  }
  return background;
}
void oval(vec3 p,vec3 d,vec3 centre,vec3 radius,vec3 paint,inout float reach,inout vec3 colour){
  vec3 o=(p-centre)/radius,v=d/radius;
  float a=dot(v,v),b=dot(o,v),h=b*b-a*(dot(o,o)-1.);
  if(h<=0.)return;
  float t=(-b-sqrt(h))/a;
  if(t<=0.||t>=reach)return;
  reach=t;
  vec3 n=normalize((o+t*v)/radius);
  colour=paint*(.38+.7*max(0.,n.y)+.32*abs(n.x))+.11*pow(1.-abs(dot(d,n)),3.);
}
// The walk camera has no player mesh. Reflect a visitor standing below it
// without introducing a second actor, collider, or visible first-person body.
void visitor(vec3 origin,vec3 d,inout float reach,inout vec3 colour){
  vec3 right=normalize(vec3(uCamRot[0].x,0.,uCamRot[0].z));
  mat3 local=mat3(right,vec3(0.,1.,0.),cross(right,vec3(0.,1.,0.)));
  vec3 p=(origin-vec3(uCamPos.x,0.,uCamPos.z))*local;
  vec3 v=d*local;
  if(length(p.xz+v.xz*clamp(-dot(p.xz,v.xz)/max(.0001,dot(v.xz,v.xz)),0.,reach))>.5)return;
  vec3 coat=vec3(.035,.071,.113);
  oval(p,v,vec3(0.,1.04,0.),vec3(.249,.51,.17),coat,reach,colour);
  oval(p,v,vec3(0.,1.584,0.),vec3(.136,.18,.148),vec3(.095,.072,.062),reach,colour);
  oval(p,v,vec3(0.,1.435,0.),vec3(.197,.079,.196),vec3(.73,.112,.025),reach,colour);
  for(int i=-1;i<=1;i+=2){
    float s=float(i);
    oval(p,v,vec3(.252*s,1.073,0.),vec3(.079,.363,.093),coat,reach,colour);
    oval(p,v,vec3(.121*s,.42,.052*s),vec3(.097,.426,.103),coat*.5,reach,colour);
    oval(p,v,vec3(.121*s,.075,.052*s-.06),vec3(.091,.08,.155),coat*.3,reach,colour);
  }
}

vec3 reproject(vec3 colour,vec3 hit,vec3 point,vec3 n,float smoothness){
  if(timeFilter.x<.5)return colour;
  vec4 old=previousClip*vec4(hit,1.);
  vec2 uv=.5+.5*old.xy/max(.001,old.w);
  if(old.w<.01||any(greaterThan(abs(uv-.5),vec2(.499))))return colour;
  vec4 last=textureLod(oldFinishes,uv,0.);
  float normalError=distance(n,paneNormal(last.xy));
  float depthError=abs(paneDepth(last.a)-(previousClip*vec4(point,1.)).w);
  if(normalError>.24||depthError>1.5)return colour;
  vec2 dim=vec2(textureSize(oldRays,0)),p=uv*dim-.5;
  vec2 rounded=(floor(p)+smoothstep(vec2(0.),vec2(1.),fract(p))+.5)/dim;
  vec4 past=textureLod(oldRays,rounded,0.);
  float shift=length((uv-vUv)*dim);
  float confidence=exp(-.03*shift-min(.75,10.*sqrt(distance(uCamPos,priorEye)))-.003*timeFilter.z-12.*normalError-depthError);
  float rate=.035+.075*rayFilter.y+(.09+.05*rayFilter.y)*pow(smoothness,8.);
  return mix(past.rgb,colour,min(1.,rate/max(.0001,confidence)));
}

void main(){
  vec4 face=textureLod(finishes,vUv,0.);
  if(face.a<.14){gl_FragColor=vec4(0.);return;}
  float z=paneDepth(face.a);
  vec3 view=cameraPoint(vUv,1./max(.001,z)),world=uCamPos+uCamRot*view;
  vec3 n=paneNormal(face.xy),eye=normalize(world-uCamPos);
  if(dot(n,eye)>0.)n=-n;
  float tag=floor(face.b*255.+.5);
  bool glass=tag>=240.;
  float rough=glass?.065:mod(tag,16.)/15.,metal=glass?.05:floor(tag/16.)/14.;
  vec3 base=textureLod(tColor,vUv,0.).rgb;
  bool windowPane=glass||(rough<.22&&abs(n.y)<.15&&base.b>base.r);
  float wetGain=1.;
  float opacity=glass?(tag-240.)/15.:1.;
  if(n.y>.94&&abs(world.y)<.26){
    vec2 st=world.xz;
    float film=asphalt(st*vec2(3.,1.4))*.6+asphalt(st*11.)*.4;
    float wet=smoothstep(.27,.74,film);
    wetGain=mix(.23,.86,wet);
    rough=min(rough,mix(.66,.084,wet));
    n=normalize(n+vec3(film-.5,0.,asphalt(st*4.7)-.5)*mix(.046,.012,wet));
  }
  if(rayModel.x==2.){rough=sqrt(rough);metal=step(.5,metal);}
  if(rayModel.x==3.){
    rough=1.-sqrt(max(0.,1.-rough));
    if(rayOptics.z>.5)metal=smoothstep(.2,.68,metal);
  }
  if(rayOptics.y>.5){rough=0.;wetGain=1.;}
  float s=clamp(1.-rough*rayPolish.x,0.,1.);
  float mirror=rayPolish.y<=1.?(1.-rough)*rayPolish.y:mix(1.-rough,1.,rayPolish.y-1.);
  float f=clamp(1.+dot(n,eye),0.,1.);
  float distanceGain=windowPane&&rayOptics.w>.5?smoothstep(0.,48.,length(view)):0.;
  f=min(1.,f+.25*distanceGain);
  opacity=min(1.,opacity+.75*distanceGain);
  float bias=.7*(1.-mirror)*(1.-metal);
  f=rayModel.z>.5?mix(f*.7+.3,f,metal):max(0.,(f-bias)/(1.-bias));
  vec3 tint=mix(vec3(.04),clamp(base,0.,1.),metal);
  vec3 fresnel=rayOptics.z>1.5?tint+(1.-tint)*pow(f,5.):vec3(mix(f*f,f*.75+.25,metal));
  float random=fract(grain(gl_FragCoord.xy)+timeFilter.y*.618034);
  vec3 gain=max(vec3(0.),fresnel*sqrt(mirror)-.01*random);
  gain*=gain*wetGain*(windowPane?mix(.39,1.,opacity)*smoothstep(.3,1.8,length(view)):1.);
  // Shop windows are layered coated glass. Keep a return at normal
  // incidence, where the squared grazing lobe alone would erase the visitor.
  if(windowPane&&rayModel.y>1.5&&rayModel.x>.5){
    float coat=mix(.14,.29,opacity)*smoothstep(.28,1.2,length(view));
    gain+=coat*mirror*(1.-gain);
  }
  float spread=.3*(1.-s)*(1.-s)*rayPolish.z;
  vec3 noise=fract(vec3(random,grain(gl_FragCoord.yx+21.)+timeFilter.y*.4142,grain(gl_FragCoord.xy+12.)+timeFilter.y*.755))- .5;
  vec3 d=reflect(eye,normalize(n+spread*noise));
  vec3 light=step(.5,rayModel.y)*discTint*pow(max(0.,dot(d,sunRay)),mix(30.,960.,s))*s;
  if(rayModel.y>1.5&&rayModel.x>.5){
    float reach=56.;
    vec3 env=sky(d,windowPane),start=world+n*.18;
    if(rayModel.z>.5)env=blocks(start,d,env,reach);
    if(rayModel.w>.5){
      vec4 screen=visibleRay(view+(n*uCamRot)*(.048+.002*z),d*uCamRot);
      if(screen.a>0.&&screen.a<reach+.6){
        float w=border(screenPoint(view+(d*uCamRot)*screen.a));
        env=mix(env,screen.rgb,w);
        reach=mix(reach,screen.a,w);
      }
    }
    if(rayPolish.w>.5)visitor(start,d,reach,env);
    light+=env;
    light=reproject(light*gain,world+eye*reach,world,n,s);
    gain=vec3(1.);
  }
  gl_FragColor=vec4(max(vec3(0.),light)*gain,s);
}
`,Re=`
uniform sampler2D lightRays;
vec3 resolveRay(vec3 base){
  vec4 ray=textureLod(lightRays,vUv,0.);
  vec3 sum=ray.rgb;
  if(rayFilter.x>.0){
    vec4 face=textureLod(finishes,vUv,0.);
    if(face.a<.14)return base;
    vec3 n=paneNormal(face.xy);
    float z=paneDepth(face.a),j=grain(gl_FragCoord.xy);
    vec3 dir=normalize(uCamRot*cameraPoint(vUv,1.));
    float f=max(0.,1.-abs(dot(n,dir)));
    vec2 span=(3.+6.*j)*(1.-.75*pow(ray.a,8.))*rayFilter.x/vec2(textureSize(lightRays,0));
    float weight=1.;
    for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
      if(x==0&&y==0)continue;
      vec2 tap=vec2(float(x),float(y));
      vec2 uv=vUv+span*tap;
      vec4 other=textureLod(finishes,uv,0.);
      if((rayFilter.z<.5&&abs(paneDepth(other.a)-z)>2.+35.*pow(f,4.))||distance(n,paneNormal(other.xy))>.1+.075*j)continue;
      float w=exp(-dot(tap,tap)/12.5);
      sum+=textureLod(lightRays,uv,0.).rgb*w;
      weight+=w;
    }
    sum/=weight;
  }
  return base+mix(sum,max(vec3(0.),sum-base),.7);
}
`;function Ee(){return`uniform sampler2D tColor,tND;
    uniform vec3 uCamPos;
    uniform mat3 uCamRot;
    uniform vec2 uTexel;
    uniform vec4 uProj;
    varying vec2 vUv;
  `+ce+ge(!0)+Ce}function Se(f){const M="if(gloss>.004) light+=gloss*traceLight(p+n*(.045-.002*p.z),ray);";if(!f.includes(M))throw Error("Missing street response");return f.replace("vec3 streetLight(",ce+Re+`
vec3 streetLight(`).replace(M,"base=resolveRay(base);")}function Fe(f){const M="Specular_"+ie[f.specularProfile]+"_",r=o=>f[M+o],c=r("RP_MODE"),C=r("BLOCK_REFLECT_QUALITY"),l=C===3&&c>0,a=l&&r("WORLD_SPACE_REFLECTIONS")===1,e=l&&c===3&&r("BETTER_LABPBR"),m=r("SKY_EFFECT_REFLECTION_DEFINE"),s=l?m<0?1:m:0;return{world:a,sky:s,advanced:l,scale:l?r("REFLECTION_RES"):1,rayModel:[c,C,+a,+(!a||r("WORLD_SPACE_REF_MODE")===2)],rayOptics:[s,+(l&&c===1&&!!r("REFLECTIVE_WORLD")),e?1+Number(r("BETTER_LABPBR_REFLECTIONS")):0,+(l&&c===1&&r("MORE_REFLECTIVE_DISTANT_GLASS"))],rayPolish:[l?r("REFLECTION_ROUGHNESS_MULT")??1:1,l?r("REFLECTION_MIRRORNESS")??1:1,l?r("ROUGHNESS_INTENSITY")??1:0,+(a&&r("WORLD_SPACE_PLAYER_REF")===1)],rayFilter:[l?(r("BLURRED_REFLECTIONS_I")??5)*.1:0,r("REFLECTION_RESPONSIVENESS")??0,+(he(f,ie[f.specularProfile])<4),0]}}const ze=`
  varying vec2 vUv;
  vec3 reflectedDir(){
    float angle=(vUv.x-.5)*6.2831853,pitch=vUv.y*1.57079633;
    return vec3(cos(angle)*cos(pitch),sin(pitch),sin(angle)*cos(pitch));
  }
`,R=f=>({value:f});function Te(f,M,r,c,C,l){const{frameBufferType:a}=ye(f,"low"),e=(i=!1)=>new pe(1,1,{type:a,depthBuffer:i,...i?{minFilter:re,magFilter:re}:{}}),m=[e(),e()],s=[e(!0),e(!0)],o=e();o.texture.wrapS=ue;const v=new ne(new Uint8Array(4),1,1,1);v.needsUpdate=!0;const u=be(M),p={finishes:R(null),oldFinishes:R(null),oldRays:R(null),lightRays:R(null),priorEye:R(new F),previousClip:R(new oe),timeFilter:R(new J),reflectedSky:R(o.texture),skyLow:r.uniforms.uAirRim,skyHigh:r.uniforms.uAirTop,discTint:r.uniforms.uLitCloud,sunRay:r.uniforms.uKey,gridMin:R(new F),fabric:R(v),rayModel:R(new J),rayPolish:R(new J),rayOptics:R(new J),rayFilter:R(new J)},g=(i,d,z,S)=>new se({name:S,vertexShader:i.vertexShader,fragmentShader:d,uniforms:z,depthWrite:!1,depthTest:!1}),H=g(l,Ee(),{...l.uniforms,...p},"Street rays"),O=new Map,W=new Map;let h,t=0,n=0,b,T,L;const _=new F,x=new F;function y(i,d,z,S,D,I){const k=Fe(z),{scale:A,world:U,sky:B,advanced:K}=k,G=Math.max(1,Math.round(c.rtColor.width*A)),Y=Math.max(1,Math.round(c.rtColor.height*A)),X=JSON.stringify(k);d.getWorldDirection(_);const V=_.distanceTo(x);(D||!K||b!==X||i!==L||Math.abs(T-S)>1||V>.24||d.position.distanceTo(p.priorEye.value)>1||m[t].width!==G||m[t].height!==Y)&&(n=0);for(const w of["rayModel","rayPolish","rayOptics","rayFilter"])p[w].value.fromArray(k[w]);if(U&&!h&&(h=xe(M,C)),!U&&h&&(h.texture.dispose(),h=null),p.fabric.value=(h==null?void 0:h.texture)??v,h&&p.gridMin.value.copy(h.origin),B){const w=r.fragmentShader;if(!W.has(w)){if(!w.includes("normalize(vDir)"))throw Error("Missing street sky direction");W.set(w,g(i,w.replace("varying vec3 vDir;",ze).replaceAll("normalize(vDir)","reflectedDir()"),r.uniforms,"Reflected skyline"))}o.setSize(384,96),I.call(c,W.get(w),o)}for(const w of[...s,...m])w.setSize(G,Y);if(u.draw(f,d,s[t]),p.timeFilter.value.set(+(n>0),n,V*G,0),p.finishes.value=s[t].texture,p.oldFinishes.value=s[1-t].texture,p.oldRays.value=m[1-t].texture,I.call(c,H,m[t]),p.lightRays.value=m[t].texture,p.previousClip.value.multiplyMatrices(d.projectionMatrix,d.matrixWorldInverse),p.priorEye.value.copy(d.position),x.copy(_),b=X,L=i,T=S,n=D||!K?0:n%4096+1,t=1-t,!O.has(i)){const w=g(i,Se(i.fragmentShader),{...i.uniforms,...p},"Street resolve");w.defines={...i.defines},O.set(i,w)}return O.get(i)}return{draw:y,dispose(){u.dispose();for(const i of[H,o,v,...m,...s,...O.values(),...W.values()])i.dispose();h==null||h.texture.dispose()}}}function Ye(f,M,r,c,C,l){let a,e;r.traverse(s=>{var v;const o=s.material;(v=o==null?void 0:o.uniforms)!=null&&v.uAirRim&&o.vertexShader.includes("vDir")&&!o.uniforms.uAmp&&(a=o)});const m=()=>{e==null||e.dispose(),e=null};return{dispose:m,select(s,o,v,u,p){const g=l();return!g.enabled||!g.specularActive||!a?(m(),s):(e??(e=Te(f,M,a,c,C,s)),e.draw(s,o,g,v,u,p))}}}export{Fe as reflectionSettings,Ye as streetReflections};
