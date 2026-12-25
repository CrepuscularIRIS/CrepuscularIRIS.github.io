import{a8 as A,bX as V,aW as N,q as U,a9 as g,aN as D,a6 as I,a2 as C,a3 as j,a4 as G,bY as W}from"./index-wv5RTnng.js";import{f as k,s as H,p as P,a as q}from"./recessShader-L98RuaNu.js";import{h as X,a as Q}from"./recessHorizon-zNiSuk-F.js";import{v as Z}from"./radianceGrid-gCqSilv7.js";function B(a){const e=[192,64,192],l=new Uint8Array(12288*192),r=(s,c,n)=>{l[s+192*(c+64*n)]=255},t=new A;a.updateMatrixWorld(!0),a.traverseVisible(s=>{var c,n;if(!(!s.isMesh||s.isSkinnedMesh||!s.castShadow||((c=s.parent)==null?void 0:c.name)!=="baked-static")&&!(!((n=s.material)!=null&&n.visible)||s.material.transparent||s.material.alphaTest>0))for(let i=0;i<(s.isInstancedMesh?s.count:1);i++)s.isInstancedMesh?(s.getMatrixAt(i,t),t.premultiply(s.matrixWorld)):t.copy(s.matrixWorld),Z(s,t,[-96,-8,-152],e,4,r)});const o=new V(l,...e);return o.format=N,o.minFilter=o.magFilter=U,o.needsUpdate=!0,o}const Y=`
vec3 slopeAO(vec2 uv,vec2 shift,vec3 p){
  float a=axialAO(uv+shift),b=axialAO(uv-shift);
  return abs(a+p.z)<abs(b+p.z)?viewAO(uv+shift,a)-p:p-viewAO(uv-shift,b);
}
float tileAO(vec2 p){
  vec2 q=floor(p);
  return fract(.5*q.x+.75*q.y*q.y);
}
void main(){
  vec2 uv=gl_FragCoord.xy/pixels;
  float z=axialAO(uv);
  gl_FragColor=vec4(1.);
  if(z>=planes.y||settings.x==0.)return;
  vec3 p=viewAO(uv,z);
  vec3 n=normalize(cross(slopeAO(uv,vec2(1./pixels.x,0.),p),slopeAO(uv,vec2(0.,1./pixels.y),p)));
  vec2 x=gl_FragCoord.xy;
  float seed=tileAO(x)+.25*tileAO(.5*x)+.0625*tileAO(.25*x);
  float threshold=.15+.01*z,visibility=0.,convex=0.;
  float reach=.25/max(z,2.5);
  for(int i=0;i<4;i++){
    float t=.01+.2475*(seed+float(i));
    vec2 offset=polarAO(6.28*seed+float(i)*piAO*.25)*t*reach*lens.xy/1.37;
    float pair=1.;
    for(int j=-1;j<=1;j+=2){
      vec2 sampleUV=uv+float(j)*offset;
      vec3 diff=viewAO(sampleUV,axialAO(sampleUV))-p;
      float r=max(length(diff),.000001);
      float angle=dot(n,diff)*(1.+threshold)/r;
      float fade=satAO(1.+.5/t-.25*r/(t*reach*z));
      pair-=max(0.,angle-threshold)*fade;
      convex+=max(0.,-angle-threshold);
    }
    visibility+=satAO(pair);
  }
  gl_FragColor.r=satAO(mix(visibility*.25,1.,convex*.25));
}
`,J=`
uniform highp sampler3D recessGrid;
uniform sampler2D rawAO;
float parkVisibility(vec3 p,vec3 n,vec3 lit){
  vec3 right=normalize(cross(n,abs(n.y)<.85?vec3(0.,1.,0.):vec3(1.,0.,0.)));
  vec3 up=cross(n,right);
  vec3 centre=4.*p+vec3(96.,8.,152.)+n*1.45;
  float blocked=0.;
  for(int i=0;i<8;i++){
    vec2 xy=polarAO(piAO*.25*float(i));
    vec3 gridUV=(centre+2.*(xy.x*right+xy.y*up))/vec3(192.,64.,192.);
    if(all(lessThan(abs(gridUV-.5),vec3(.5))))blocked+=texture(recessGrid,gridUV).r;
  }
  float ao=1.-blocked*.125;
  float sky=satAO(.5+.5*n.y),lamp=satAO(max(lit.x,max(lit.y,lit.z)));
  float weight=(1.-ao)*(1.-lamp)*(1.-.5*sky);
  return mix(1.,pow(ao,1.+sky),weight);
}
float recessLight(vec2 uv,float z,vec3 n,vec3 colour){
  float v=1.;
  if(settings.x>0.){
    float sum=0.,total=0.;
    vec2 a=vec2(1.5,.5),b=vec2(2.,1.);
    for(int i=0;i<4;i++){
      float w=max(.00001,1.-4.*abs(z-axialAO(uv+b/pixels)));
      sum+=w*textureLod(rawAO,uv+a/pixels,0.).r;
      total+=w;
      a=vec2(-a.y,a.x);b=vec2(-b.y,b.x);
    }
    v=pow(total<.0001?textureLod(rawAO,uv,0.).r:sum/total,settings.y);
  }
  if(settings.z>0.)v*=parkVisibility((worldFromEye*vec4(viewAO(uv,z),1.)).xyz,mat3(worldFromEye)*n,colour);
  return v;
}
`;function K(a,e,l){if(!e.enabled||!e.recessActive)return!1;if(a==="PH"){const r=e.Recess_SHADER_AO;if(r===0)return!1;r===1?l.set(r,e.Recess_SSAO_STEPS,0,e.Recess_SSAO_RADIUS):l.set(r,e.Recess_GTAO_SLICES,e.Recess_GTAO_HORIZON_STEPS,e.Recess_GTAO_RADIUS)}else if(a==="SOL"){if(!e.Recess_SSAO&&!e.Recess_VANILLA_AO)return!1;l.set(Number(e.Recess_SSAO),e.Recess_AO_STRENGTH,Number(e.Recess_VANILLA_AO),0)}else{if(a==="LUX")return l.set(e.resolveActive?e.Resolve_AA===2?5:10:e.Recess_pairs,0,0,0),e.Recess_AO;if(!e.Recess_SSAO_QUALI_DEFINE||!e.Recess_SSAO_I)return!1;l.set(e.Recess_SSAO_QUALI_DEFINE===2?4:12,e.Recess_SSAO_I,a==="EP"?Number(e.Recess_DISTANT_HORIZONS_SSAO):-1,0)}return!0}const $="void main(){gl_Position=vec4(position.xy,0.,1.);}",w=(a=1)=>new C(1,1,{count:a,type:j,depthBuffer:!1});function ee(a,e,l,r){const t=l==="PH",o=l==="SOL",s=w(),c=o?B(e):null,n=t?[w(2),w(2)]:o?[w()]:[],i={frameND:a.rtND.texture,frameLit:s.texture,pixels:new I,settings:r,lens:new g,planes:new I,worldFromEye:new A,phase:0,strata:1,lastClip:new A,previousEyeToNow:new D,historyAO:!1,lastAO:null,lastConfidence:null,rawAO:null,confidence:null,recessGrid:c},p=Object.fromEntries(Object.entries(i).map(([u,f])=>[u,{value:f}])),S=(u,f=!1)=>new G({vertexShader:$,fragmentShader:k+u,uniforms:p,glslVersion:f?W:null,depthWrite:!1,depthTest:!1,toneMapped:!1}),x=t?S(X,!0):o?S(Y):null,b=S((t?Q:o?J:l==="LUX"?H:P)+q),R=new g,z=new A,L=new A;let M=!1,m=0;return{select(u,f,y,_){const{w:d,h:v}=a,O=f.projectionMatrix.elements;i.lens.set(O[0],O[5],O[8],O[9]),i.planes.set(f.near,f.far),i.worldFromEye.copy(f.matrixWorld);const F=M&&!_&&i.pixels.x===d&&i.pixels.y===v&&R.equals(r);if(i.pixels.set(d,v),t){const E=n[m];m=1-m;const h=n[m];h.setSize(Math.ceil(d/2),Math.ceil(v/2));const T=r.x===1?r.y:2*r.y*r.z;p.strata.value=_?Math.min(10,Math.max(1,Math.floor(480/T))):1,p.historyAO.value=F,p.lastAO.value=E.textures[0],p.lastConfidence.value=E.textures[1],p.phase.value=F?(p.phase.value+1)%4096:0,i.lastClip.multiplyMatrices(z,f.matrixWorld),i.previousEyeToNow.setFromMatrix4(i.lastClip).transpose(),i.lastClip.premultiply(L),y.call(a,x,h),p.rawAO.value=h.textures[0],p.confidence.value=h.textures[1],M=!_,z.copy(f.matrixWorldInverse),L.copy(f.projectionMatrix),R.copy(r)}else o&&r.x&&(n[0].setSize(d,v),y.call(a,x,n[0]),p.rawAO.value=n[0].texture);return s.setSize(d,v),y.call(a,u,s),b},dispose(){s.dispose(),c==null||c.dispose(),x==null||x.dispose(),b.dispose();for(const u of n)u.dispose()}}}function ie(a,e,l){const r=new g;let t;function o(){t==null||t.dispose(),t=null}return{prepare(s){!a.params.enabled||!K(l,s,r)?o():t??(t=ee(a,e,l,r))},get needsDepth(){return!!t},select(s,c,n,i){return(t==null?void 0:t.select(s,c,n,i))??s},dispose:o}}export{ie as recess,K as recessSettings};
