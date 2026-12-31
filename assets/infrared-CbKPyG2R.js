import{V as b,av as A,au as S}from"./index-B_hssQgy.js";import{p as O}from"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";function E(r){return r==="BL"?{position:[2.52,1.55,-4.77],target:[2.6,3.23,-9],fov:63}:r==="PH"?{position:[.15,1.22,8.48],target:[-1.05,1,3.95],fov:64}:{position:[.3,2.65,1.9],target:[-.04,2.4,-9.74],fov:69}}const k=`
vec3 printDye(vec3 c,float type,float rose,bool fabric){
  vec3 dye=mix(vec3(1.,0.,0.),vec3(.715,.303,.631),rose);
  if(type==1.)return .3*vec3(dot(c,vec3(.2,1.,.07)))+.7*dye;
  if(type==2.)return mix(c,dye,1.-c.b);
  if(type==3.&&fabric)return mix(c,dye,.3);
  if(type==4.)return mix(c,vec3(.01,.08,.15),.5);
  if(type==5.)return c*vec3(0.,.18,.35);
  return c;
}
`,x=k+`
uniform vec4 stockMode;
uniform vec3 stockMix;
vec3 filmAlbedo(vec3 c,float type,float value){
  vec3 result=stockMode.x>.5?vec3(value):c;
  if(stockMode.y>.5)result=printDye(result,type,stockMode.z,stockMode.w>.5);
  return mix(c,result,stockMix.x);
}
`;function L(r,i){const a=r.geometry.attributes.position;if(!a||r.isInstancedMesh||![84,119].includes(a.count))return!1;if(i.has(r))return i.get(r);const n=new b;let d=0;for(let c=0;c<a.count;c++)n.fromBufferAttribute(a,c).applyMatrix4(r.matrixWorld),Math.abs(n.x-2.6)<.58&&n.y>1.94&&n.y<2.49&&Math.abs(n.z+8.88)<.055&&d++;const m=d>.9*a.count;return i.set(r,m),m}function w(r,i,a,n){if(Object.assign(r.uniforms,n),i==="sky"||i==="water"){const h=i==="sky"?"if(stockMode.y>.5)gl_FragColor.rgb=mix(gl_FragColor.rgb,printDye(gl_FragColor.rgb,5.,stockMode.z,false),stockMix.x);":"gl_FragColor.rgb=filmAlbedo(gl_FragColor.rgb,4.,.5);";r.fragmentShader=x+r.fragmentShader.replace(/gl_FragColor\s*=\s*[^;]*;/g,`$&
`+h);return}const d=i==="garden",m=d?"stockClass":i==="leaf"?"1.":i==="cord"?"3.":"0.";d&&(r.vertexShader=`varying float stockClass;
`+r.vertexShader.replace("#include <project_vertex>",`
      stockClass=garden.x==4.?2.:(garden.x<=6.?1.:0.);
      #include <project_vertex>`));const c=r.fragmentShader.includes("#include <lights_physical_fragment>")?"#include <lights_physical_fragment>":"#include <alphahash_fragment>";r.fragmentShader=(d?`varying float stockClass;
`:"")+x+r.fragmentShader.replace(c,`
      float sampleValue=`+(a==="BL"?".5":"1.")+`;
      `+(a==="ITT"&&i==="terrain"?`
      #if defined(USE_COLOR) || defined(USE_COLOR_ALPHA)
        sampleValue=vColor.b;
      #endif`:"")+`
      diffuseColor.rgb=filmAlbedo(diffuseColor.rgb,`+m+`,sampleValue);
      `+(a==="BL"&&i==="glass"?"if(stockMode.x>.5)diffuseColor.a=mix(diffuseColor.a,1.,stockMix.x);":"")+`
`+c)}function q(r,i){const a={stockMode:{value:new A},stockMix:{value:new b}},n=new Map,d=new WeakMap,m=[],c=[];let y=0;function h(e,s){const u=e.id+":"+s;let l=n.get(u);if(l&&l.version!==e.version&&(l.mat.dispose(),n.delete(u),l=null),!l){const p=e.isShaderMaterial?new S({vertexShader:e.vertexShader,fragmentShader:e.fragmentShader,defines:{...e.defines},uniforms:{...e.uniforms},side:e.side,depthTest:e.depthTest,depthWrite:e.depthWrite,toneMapped:e.toneMapped,transparent:e.transparent,blending:e.blending}):e.clone();e.defines&&(p.defines={...p.defines,...e.defines}),p.customProgramCacheKey=()=>e.customProgramCacheKey()+"-albedo-"+i+s,p.onBeforeCompile=function(o,t){e.onBeforeCompile.call(this,o,t),w(o,s,i,a)},l={mat:p,version:e.version},n.set(u,l)}return l.frame=y,l.mat}function v(){for(const[e,s]of m)e.material=s;for(const[e,s]of c)e.intensity=s;m.length=c.length=0}function M(){v();for(const{mat:e}of n.values())e.dispose();n.clear()}function C(e){if(!e.enabled||!e.albedoActive)return M();const s=i==="BL",u=s?e.Albedo_WhiteWorld:i==="PH"?e.Albedo_WHITE_WORLD:e.Albedo_WHITE_DEBUG_WORLD,l=s&&e.Albedo_AEROCHROME_MODE,p=s&&e.Albedo_ambientLight_only;a.stockMode.value.set(+u,+l,e.Albedo_AEROCHROME_PINKNESS??0,+!!e.Albedo_AEROCHROME_WOOL_ENABLED),a.stockMix.value.x=e.Albedo_amount,y++,r.traverseVisible(o=>{var _;if(p&&o.isDirectionalLight&&(c.push([o,o.intensity]),o.intensity=0),!(l||u)||!e.Albedo_amount)return;const t=o.material;if(!t||Array.isArray(t))return;let f;if(s&&t.isShaderMaterial&&t.uniforms.uSunDir)o.name==="basin-water"?f="water":l&&t.uniforms.uZenith&&(f="sky");else if((o.isMesh||o.isPoints)&&(t.isMeshStandardMaterial||t.isMeshToonMaterial||t.isPointsMaterial)&&(i==="PH"&&t.transparent||(s&&O("shrine-1",o)?f="leaf":s&&o.name==="Garden leaves"?f="garden":s&&L(o,d)?f="cord":t.transparent?f="glass":((_=o.parent)==null?void 0:_.name)==="baked-static"?f="terrain":f="solid",!u&&["glass","terrain","solid"].includes(f))))return;if(!f)return;const g=h(t,f);t.color&&g.color.copy(t.color),t.emissive&&(g.emissive.copy(t.emissive),g.emissiveIntensity=t.emissiveIntensity),g.opacity=t.opacity,m.push([o,t]),o.material=g});for(const[o,t]of n)t.frame!==y&&(t.mat.dispose(),n.delete(o))}return{begin:C,end:v,dispose:M,shot:E(i)}}export{E as albedoView,q as infrared,k as infraredResponse};
