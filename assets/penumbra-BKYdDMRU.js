import{r as D}from"./receiverVariants-Cn4CmRew.js";import{c6 as g,a9 as _}from"./index-wv5RTnng.js";const L=`
uniform vec4 shadeRange;
uniform vec4 shadeMode;
float shadeDepth(sampler2D depths,vec2 uv){
  return unpackRGBAToDepth(texture2D(depths,uv));
}
float shadeLinear(sampler2D depths,vec3 pos,vec2 size){
  vec2 ij=pos.xy*size-.5;
  vec2 uv=(floor(ij)+.5)/size;
  vec2 stepUV=1./size;
  vec2 f=fract(ij);
  return mix(mix(texture2DCompare(depths,uv,pos.z),texture2DCompare(depths,uv+vec2(stepUV.x,0.),pos.z),f.x),
    mix(texture2DCompare(depths,uv+vec2(0.,stepUV.y),pos.z),texture2DCompare(depths,uv+stepUV,pos.z),f.x),f.y);
}
`,z=`
vec2 shadeSpiral(float index,float count,float seed,bool edge){
  float t=index+.897*seed;
  float angle=t*7.099999396;
  float radius=t/max(count-1.+.897*seed,.00001);
  return vec2(cos(angle),sin(angle))*(edge?sqrt(radius):radius);
}
float shadeEdges(vec3 p,float reach,float metres){
  if(shadeMode.w>0.)return smoothstep(0.,1.,5.*(1.-metres/(reach+16.)));
  vec3 edge=vec3(.8*p.xy+.1,p.z/6.+.03666667);
  vec3 fade=clamp(min(edge,1.-edge)*max(10.,reach*30./256.),0.,1.);
  return 1.-pow(1.-pow(fade.x*fade.y*fade.z,1.5),3.);
}
float shadeFilter(sampler2D depths,vec2 size,vec3 p,float cosine,float distanceEye){
  float reach=shadeRange.w;
  float fade=shadeEdges(p,reach,distanceEye*128./22.);
  if(fade<=0.)return 1.;
  float taps=shadeMode.x;
  if(taps==0.)return mix(1.,shadeLinear(depths,p,size),fade);
  float seed=fract(52.982*fract(dot(floor(p.xy*size),vec2(.06711,.00584))));
  float footprint=1.8*(.04+.26*max(0.,1.-reach/64.));
  float radius=shadeRange.x;
  float search=shadeMode.y;
  if(search>0.){
    float span=(1.+shadeRange.y)*footprint;
    float slope=sqrt(max(0.,1.-cosine*cosine))/max(.01,cosine);
    float cutoff=(slope+.7)*max(.95,16.*reach/size.x)/6000.;
    float total=0.,weighted=0.;
    for(int j=0;j<32;j++){
      float i=float(j);
      if(i>=search)break;
      vec2 uv=p.xy+.5*span*shadeSpiral(i,search,seed,false)/size;
      float delta=p.z-shadeDepth(depths,uv);
      float limit=cutoff*(3.+(i+seed)*span/(2.7*taps));
      float confidence=smoothstep(.5*limit,limit,delta);
      total+=confidence;
      weighted+=delta*confidence;
    }
    if(total>=.9)radius=mix(radius,shadeRange.y,clamp(1500.*weighted/(total*shadeRange.z),0.,1.));
  }
  float lit=0.;
  for(int j=0;j<120;j++){
    if(float(j)>=taps)break;
    p.xy+=.3*radius*footprint*shadeSpiral(float(j),taps,seed,true)/size;
    lit+=shadeLinear(depths,p,size);
  }
  return mix(1.,lit/taps,fade);
}
`,y=`
vec2 shadeDisk(float i,float n){
  float angle=i*2.39996323;
  return vec2(sin(angle),cos(angle))*sqrt((i+.5)/n);
}
float shadeFilter(sampler2D depths,vec2 size,vec3 p,float cosine,float distanceEye){
  bool deep=shadeMode.y>0.;
  float radius=1./size.x;
  if(shadeMode.z>0.){
    radius=max(radius,.005*(1.-cosine));
    p.z-=.00001;
  }else p.z+=shadeMode.w;
  if(shadeMode.x==0.)return deep?texture2DCompare(depths,p.xy,p.z):shadeLinear(depths,p,size);
  if(deep){
    float separation=0.;
    for(int i=0;i<16;i++){
      vec2 uv=p.xy+.015*shadeDisk(float(i),16.);
      separation+=max(0.,p.z-shadeDepth(depths,uv));
    }
    radius=max(radius,separation*.02);
  }
  float taps=deep?16.:4.;
  float lit=0.;
  for(int i=0;i<16;i++){
    if(float(i)>=taps)break;
    vec3 q=p+vec3(radius*shadeDisk(float(i),taps),0.);
    lit+=deep?texture2DCompare(depths,q.xy,q.z):shadeLinear(depths,q,size);
  }
  return lit/taps;
}
`,v=`
float shadeBias(vec2 uv){
  float weight=1.-25.6/shadeRange.w;
  float scale=mix(1.,sqrt(length(uv*2.-1.)),weight)*shadeRange.w/256.;
  return scale*scale;
}
`,P=`
float shadeFilter(sampler2D depths,vec2 size,vec3 p,float cosine,float distanceEye){
  float slope=sqrt(max(0.,1.-cosine*cosine))/max(.01,cosine);
  float amount=shadeMode.x>0.? .03125 : 8.*shadeBias(p.xy)*slope+distanceEye*.005+.05;
  return getShadow(depths,size,1.,-amount/size.x,1.,vec4(p,1.));
}
`,M=`
float courtVisibility(sampler2D depths,vec2 size,float strength,float bias,float radius,vec4 coord,float cosine,float distanceEye){
  vec3 p=coord.xyz/coord.w;
  if(any(lessThan(p,vec3(0.)))||any(greaterThan(p,vec3(1.))))return 1.;
  #ifdef COURT_BL
    p.z+=bias;
  #endif
  return mix(1.,shadeFilter(depths,size,p,clamp(cosine,0.,1.),distanceEye),strength);
}
`,A=`
  if(shadeMode.z>0.){
    float facing=saturate(dot(directLight.direction,geometryNormal));
    float rim=exp(14.*(saturate(-dot(geometryViewDir,directLight.direction))-1.))*7.;
    reflectedLight.directDiffuse+=directLight.color*BRDF_Lambert(diffuseColor.rgb)
      *(1.-facing+rim*smoothstep(0.,1.,courtLit));
  }
`,R={BL:z,LUX:y,BSL:v+P};function E(i,e,o){Object.assign(i.uniforms,o);const s="#include <shadowmap_pars_fragment>",t="#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0",l=g.lights_fragment_begin.replace("directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap","float courtLit = ( directLight.visible && receiveShadow ) ? courtVisibility( directionalShadowMap").replace("vDirectionalShadowCoord[ i ] ) : 1.0;",`vDirectionalShadowCoord[ i ],
      dot(geometryNormal,directLight.direction),length(geometryPosition) ) : 1.0;
      directLight.color *= courtLit;
      ${e==="LUX"?A:""}`);if(i.fragmentShader=i.fragmentShader.replace(s,`${s}
${t}
#define COURT_${e}
${L}${R[e]}${M}
#endif`).replace("#include <lights_fragment_begin>",l),e==="BSL"){const n=g.shadowmap_vertex.replace("shadowWorldNormal * directionalLightShadows[ i ].shadowNormalBias",`shadowWorldNormal * (shadeMode.x>0.?
        shadeBias((directionalShadowMatrix[ i ]*worldPosition).xy)*5.*shadeRange.x*2048./directionalLightShadows[ i ].shadowMapSize.x
        : 0.)`);i.vertexShader=i.vertexShader.replace("#include <shadowmap_pars_vertex>",`#include <shadowmap_pars_vertex>
        uniform vec4 shadeRange;
        uniform vec4 shadeMode;
        ${v}`).replace("#include <shadowmap_vertex>",n)}}function T(i,e){if(i!=="BL")for(let o=e;o;o=o.parent){const s=o.name;if(i==="BSL"){if(s.startsWith("npc:"))return"person";if(s==="spot:host-stand"||s==="spot:sideboard")return"fixture"}else{if(s==="canoe_1"||s==="message-bottle")return"boat";if(i==="PH"&&(s==="campfire"||s==="driftwood-sign"||s.startsWith("wooden_lantern_")))return"beacon"}}}function x(i,e){const o=new _,s=new _;return{uniforms:{shadeMode:{value:o},shadeRange:{value:s}},set(t,l){const n=t.meridianActive?t.Meridian_shadowDistance:null;i==="BL"?(s.set(t.Penumbra_Min_Shadow_Filter_Radius,t.Penumbra_Max_Shadow_Filter_Radius,t.Penumbra_Max_Filter_Depth,n??128),o.set(t.Penumbra_BASIC_SHADOW_FILTER?t.Penumbra_SHADOW_FILTER_SAMPLE_COUNT:0,t.Penumbra_Variable_Penumbra_Shadows?t.Penumbra_VPS_Search_Samples:0,0,t.Penumbra_OPTIMIZED_SHADOW_DISTANCE)):i==="LUX"?o.set(+t.Penumbra_SHADOW_FILTER,t.Penumbra_SHADOW_ADVANCED_FILTER,+(e&&t.Penumbra_SHADOW_SUBSURFACE),l):i==="BSL"&&(s.set(12/256,0,0,n??256),o.set(t.Penumbra_SHADOW_BIAS,0,0,0))}}}function H(i,e,o,s){const t=x(e,!1),l=x(e,!0),n=[],h=D(i,"penumbra-"+e,a=>{var r,d,c;return e==="LUX"&&(((r=a.parent)==null?void 0:r.name)==="coastal planting"||((d=a.parent)==null?void 0:d.name)==="palm"&&!!((c=a.material)!=null&&c.alphaTest))},(a,r)=>E(a,e,r),t,l);let p=0,f=!1,u;i.traverse(a=>{a.isDirectionalLight&&a.castShadow&&(u=a)});function S(){const a=o();f=!!(a.enabled&&a.penumbraActive&&u);let r=0;if(f&&e==="BSL"&&(a.Penumbra_SHADOW_ENTITY||(r|=1),a.Penumbra_SHADOW_BLOCK_ENTITY||(r|=2)),f&&(e==="LUX"||e==="PH")&&(a.Penumbra_ENTITY_SHADOWS||(r|=1),e==="PH"&&!a.Penumbra_BLOCK_ENTITY_SHADOWS&&(r|=2)),p!==r&&s.invalidate(2),p=r,!f){h.clear();return}t.set(a,u.shadow.bias),l.set(a,u.shadow.bias),p&&i.traverse(d=>{if(!d.isMesh||!d.castShadow)return;const c=T(e,d);p&(c==="person"||c==="boat"?1:c?2:0)&&(n.push(d),d.castShadow=!1)})}function b(){f&&e!=="PH"&&h.begin()}function m(){for(const a of n)a.castShadow=!0;n.length=0,h.end()}function w(){m(),h.clear()}return{prepare:S,begin:b,end:m,dispose:w}}export{T as casterKind,H as penumbra};
