import{V as I,av as T,cP as O,cQ as A,aN as M,aO as b}from"./index-B_hssQgy.js";import{p as Y}from"./WorldCanvas-CwpRuNoz.js";import{c as G}from"./stoneAtlas-DlRbCr3G.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const P=`
  vec4 gardenRest=vec4(position,1.);
  #ifdef USE_INSTANCING
    gardenRest=instanceMatrix*gardenRest;
  #endif
  vGarden=(modelMatrix*gardenRest).xyz;
  #include <project_vertex>`,E=`
varying vec3 vGarden;
uniform vec4 gardenTint;
float seedAt(vec3 p){
  p=fract(p*vec3(.1031,.103,.0973));
  p+=dot(p,p.yzx+33.33);
  return fract((p.x+p.y)*p.z);
}
void thinBranches(){
  if(gardenTint.w>0.&&vGarden.y>1.4&&
     seedAt(floor(vGarden*4.))<.15*gardenTint.w&&
     seedAt(floor(vGarden*16.)+17.)<.13*gardenTint.w)discard;
}
`,C=`
uniform vec4 yearMix,yearSnow,yearFrost,yearLeaves,yearPetals,yearLamps,yearColour;
uniform vec3 gardenLow;
float groveNoise(vec2 p){
  vec2 u=fract(p),a=floor(p);
  u=u*u*(3.-2.*u);
  return mix(mix(seedAt(vec3(a,3.)),seedAt(vec3(a+vec2(1,0),3.)),u.x),
             mix(seedAt(vec3(a+vec2(0,1),3.)),seedAt(vec3(a+1.,3.)),u.x),u.y);
}
vec3 maple(float s){
  vec3 sun=mix(vec3(1.,.54,.065),vec3(.96,.205,.032),smoothstep(.18,.4,s));
  vec3 red=mix(vec3(.89,.092,.019),vec3(.64,.043,.015),smoothstep(.5,.66,s));
  return mix(mix(sun,red,smoothstep(.35,.55,s)),vec3(.29,.022,.028),smoothstep(.66,.89,s));
}
// Dropped, folded leaves. Rotate each leaf independently and darken the
// contact edge on the stone. Keep the middle of the walkway mostly clear.
vec3 litter(vec3 base,vec2 p,float amount,float forest){
  vec2 cell=floor(p*5.);
  float r=seedAt(vec3(cell,23.));
  float patchiness=groveNoise(p*.82);
  float density=(.12+.38*forest+.32*yearLeaves.w*forest)*(.18+1.1*patchiness);
  if(r>density)return base;
  vec2 uv=fract(p*5.)-.5;
  float a=seedAt(vec3(cell,11.))*6.2832;
  vec2 q=mat2(cos(a),sin(a),-sin(a),cos(a))*uv;
  float edge=abs(q.y)+.2*pow(abs(q.x)*2.34,1.6)-.175+.02*sin(52.*q.x);
  float cut=1.-smoothstep(-.02,.028,edge);
  vec3 leaf=maple(seedAt(vec3(cell,8.)))*(.51+.22*step(0.,q.y)+.24*exp(-abs(q.y)*58.));
  return mix(base*(1.-.32*amount*(1.-smoothstep(.01,.11,edge))),leaf,cut*amount);
}
// Five garden varieties scattered over low foliage and the edge of the court.
void meadow(inout vec3 base,inout vec3 glow,vec2 p,float fringe){
  vec2 uv=p*(5.2*sqrt(yearPetals.y));
  vec2 cell=floor(uv);
  float r=seedAt(vec3(cell,6.));
  if(r>yearPetals.x*.1*fringe*(.35+groveNoise(p*1.5)))return;
  vec2 q=(fract(uv)-.5)*yearPetals.z/16.;
  float kind=floor(seedAt(vec3(cell,1.))*5.);
  float a=atan(q.y,q.x+.00001)+r*40.;
  float d=length(q);
  float lobes=kind==4.?6.:kind==1.?4.:5.;
  float bloom=kind==2.?.12:kind==3.?.2:.302+.108*cos(lobes*a);
  float mask=yearMix.w*(1.-smoothstep(bloom-.03,bloom+.03,d));
  vec3 flower=kind==0.?vec3(.99,.935,.84):kind==1.?vec3(1.,.39,.03):
              kind==2.?vec3(1.,.77,.07):kind==3.?vec3(.37,.12,.61):vec3(.86,.43,.98);
  if(kind!=2.&&kind!=3.)flower=mix(vec3(.96,.54,.071),flower,smoothstep(.075,.13,d));
  base=mix(base,flower,mask);
  float cool=step(3.,kind);
  float light=yearLamps.y==0.?1.:yearLamps.y==1.?cool:1.-cool;
  glow+=flower*light*yearLamps.x*mask*yearMix.w*yearMix.w;
}
float almanac(inout vec3 base,inout vec3 glow,vec3 surface){
  vec3 p=vGarden;
  float canopy=smoothstep(1.1,2.,p.y);
  #ifdef GARDEN_PLANT
    if(yearColour.w>.5){
      vec3 multiplier=mix(gardenLow,gardenTint.rgb,canopy);
      base*=multiplier;
      glow*=multiplier;
      return 0.;
    }
  #endif
  vec2 st=p.xz+p.y*vec2(.54,.91);
  float trees=smoothstep(2.,6.,abs(p.x-.65))+smoothstep(7.,13.,-p.z);
  float forest=clamp(trees+canopy,0.,1.);
  float autumn=yearMix.y*mix(1.,forest,yearLeaves.z);
  float heat=min(distance(p.xz,vec2(-1.7,-7.7)),distance(p.xz,vec2(2.35,-10.6)));
  float warm=exp(-.52*heat);
  float luma=dot(base,vec3(.2126,.7152,.0722));
  vec3 grey=mix(base,vec3(luma),.65*max(0.,yearColour.y-warm));
  #ifdef GARDEN_PLANT
    vec2 n=st/yearLeaves.y;
    float tone=.5*groveNoise(n*.34)+.26*groveNoise(n*1.13)+.16*groveNoise(n*3.7)+.08*groveNoise(n*9.);
    vec3 red=maple(clamp((tone-.5)*1.72+.5,0.,1.))*luma*2.42;
    vec3 fade=mix(grey,mix(mix(vec3(luma),grey,.4),grey*vec3(.91,.61,.41),.5),1.-yearColour.z);
    vec3 pigment=base+yearMix.x*.15*yearColour.x*(luma*vec3(1.,.894,.373)-base)
      +yearMix.w*.5*yearPetals.w*(luma*vec3(.373,1.,.424)-base)
      +autumn*(mix(grey,red,yearLeaves.x)-base)+yearMix.z*(fade-base);
    glow*=clamp(pigment/max(base,vec3(.018)),vec3(0.),vec3(3.));
    base=pigment;
    if(yearMix.w>0.&&yearPetals.x>0.&&canopy<1.)meadow(base,glow,st,1.-canopy);
    float top=.31+.58*smoothstep(.23,.87,fract(p.y*1.4+groveNoise(st*2.)));
  #else
    float top=smoothstep(.52,.96,surface.y);
    #ifdef GARDEN_COURT
      if(autumn>0.&&yearLamps.z>0.)base=litter(base,p.xz,autumn*top,forest);
      if(yearMix.w>0.&&yearPetals.x>0.)meadow(base,glow,p.xz,forest*top*groveNoise(st*1.2));
    #endif
  #endif
  if(yearSnow.x<=0.)return 0.;
  float grain=seedAt(floor(p*yearSnow.z));
  float drift=.61*groveNoise(st*.51)+.27*groveNoise(st*2.5)+.12*groveNoise(st*8.);
  float cover=1.-smoothstep(.39,.96,drift*yearFrost.x);
  float thaw=clamp(1.-4.3*pow(warm,2.5/yearFrost.y),0.,1.);
  float snow=top*yearSnow.x*cover*thaw;
  float white=clamp(.188+.61*luma,.19,.392);
  base=mix(base,vec3(.785,.864,1.)*white*(.837+.137*grain*yearSnow.y),snow);
  glow*=1.-snow;
  return snow;
}
`;function D(a,e,n){const s=e==="plant";if(a.vertexShader=`varying vec3 vGarden;
`+a.vertexShader.replace("#include <project_vertex>",P),a.fragmentShader=a.fragmentShader.replace("#include <alphatest_fragment>",`#include <alphatest_fragment>
`+(s?"thinBranches();":"")),n){a.fragmentShader=E+a.fragmentShader;return}const i=s?`#define GARDEN_PLANT
`:e==="court"?`#define GARDEN_COURT
`:"";a.fragmentShader=i+E+C+a.fragmentShader.replace("#include <lights_physical_fragment>",`
      float snowLayer=almanac(diffuseColor.rgb,totalEmissiveRadiance,normalize(normal*mat3(viewMatrix)));
      roughnessFactor=mix(roughnessFactor,.51,snowLayer);
      metalnessFactor*=1.-snowLayer;
      #include <lights_physical_fragment>`).replace("#include <aomap_fragment>",`
        #include <aomap_fragment>
        #if NUM_DIR_LIGHTS > 0
          float wrap=max(0.,.52-.5*dot(normal,directionalLights[0].direction));
          reflectedLight.indirectDiffuse+=yearFrost.z*vec3(.021,.036,.051)*snowLayer*wrap*directionalLights[0].color;
        #endif`)}function F(a){var i,l;if(!((i=a.material)!=null&&i.isMeshStandardMaterial))return;if(Y("shrine-1",a))return"plant";if(G(a))return"court";const e=(l=a.material.map)==null?void 0:l.image;if((e==null?void 0:e.width)!==512||e.height!==512||!a.castShadow||a.isInstancedMesh)return;a.geometry.boundingBox||a.geometry.computeBoundingBox();const{min:n,max:s}=a.geometry.boundingBox;if(n.y>4&&s.y>9&&n.x<-5&&s.x>11)return"roof"}function z(a,e,n){const s=e.yearProfile===1,[i,l,d,y]=n,f=e.yearClimate===2,g=f||e.yearClimate===1,u=e.yearClimate===3,S=!u&&(e.Year_SNOW_CONDITION===2||(e.Year_SNOW_CONDITION===1?g:f)),v=s?0:(l+(S?d:0))*e.Year_LESS_LEAVES,m=x=>n.reduce((t,o,r)=>t+o*e["Year_"+A[r]+"_"+x],0);a.gardenTint.value.set(m("Leaf_R"),m("Leaf_G"),m("Leaf_B"),v),a.gardenLow.value.set(m("R"),m("G"),m("B")),a.yearColour.value.set(e.Year_SUMMER_STRENGTH,e.Year_SEASON_COLOR_DESATURATION,e.Year_WINTER_GREEN_AMOUNT,+s),a.yearMix.value.set(i,l,d,u&&e.Year_DISABLE_SPRING_IN_DRY_BIOMES?0:y),a.yearSnow.value.set(S?d*e.Year_SNOW_TRANSPARENCY:0,e.Year_SNOW_NOISE_INTENSITY,e.Year_SNOW_SIZE,0),a.yearFrost.value.set(e.Year_SNOW_NOISE_REMOVE_INTENSITY,e.Year_MELTING_RADIUS,+e.Year_SSS_SEASON_SNOW,0),a.yearLeaves.value.set(e.Year_AUTUMN_STRENGTH,e.Year_AUTUMN_NOISE_SIZE,+e.Year_AUTUMN_CONDITION,+e.Year_EXTRA_FLOOR_LEAVES_IN_FORESTS),a.yearPetals.value.set(e.Year_FLOWER_AMOUNT,e.Year_FLOWER_DENSITY,e.Year_FLOWER_SIZE,e.Year_SPRING_GREEN_INTENSITY);const h=e.Year_EMISSIVE_SPRING_FLOWERS&&e.Year_EMISSIVE_FLOWERS?e.Year_EMISSIVE_FLOWERS_STRENGTH*(e.Year_EMISSIVE_FLOWERS===2&&f?2:1):0;return a.yearLamps.value.set(h,e.Year_EMISSIVE_FLOWERS_TYPE,+e.Year_LEAVES_ON_GROUND,0),v}function se(a,e){const n=[],s=new Map,i=[],l={gardenLow:{value:new I}};for(const t of["gardenTint","yearMix","yearSnow","yearFrost","yearLeaves","yearPetals","yearLamps","yearColour"])l[t]={value:new T};let d=!1,y=!1,f=0,g=!1,u=0;function S(t,o){const r=e(),c=f;return y=r.yearProfile===1,d=r.enabled&&r.seasonActive&&(y?r.Year_Seasons:r.Year_SEASONS>0),d?(g||(a.traverse(_=>{const p=F(_);p&&n.push({o:_,kind:p})}),g=!0),f=z(l,r,O(r,t,o))):(s.size&&x(),f=0),c!==f}function v(t,o,r,c){const _=o+":"+(r?"depth:":"")+(t??c).uuid;let p=s.get(_);if(!p){const N=t?t.clone():new M({depthPacking:b,map:c.map,alphaTest:c.alphaTest,side:c.side}),L=(t??c).customProgramCacheKey();N.customProgramCacheKey=()=>L+"-garden-"+o+(r?"-depth":""),N.onBeforeCompile=function(w,R){t==null||t.onBeforeCompile.call(this,w,R),Object.assign(w.uniforms,l),D(w,o,r)},p={m:N},s.set(_,p)}return p.stamp=u,p.m}function m(){if(d){u++;for(const{o:t,kind:o}of n){if(y&&o!=="plant")continue;const r=t.material,c=t.customDepthMaterial;i.push({o:t,material:r,depth:c}),t.material=v(r,o,!1),f&&o==="plant"&&(t.customDepthMaterial=v(c,o,!0,r))}for(const[t,o]of s)o.stamp!==u&&(o.m.dispose(),s.delete(t))}}function h(){for(const{o:t,material:o,depth:r}of i)t.material=o,t.customDepthMaterial=r;i.length=0}function x(){h();for(const{m:t}of s.values())t.dispose();s.clear()}return{update:S,begin:m,end:h,dispose:x}}export{se as shrineSeasons};
