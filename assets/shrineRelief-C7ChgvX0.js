import{cR as N,w as b,V as z,aU as D,E as P,R as O,L as I,t as F}from"./index-B_hssQgy.js";import{o as H}from"./WorldCanvas-CwpRuNoz.js";import{c as M,p as k}from"./stoneAtlas-DlRbCr3G.js";import{l as U}from"./sceneHours-BmMCDglZ.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const R=[...Object.keys(N.Relief),"wet"],L=`
uniform sampler2D stoneBase, stoneNormal, stoneSpec;
uniform float stoneClock, stoneSize;
uniform vec3 stoneKey;
uniform float ${R.map(c=>"Relief_"+c).join(",")};
struct Slab {
  vec3 albedo;
  vec3 bump;
  float shade;
  float gloss;
  float metal;
  float film;
  float openSky;
  float ao;
  float f0;
};
float slabHash(vec2 p){
  vec3 q=fract(p.xyx*vec3(.103,.097,.121));
  q+=dot(q,q.zyx+31.7);
  return fract((q.x+q.y)*q.z);
}
float slabField(vec2 p){
  vec2 q=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  return mix(mix(slabHash(q),slabHash(q+vec2(1.,0.)),f.x),
             mix(slabHash(q+vec2(0.,1.)),slabHash(q+1.),f.x),f.y);
}
vec2 rainCircle(vec2 p){
  vec2 id=floor(p);
  float phase=stoneClock*1.5+slabHash(id);
  vec2 centre=.25+.5*vec2(slabHash(id+floor(phase)),slabHash(id+52.+floor(phase)));
  vec2 d=fract(p)-centre;
  float r=length(d),age=fract(phase);
  float ring=(r-.24*age)*56.;
  return d/max(.001,r)*sin(ring)*exp(-ring*ring*.24)*(1.-age);
}
float slabDelta(float centre,vec2 p,vec2 dx,vec2 dy){
  float diff=centre-length(textureGrad(stoneBase,p,dx,dy).rgb);
  return sign(diff)*clamp(abs(diff)-.05,0.,Relief_NORMAL_THRESHOLD);
}
float slabHeight(vec2 uv,vec2 dx,vec2 dy){
  return textureGrad(stoneNormal,uv,dx,dy).a;
}
Slab stoneAt(vec3 world,vec3 eye,vec2 start,vec2 dx,vec2 dy,bool lighting){
  Slab s;
  float distanceM=length(eye);
  vec3 wo=eye/max(.001,distanceM);
  float footprint=max(length(dx),length(dy))*stoneSize;
  float detail=1.-smoothstep(4.,18.,footprint);
  float reach=1.-clamp((distanceM-Relief_PARALLAX_DISTANCE)/32.,0.,1.);
  vec2 uv=start;
  float depth=1.;
  s.shade=1.;
  bool packedStone=Relief_ADVANCED_MATERIALS>.5;
  if(packedStone&&Relief_PARALLAX>.5&&reach*detail>0.){
    float jitter=slabHash(floor(start*stoneSize));
    // Depth is in stone-work units (15 cm) and one UV tile spans 4.5 m.
    float scale=Relief_PARALLAX_DEPTH*(.15/4.5)*reach*detail;
    vec2 move=vec2(-wo.x,wo.z)*scale/max(.13,wo.y);
    float stepSize=1./Relief_PARALLAX_QUALITY;
    float entry=(.6+.4*jitter)*stepSize;
    for(int i=0;i<128;i++){
      if(float(i)>=Relief_PARALLAX_QUALITY||depth<=slabHeight(uv,dx,dy))break;
      float advance=i==0?entry:stepSize;
      uv+=move*advance;
      depth-=advance;
    }
    if(lighting&&Relief_SELF_SHADOW>.5&&depth<1.){
      vec2 ray=vec2(stoneKey.x,-stoneKey.z)*scale*Relief_SELF_SHADOW_ANGLE;
      float ds=(.2+.2*jitter)/Relief_SELF_SHADOW_QUALITY;
      float z=mix(depth,slabHeight(uv,dx,dy),.65);
      float obstruction=0.;
      for(int i=1;i<=16;i++){
        if(float(i)>Relief_SELF_SHADOW_QUALITY)break;
        float l=float(i)*ds;
        float above=slabHeight(uv+ray*l,dx,dy)-z-stoneKey.y*l;
        obstruction=max(obstruction,above);
      }
      float visibility=1.-min(1.,obstruction*Relief_SELF_SHADOW_STRENGTH);
      s.shade=mix(1.,visibility*visibility,reach*detail);
    }
  }
  s.albedo=textureGrad(stoneBase,uv,dx,dy).rgb;
  s.gloss=0.;s.ao=1.;s.f0=.04;s.metal=0.;s.bump=vec3(0.,1.,0.);
  float porosity=.5;
  float top=1.;
  if(packedStone){
    vec4 info=textureGrad(stoneSpec,uv,dx,dy);
    vec4 data=textureGrad(stoneNormal,uv,dx,dy);
    vec2 slope=2.*data.rg-1.;
    top=data.a;
    s.gloss=info.r;
    float up;
    if(Relief_MATERIAL_FORMAT>.5){
      up=sqrt(max(0.,1.-dot(slope,slope)));
      s.ao=data.b;
      s.metal=step(.9,info.g);
      s.f0=max(.02,info.g*info.g*.08);
      porosity=clamp(info.b*3.984,0.,1.);
    }else{
      up=data.b*2.-1.;
      s.metal=info.g;
      porosity=.5*(1.-s.gloss);
    }
    float atten=Relief_NORMAL_DAMPENING>.5?inversesqrt(max(1.,footprint)):1.;
    s.bump=normalize(mix(vec3(0.,1.,0.),vec3(slope.x,up,-slope.y),atten));
    s.albedo=mix(s.albedo,vec3(.49,.245,.081),s.metal);
  }else if(Relief_GENERATED_NORMALS>.5&&distanceM<75.){
    float centre=length(s.albedo);
    // One pixel in a virtual map at the requested texels per metre.
    vec2 h=vec2(1./(4.5*Relief_NORMAL_RESOLUTION),0.);
    vec2 slope=vec2(slabDelta(centre,uv+h,dx,dy)-slabDelta(centre,uv-h,dx,dy),
      slabDelta(centre,uv+h.yx,dx,dy)-slabDelta(centre,uv-h.yx,dx,dy));
    slope=clamp(slope*Relief_NORMAL_STRENGTH,-.5,.5);
    s.bump=normalize(vec3(slope.x,1.,-slope.y));
  }
  if(!packedStone&&Relief_GENERATED_SPECULAR>.5){
    float l=min(1.,length(s.albedo));
    float g=.1*l*l*l*step(.27,l);
    g+=.03*l*Relief_GENERATED_SPECULAR_ON_ALL_BLOCKS;
    s.gloss=max(s.gloss,g);
  }
  // The eaves over the west terrace and tree line protect the stones.
  float clearing=1.-smoothstep(3.2,8.6,length((world.xz+vec2(.6,4.2))*vec2(1.,.73)));
  s.openSky=.918+.076*clearing+.006*slabField(world.xz*.72);
  float wet=Relief_wet*clamp(32.*s.openSky-31.,0.,1.);
  s.film=0.;
  if(wet>0.&&(packedStone||Relief_GENERATED_SPECULAR>.5)){
    float runoff=.6*slabField(world.xz*.86)+.4*slabField(world.xz*.28+3.);
    float pool=0.;
    if(Relief_RAIN_PUDDLES>.5){
      float fill=runoff*runoff*wet*Relief_RAIN_PUDDLES_STRENGTH;
      pool=smoothstep(.12,.36,fill+(1.-top)*.31*wet);
    }
    float sheen=0.;
    if(Relief_REFLECTION>1.5&&Relief_REFLECTION_SPECULAR>.5&&Relief_REFLECTION_RAIN>.5){
      sheen=wet*smoothstep(.65,1.1,runoff+.67*Relief_REFLECTION_RAIN_AMOUNT);
    }
    s.film=max(pool,.78*sheen)*(1.-s.metal);
    s.gloss=mix(s.gloss,1.,s.film*sqrt(1.-.75*porosity));
    s.albedo*=1.-s.film*(.12+.45*porosity);
    vec2 ring=rainCircle(world.xz*3.2)+.6*rainCircle(world.zx*4.7+8.).yx;
    vec3 liquid=normalize(vec3(.08*ring.x,1.,.08*ring.y));
    s.bump=normalize(mix(s.bump,liquid,s.film*wet*detail));
  }
  return s;
}`;function G(c){return L+`
`+c.replace("#include <map_fragment>",`
      vec3 slabView=uStoneCamera*vViewPosition;
      Slab slab=stoneAt(cameraPosition-slabView,slabView,vMapUv,dFdx(vMapUv),dFdy(vMapUv),true);
      diffuseColor.rgb*=slab.albedo*slab.ao*slab.ao;`).replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
      vec3 baseSlope=normal-nonPerturbedNormal;
      normal=normalize(transpose(uStoneCamera)*slab.bump+baseSlope*(1.-slab.film*.88));
      roughnessFactor=clamp(1.-slab.gloss,.115,1.);
      metalnessFactor=slab.metal;`).replace("#include <lights_fragment_begin>",`
      material.specularColor=mix(vec3(slab.f0),mix(vec3(.82,.59,.33),slab.albedo,Relief_ALBEDO_METAL),slab.metal);
      #include <lights_fragment_begin>`).replace("#include <aomap_fragment>",`#include <aomap_fragment>
      reflectedLight.directDiffuse*=slab.shade;
      float coat=Relief_SPECULAR_HIGHLIGHT>1.5?1.:Relief_SPECULAR_HIGHLIGHT*(1.-slab.film);
      float shine=Relief_SPECULAR_HIGHLIGHT_ROUGH>.5?1.:smoothstep(.045,.38,slab.gloss);
      reflectedLight.directSpecular*=coat*shine*slab.shade;
      reflectedLight.indirectSpecular*=Relief_REFLECTION>.5?.33:0.;`)}const q=L+`
uniform vec3 stoneSky,stoneRim;
vec4 courtTrace(vec3 view,vec3 dir,float gloss){
  vec3 origin=view;
  float march=.105,previous=0.;
  float tolerance=Relief_REFLECTION_MODE<.5?1.:Relief_REFLECTION_MODE<1.5?1.3:1.6;
  for(int i=0;i<30;i++){
    vec3 ray=origin+dir*march;
    if(ray.z>-.08)break;
    vec2 uv=.5+.5*(ray.xy*uProj.xy/(-ray.z)-uProj.zw);
    if(max(abs(uv.x-.5),abs(uv.y-.5))>=.5)break;
    float inv=textureLod(tND,uv,0.).a;
    float behind=-ray.z-1./max(inv,.000001);
    if(behind>0.&&behind<(march-previous+.025)*tolerance){
      float low=previous,high=march;
      for(int j=0;j<6;j++){
        float mid=.5*(low+high);
        vec3 sampleP=origin+dir*mid;
        vec2 test=.5+.5*(sampleP.xy*uProj.xy/(-sampleP.z)-uProj.zw);
        if(-sampleP.z*textureLod(tND,test,0.).a>1.)high=mid;
        else low=mid;
      }
      vec3 hit=origin+dir*high;
      vec2 coord=.5+.5*(hit.xy*uProj.xy/(-hit.z)-uProj.zw);
      float edge=1.-smoothstep(.405,.5,max(abs(coord.x-.5),abs(coord.y-.5)));
      float miss=abs(-hit.z-1./max(textureLod(tND,coord,0.).a,1e-6));
      float coverage=edge*(1.-smoothstep(.05*tolerance,.32*tolerance,miss));
      vec3 sampleCol=textureLod(tColor,coord,0.).rgb;
      if(Relief_REFLECTION_ROUGH>.5){
        float radius=min(18.,.03125*pow(1.-gloss,2.)*uProj.y*uFocalPx*high/max(.3,-hit.z));
        vec3 total=vec3(0.);
        for(int x=-2;x<=2;x++)for(int y=-2;y<=2;y++)
          total+=textureLod(tColor,coord+uTexel*vec2(float(x),float(y))*radius*.5,0.).rgb;
        sampleCol=total*.04;
      }
      return vec4(sampleCol,coverage);
    }
    previous=march;
    march=march*1.21+.085;
  }
  return vec4(0.);
}
vec3 courtReflection(vec3 col,float inv){
  if(Relief_REFLECTION<.5||inv<1e-6)return col;
  vec3 ray=vec3((vUv*2.-1.+uProj.zw)/uProj.xy,-1.);
  vec3 line=uCamRot*ray;
  if(line.y>=-.001)return col;
  vec3 world=uCamPos+line/inv;
  float y=world.y>1.99?2.454:world.y>.76?1.524:0.;
  if(abs(world.y-y)>.005)return col;
  vec4 bounds=y<1.?vec4(-13.,-13.,11.,7.):y<2.?vec4(-17.15,-24.,-1.15,-9.8):vec4(-1.3,-26.,14.,-14.4);
  float t=(y-uCamPos.y)/line.y;
  world=uCamPos+line*t;
  if(any(lessThan(world.xz,bounds.xy))||any(greaterThan(world.xz,bounds.zw)))return col;
  vec2 uv=vec2(world.x-bounds.x,bounds.w-world.z)/4.5;
  vec2 pixel=2.*uTexel/uProj.xy;
  vec3 ax=uCamRot[0]*pixel.x,ay=uCamRot[1]*pixel.y;
  vec2 dx=(ax.xz-line.xz*ax.y/line.y)*vec2(t,-t)/4.5;
  vec2 dy=(ay.xz-line.xz*ay.y/line.y)*vec2(t,-t)/4.5;
  Slab s=stoneAt(world,uCamPos-world,uv,dx,dy,false);
  if(s.gloss<.001)return col;
  vec3 incoming=normalize(line);
  vec3 bounce=reflect(incoming,s.bump);
  float occlusion=clamp(1.-(1.-s.openSky)*Relief_REFLECTION_SKY_FALLOFF,0.,1.);
  vec3 env=mix(stoneRim,stoneSky,smoothstep(.02,.77,bounce.y))*occlusion*occlusion;
  vec4 scene=vec4(0.);
  if(Relief_REFLECTION>1.5&&Relief_REFLECTION_SPECULAR>.5&&bounce.y>.015){
    scene=courtTrace(ray*t+transpose(uCamRot)*s.bump*.045,transpose(uCamRot)*bounce,s.gloss);
  }
  float grazing=pow(1.-clamp(dot(-incoming,s.bump),0.,1.),5.);
  vec3 f0=mix(vec3(s.f0),mix(vec3(.82,.59,.33),s.albedo,Relief_ALBEDO_METAL),s.metal);
  vec3 fresnel=mix(f0,vec3(1.),grazing);
  float q=s.gloss*s.gloss;
  float strength=Relief_ADVANCED_MATERIALS>.5?q/(2.-q):s.gloss;
  vec3 weight=clamp(fresnel*strength*s.ao*s.ao,0.,1.);
  return mix(col,mix(env,scene.rgb,scene.a),weight);
}`;function A(c,p){const l=new P(c,p,p);return l.wrapS=l.wrapT=O,l.generateMipmaps=!0,l.minFilter=I,l.magFilter=F,l.needsUpdate=!0,l}function ne(c,p,l){let u,f;if(c.traverse(o=>{M(o)&&(u=o),o.isDirectionalLight&&(!f||o.intensity>f.intensity)&&(f=o)}),!u)throw Error("Missing shrine court");const i=u.material,e={stoneNormal:{value:null},stoneSpec:{value:null},stoneBase:{value:i.map},stoneClock:{value:0},stoneSize:{value:i.map.image.width},uStoneCamera:{value:new D},stoneKey:{value:new z},stoneSky:{value:new b},stoneRim:{value:new b}};for(const o of R)e["Relief_"+o]={value:0};let s,n,g;function S(o){const{width:a,height:d}=i.map.image,t=document.createElement("canvas");t.width=a,t.height=d;const m=t.getContext("2d");m.drawImage(i.map.image,0,0);const r=k(m.getImageData(0,0,a,d).data,a,o);e.stoneNormal.value=A(r.normal,a),e.stoneSpec.value=A(r.spec,a),g=o}function h(){var o,a;(o=e.stoneNormal.value)==null||o.dispose(),(a=e.stoneSpec.value)==null||a.dispose(),e.stoneNormal.value=e.stoneSpec.value=null,g=void 0}function y(){n&&(u.material=i,n.dispose(),s==null||s.dispose(),n=s=null,h())}function w(o,a,d){const t=p();if(!t.enabled||!t.reliefActive){y();return}if(!n){n=i.clone();const v=i.onBeforeCompile;n.onBeforeCompile=(x,T)=>{v.call(i,x,T),Object.assign(x.uniforms,e),x.fragmentShader=`uniform mat3 uStoneCamera;
`+G(x.fragmentShader)},n.customProgramCacheKey=()=>i.customProgramCacheKey()+"-shrine-slab-v1",u.material=n}const m=t.Relief_ADVANCED_MATERIALS?!!t.Relief_MATERIAL_FORMAT:void 0;m!==g&&(h(),m!==void 0&&S(m));for(const v of R)e["Relief_"+v].value=Number(t["Relief_"+v]);const r=U(a.profile,a.current.minute),C=e.stoneSky.value,_=e.stoneRim.value;C.set(r.a.top).lerp(_.set(r.b.top),r.t),_.set(r.a.horizon).lerp(new b(r.b.horizon),r.t);const E=e.stoneKey.value;f?E.subVectors(f.position,f.target.position).normalize():E.set(-.5,.6,-.62).normalize(),e.uStoneCamera.value.setFromMatrix4(o.matrixWorld),e.stoneClock.value=d,t.Relief_REFLECTION&&(t.Relief_ADVANCED_MATERIALS||t.Relief_GENERATED_SPECULAR)?s??(s=H(l,q,"if(i0>.00001)col=courtReflection(col,i0);",e)):s&&(s.dispose(),s=null)}return{prepare:w,dispose:y,get composite(){return s}}}export{ne as shrineRelief};
