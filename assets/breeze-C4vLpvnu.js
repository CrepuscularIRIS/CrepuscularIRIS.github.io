import{a7 as E,V as k,a2 as H,dl as Y,a$ as F,b2 as U,v as O,a8 as X,a9 as L,a6 as D,n as K,ad as R,aC as Q,aD as $}from"./index-wv5RTnng.js";import{g as q,b as J}from"./breezeBeds-CeEmhSBb.js";import{s as Z}from"./stormColumns-C1S7Awib.js";import{s as ee}from"./stormCycle-DLZSJ31r.js";import{w as te,t as ae,a as ne}from"./trellisMotion-BtEuoKZE.js";import{l as re}from"./sceneHours-BmMCDglZ.js";import"./tick-BCSVfEC_.js";const ie=`
attribute vec3 garden;
uniform vec4 gardenAir; // seconds, rain, daylight, shadow motion
uniform vec4 gardenParts; // pads, stalks, vines, ground foliage
uniform vec4 gardenStyle; // roof test, rain ratio, interaction, upward normals
uniform vec3 gardenWalker;
uniform vec2 gardenWave;
const float gardenTau=6.28318530718;
float gardenHash(vec2 x){
  vec3 q=fract(vec3(x,x.x)*.1031);
  q+=dot(q,q.yzx+33.33);
  return fract(q.z*(q.x+q.y));
}
float gardenNoise(vec2 v){
  vec2 f=fract(v),i=floor(v);
  f=f*f*(3.-2.*f);
  vec2 x=vec2(1.,0.);
  vec2 a=mix(vec2(gardenHash(i),gardenHash(i+x.yx)),vec2(gardenHash(i+x),gardenHash(i+1.)),f.x);
  return mix(a.x,a.y,f.y);
}
vec3 monsoon(vec3 p,float time){
  vec3 q=vec3(p.x,p.y*.5,p.z);
  float t=time*170.;
  vec3 drift=sin(t*vec3(.0127,.0089,.0114));
  float a=q.x-q.z;
  vec3 arg=vec3(a+q.y,q.x,q.y-a)+drift.yzx+drift.zxy+vec3(.0224,.0015,.0063)*t;
  return sin(arg)*vec3(.012,0.,.032)*(1.+sin(q.x+q.y+t*.0027));
}
vec3 tidalGarden(vec3 p,float t,float sky,float rain){
  float exposed=mix(1.,clamp((sky-.87)*10.,0.,1.),gardenStyle.x);
  if(garden.x==1.){
    vec2 w=sin(vec2(4.2,3.)*t+vec2(.98,.7)*p.x-vec2(1.96,1.4)*p.z);
    return vec3(0.,.0125*exposed*(w.x+w.y),0.);
  }
  float ratio=gardenStyle.y;
  vec3 bend=monsoon(p,t);
  if(ratio>1.)bend=mix(bend,monsoon(p,t*ratio),rain);
  bend*=mix(1.,ratio,rain)*exposed;
  if(garden.x==2.)return .75*bend;
  if(gardenStyle.z>.5){
    vec3 d=p+bend-gardenWalker;
    float span=length(d);
    float near=max(0.,5./max(2.,length(d*vec3(8.,2.,8.)-vec3(0.,2.,0.)))-.625);
    float fade=clamp(2./max(.001,span)-1.,0.,1.);
    bend.xz+=d.xz*near*fade*(garden.x==6.?1.:2.);
  }
  return bend;
}
vec3 shoreGarden(vec3 p,float t,float sky,float rain){
  bool ivy=garden.x==3.;
  #ifdef GARDEN_LUX
    float multiplier=sky*sky*sky*mix(.4+.6*gardenAir.z,1.,rain)*(1.+rain);
    if(garden.x==1.){
      vec2 q=vec2(.7,.5)*t+p.x*vec2(.14,.10)+p.z*vec2(.07,.2);
      vec2 w=sin(q*gardenTau);
      return vec3(0.,.025*multiplier*(w.x+w.y),0.);
    }
    float tempo=ivy?1.25:1.15;
  #else
    float multiplier=1.;
    float tempo=ivy?1.25:1.;
  #endif
  vec3 cell=.35*p+t*tempo;
  vec3 v=vec3(gardenNoise(cell.yz),gardenNoise(cell.xz+.333),gardenNoise(cell.xy+.667))-.5;
  v*=ivy?vec3(.06):vec3(.15,.06,.15);
  #ifdef GARDEN_LUX
    v*=multiplier*.4;
  #else
    if(!ivy){
      vec3 delta=p-gardenWalker+vec3(0.,.62,0.);
      v+=delta*vec3(1.,.25,1.)*max(0.,2./max(1.,length(delta*vec3(4.,2.,4.)))-.35);
    }
  #endif
  return v;
}
vec3 mapleGarden(vec3 p,float t,float sky){
  float w=48.*3.14159265*gardenWave.y*t;
  float a=.065*gardenWave.x*(.72+.5*sin(t+.005*(p.x+p.y+p.z)));
  if(garden.x==5.)return a*sky*vec3(1.,.2,1.)*sin(vec3(.0063,.0224,.0015)*w*1.5-p);
  vec2 d=a*max(.5,sky)*(.1+sin(4.*w*vec2(.0063,.0015)-p.xz+.05*p.y));
  return vec3(d.x,-length(d),d.y);
}
vec3 wildGrain(vec3 p,float t,float sky,float rain){
  float weight=pow(clamp(sky*1.5-.5,0.,1.),4.);
  if(garden.x==2.){
    float tick=t*3.14159265;
    vec2 slow=3.*sin(tick/vec2(12.2,15.2))-1.5;
    float phase=(2.*(p.x+p.z)+slow.x+slow.y)*.1;
    float a=.004+.024*sin(tick/28.+p.x+p.z);
    vec3 d=vec3(1.,0.,1.)*sin(tick/2.8+phase)*a;
    vec2 fast=3.*sin(tick/vec2(4.48,5.68))-1.5;
    float b=(.015+.005*sin(tick/28.+.5*(p.x+p.y)))*(1.+2.*rain);
    vec2 swing=sin(tick/.72+1.6*(fast.x+fast.y+vec2(2.*p.z)));
    d+=b*vec3(swing.x,sin(tick/.44+fast.x+fast.y+2.*(p.x+p.z))/3.,swing.y);
    return weight*d;
  }
  vec2 seed=p.xz/6.;
  float x=p.x+sin(.5*p.z)+5.*gardenNoise(seed);
  float f=gardenNoise(p.xz-vec2(t/3.,0.));
  float gust=gardenNoise((p.xz*vec2(2.,8.)-vec2(t*15.,0.))*.1);
  gust=mix(.85,1.,rain)*mix(mix(gust*gust,gust,rain),.5,.25*rain);
  vec2 mild=sin(t*vec2(5.5,5.9732)-x*vec2(1.1,1.174)+vec2(21.*f,0.))*vec2(5.,1.)+vec2(5.,0.);
  vec2 strong=sin(t*vec2(8.,6.732)-x*vec2(.9,1.274)+vec2(13.,1.)*f)*vec2(15.,6.)+vec2(15.,0.);
  vec2 q=radians(2.*mix(mild*clamp(2.*gust,.2,1.),strong,clamp(2.*gust-1.,0.,1.)));
  return .5*weight*vec3(sin(q.x),cos(q.x+q.y)-1.,sin(q.y));
}
vec3 gardenShift(vec3 p){
  float part=garden.x==1.?gardenParts.x:garden.x==2.?gardenParts.y:garden.x==3.?gardenParts.z:gardenParts.w;
  if(part==0.||garden.y==0.)return vec3(0.);
  #ifdef GARDEN_DEPTH
    if(gardenAir.w==0.)return vec3(0.);
  #endif
  float t=gardenAir.x,sky=garden.z,rain=gardenAir.y;
  #if defined(GARDEN_LUX) || defined(GARDEN_BSL)
    vec3 d=shoreGarden(p,t,sky,rain);
  #elif defined(GARDEN_BL)
    vec3 d=mapleGarden(p,t,sky);
  #elif defined(GARDEN_ITT)
    vec3 d=wildGrain(p,t,sky,rain);
  #else
    vec3 d=tidalGarden(p,t,sky,rain);
  #endif
  return garden.y*d;
}
`;function oe(w,{plant:b,point:i,rod:e,band:y},T){if(w==="ITT")return;const o=(x,v,a)=>new k(x,v,a),_=2*Math.PI;function s(x,v){b(x,T(v.x,v.z),()=>0,v)}if(w==="EP"){const x=o(.46,.37,.13);s(12,x);const v=o(.46,.97,.13);e(x,v,.022,.012,8671540),s(13,v),e(o(.46,.88,.055),o(.46,1.08,.055),.1,.1,16751145),s(10,v);for(let a=-2;a<=2;a++)for(let n=-2;n<=2;n++){if(Math.abs(n+a)>2)continue;const t=.46+.089*(n+.5*a),S=.97+.077*a,c=new E((n-a)%2?16752939:14972944);for(const[r,h,l,f]of[[0,.19,.041,.191],[.041,.191,.043,.221],[.043,.221,.051,.221],[.051,.221,.051,.149],[.051,.149,0,.149]])for(let d=0;d<=6;d++){const A=_*(d+.5)/6,g=(u,z)=>o(t+u*Math.cos(A),S+u*Math.sin(A),z),p=i(g(r,h),c,r===.043?1.32:.68);i(g(l,f),c,l===.051?1.15:.89),d&&y(p-2,p-1,p,p+1)}}for(const[a,n]of[[-.27,.86],[.02,.67],[-.52,.63]]){const t=o(a,n,.22);s(12,t),e(o(a,.37,.22),t,.008,.006,4681324),s(9,t);for(let S=0;S<6;S++){const c=_*S/6,r=(l,f,d)=>o(a+l*Math.cos(c)-f*Math.sin(c),n+l*Math.sin(c)+f*Math.cos(c),.22+d),h=new E(S%2?11528959:7260159);for(const l of[-1,1])for(let f=0;f<=8;f++){const d=f/8,A=.04*Math.sin(Math.PI*d),g=.165*d,p=i(r(g,l*A,.068*d),h,.55+.42*d);i(r(g,0,.068*d+.52*A),h,1.25),f&&y(p-2,p-1,p,p+1)}}}return}for(const[x,v,a,n]of[[-.46,1.01,.36,.18],[.39,.8,.42,.135],[.55,1,.27,.087]]){const t=o(x,v,a);s(12,t),e(t,o(x-.065,.18,a),.003,.007,6771765),e(o(x,v-n*.42,a),o(x,v+n*.43,a),n*.075,n*.047,6041907),s(11,t);for(const S of[-1,1]){e(o(x,v+n*.4,a),o(x+.23*n*S,v+n*.73,a),.002,.001,3482152);for(const c of[-1,1])for(let r=0;r<10;r++){const h=new E([4269113,16759642,14705974,16763225,6237239][r%5]);for(let l=0;l<=9;l++){let f=function(A){const g=A*.128-.22,p=l/9,u=n*p*(c<0?.69:1)*(.86+.18*Math.sin(g*3.14));return o(x+S*Math.cos(g)*u,v+c*(Math.sin(g)*u+n*.12),a+.33*u)};const d=i(f(r),h,l===9?.2:1);i(f(r+1),h,l===9?.2:.82),l&&y(d-2,d-1,d,d+1)}}}}}const se=`
float waxPhase(float mu){
  float x=max(0.,1.-mu);
  return exp2(-25.*sqrt(x))+.5*exp(-10.*x);
}
float waxMie(float mu){
  return .0397887333333*(1.+mu*mu)*inversesqrt(pow(1.25-mu,3.));
}
vec3 waxAbsorb(vec3 dye,float coefficient){
  float grey=dot(dye,vec3(.2126,.7152,.0722));
  return exp(-coefficient*max(vec3(0.),grey-dye*vec3(1.,1.1,1.2)));
}
float waxDensity(float kind,float packedBlue,float material){
  if(kind==0.)return 0.;
  float src=kind==1.||(kind==2.&&packedBlue<65.)?255.*material:packedBlue;
  return clamp((src-65.)/190.,0.,1.);
}
vec3 waxAttenuation(vec3 dye,float density,float depth){
  return exp2(-15.*depth/(density*dye+.1));
}
`,ce=se+`
varying vec3 waxSite;
varying vec3 waxTag;
uniform vec4 waxA,waxB,waxC;
uniform vec3 waxLight,waxColor,waxBulb;
uniform sampler2D waxMap;
uniform mat4 waxProjection;
float waxGap(vec3 proj,vec2 delta){
  return max(.00001,proj.z-texture2D(waxMap,proj.xy+delta).r)*6.;
}
vec3 waxLamp(vec3 p){
  vec3 d=p-waxBulb;
  return vec3(.78,.31,.064)/(1.+9.*dot(d,d));
}
vec3 waxCross(vec3 p,vec3 t,vec3 b){
  return .25*(waxLamp(p+t)+waxLamp(p-t)+waxLamp(p+b)+waxLamp(p-b));
}
void waxLighting(vec3 dye,vec3 n,inout vec3 direct,inout vec3 indirect){
  float tag=floor(waxTag.x+.5);
  if(tag==7.||tag==8.||tag==12.)return;
  if(tag==13.){direct=vec3(1.9,.57,.076);return;}
  float sky=waxTag.z;
  vec3 sun=waxLight,eye=cameraPosition-waxSite;
  float mu=clamp(dot(-normalize(eye),sun),-1.,1.);
  vec3 proj=(waxProjection*vec4(waxSite,1.)).xyz*.5+.5;
  float surface=dot(n,sun);
  float tip=clamp(waxTag.y,0.,1.);
  // Synthetic Lab channel with unpainted stems and distinct blade tips.
  float blue=tag==4.||tag>=9.?0.:mix(88.,229.,tip);
  #ifdef WAX_ITT
    float density=clamp((blue-64.)/191.,0.,1.)*waxA.y+waxA.z;
    float fade=clamp((64.-length(eye))*.05-1.,0.,1.);
    if(density==0.||fade==0.)return;
    vec2 rot=vec2(.6,.8);
    float radial=(.12*density+.05)/3.8+1./768.;
    float depth=0.;
    for(int i=0;i<32;i++){
      if(float(i)>=waxA.x)break;
      rot=mat2(-.737369,.67549,-.67549,-.737369)*rot;
      depth+=waxGap(proj,rot*radial*(float(i)+.5)/waxA.x);
    }
    vec3 value=waxAttenuation(dye,density,depth/waxA.x);
    float gain=waxB.x>.5?.15+.5*waxMie(-surface):.2;
    direct*=1.-min(1.,density*fade)*(waxB.x>.5?.4:.5);
    direct+=waxColor*value*(gain*fade*waxA.w);
  #else
    float depth=0.,visible=0.;
    for(int i=0;i<8;i++){
      float a=float(i)*2.399963;
      float gap=waxGap(proj,vec2(cos(a),sin(a))*(.002+.00055*float(i)));
      depth+=.125*gap;
      visible+=.125*(1.-smoothstep(.002,.032,gap));
    }
    #ifdef WAX_BL
      float material=tag==11.?waxB.y*.75:tag==4.?waxB.x*.5:tag==5.?.85:.75;
      float strength=waxDensity(waxA.x,blue,material);
      float d=max(exp(-7.*min(1.,depth*waxA.y/(.0001+2.*strength))),pow(visible,2.5-2.*strength));
      float weight=pow(strength,waxA.w);
      vec3 col=waxAbsorb(dye,(20.-19.*d)*waxA.z);
      vec3 scatter=d*col*weight*(1.+6.*waxPhase(mu));
      if(waxC.x>.5){
        direct=vec3(0.);
        indirect=vec3(.01);
      }
      vec3 pigment=waxC.x>.5?vec3(1.):dye;
      direct=max(direct,waxColor*scatter*(waxC.x>.5?1.:.34)*sky*pigment);
      if(waxB.z>.5&&strength>0.){
        float haze=clamp((1.-sky*.84+.35*depth)*waxA.y,0.,1.);
        float pass=1.-pow(haze,.5+strength*2.5);
        vec3 shade=waxAbsorb(dye,(15.-10.*pass)*waxA.z*.01);
        vec3 ambient=vec3(.215,.264,.32)*mix(.2,1.,waxC.y);
        indirect=max(indirect,pass*shade*weight*sky*sky*sky*ambient*waxB.w*pigment);
      }
    #else
      if(waxA.x==0.)return;
      bool lab=waxA.y>.5;
      float amount=lab?clamp((blue-64.)/191.,0.,1.):0.;
      bool ice=tag==9.&&waxB.x>.5,honey=tag==10.&&waxB.y>.5;
      if(ice||honey)amount=.84;
      else if(tag<=6.)amount=max(amount,.31+.22*tip);
      if(amount<=0.)return;
      if(ice)dye*=mix(vec3(1.),vec3(.76,.8,.84),waxC.y);
      vec3 tint=normalize(dye+.00001)*1.2;
      float back=clamp(.5-.5*surface,0.,1.);
      float fade=smoothstep(0.,16.,58.667-length(eye));
      float path=exp(-depth*7./(.16+amount));
      vec3 transmit=tint*amount*(.07+.5*back);
      if(lab&&blue>=65.){
        float lobe=pow(.5+.5*mu,16.);
        vec3 col=mix(mix(tint,vec3(1.),path),vec3(2.5),lobe);
        transmit+=col*sqrt(amount)*(1.-visible*max(0.,surface))*fade;
        transmit+=tint*.6*amount*pow(max(mu,0.),10.)*fade;
      }
      direct+=waxColor*transmit*path*.41;
      if(lab||waxA.z>.5){
        float look=pow(.5-.5*normalize(eye).y,2.);
        indirect+=vec3(.21,.28,.37)*tint*amount*pow(sky,8.)*(.5-.25*n.y)*(2.-pow(1.-look,2.))*mix(.15,1.,waxC.y);
      }
      if(lab||waxA.w>.5){
        vec3 t=normalize(cross(n,abs(n.y)<.98?vec3(0.,1.,0.):vec3(1.,0.,0.)))*.13;
        vec3 b=cross(n,t);
        vec3 front=waxCross(waxSite+n*.165,t,b),rear=waxCross(waxSite-n*.165,t,b);
        vec3 lit=max(vec3(0.),rear-front)+.3*front;
        float lum=dot(lit,vec3(.2126,.7152,.0722));
        indirect+=mix(vec3(lum),lit,.55)*tint*(amount*mix(2.2,1.3,min(1.,lum)));
      }
    #endif
  #endif
}
`;function le(w,b,i){Object.assign(w.uniforms,i),w.vertexShader=`varying vec3 waxSite,waxTag;
`+w.vertexShader.replace("#include <project_vertex>",`
    waxSite=(modelMatrix*vec4(transformed,1.)).xyz;
    waxTag=garden;
    #include <project_vertex>
  `),w.fragmentShader="#define WAX_"+b+`
`+ce+w.fragmentShader.replace("#include <lights_fragment_end>",`
      #include <lights_fragment_end>
      waxLighting(diffuseColor.rgb,normal*mat3(viewMatrix),reflectedLight.directDiffuse,reflectedLight.indirectDiffuse);
    `)}function fe(w,b,i){const e=y=>Number(b["Waxwork_"+y]??0);return w==="EP"?[[e("SSS_STRENGTH"),e("BETTER_LABPBR_SSS"),e("SKYLIGHT_SSS"),e("BLOCKLIGHT_SSS")],[e("SSS_SNOW_ICE"),e("SSS_HONEYCOMB"),0,0],[0,i,0,0]]:w==="BL"?[[e("SSS_TYPE"),e("sss_density_multiplier"),e("sss_absorbance_multiplier"),e("LabSSS_Curve")],[e("MISC_BLOCK_SSS"),e("MOB_SSS"),e("Ambient_SSS"),e("ambientsss_brightness")],[e("SSS_view"),i,0,0]]:[[e("SSS_QUALITY"),e("SSS_STRENGTH"),e("SSS_STRENGTH_OFFSET"),e("SSS_BRIGHTNESS")],[e("SSS_NORMAL"),0,0,0],[0,i,0,0]]}function de(w,b,i,e,y){const o=new H(768,768,{depthTexture:new Y(768,768)}),_=new F(-1.9,1.9,1.9,-1.9,.1,6.1),s=new U,x=new O(i,e);x.position.copy(b.position),x.quaternion.copy(b.quaternion),s.add(x);const v=b.localToWorld(new k(0,.86,0)),a=new k,n=b.localToWorld(new k(.46,.98,.055)),t=new E,S=new E,c=new X,r={waxMap:{value:o.depthTexture},waxProjection:{value:c},waxColor:{value:t},waxLight:{value:a},waxBulb:{value:n},waxA:{value:new L},waxB:{value:new L},waxC:{value:new L}};return{compile:h=>le(h,y,r),update(h,l){const f=re(l.profile,l.current.minute),d=Math.max(0,Math.min(1,.5+Math.sin(f.elevation*Math.PI/180)*6)),A=fe(y,h,d);for(const[p,u]of["waxA","waxB","waxC"].entries())r[u].value.fromArray(A[p]);t.set(f.a.sun).lerp(S.set(f.b.sun),f.t).multiplyScalar(.16+.63*f.power),a.set(.59*Math.sin((f.minute-750)*Math.PI/750),.17+Math.abs(f.elevation)*.029,-1).normalize().applyQuaternion(b.quaternion),_.position.copy(v).addScaledVector(a,3.1),_.lookAt(v),_.updateMatrixWorld(),c.multiplyMatrices(_.projectionMatrix,_.matrixWorldInverse);const g=w.getRenderTarget();try{w.setRenderTarget(o),w.clear(),w.render(s,_)}finally{w.setRenderTarget(g)}},dispose(){s.clear(),o.dispose()}}}function xe(w,b,i,e,y,T,o){const _=Z(b),s=new D,x=new k().fromArray(e.target);_.move(x,s);const a=J(i,u=>{const z=Math.floor((u.x-s.x)*8),G=Math.floor((u.z-s.y)*8),N=_.map.image.data;let B=0;for(let M=-2;M<=2;M++)for(let m=-2;m<=2;m++)N[(G+m)*512+z+M]<u.y+.37&&B++;return .74+.26*B/25},y,T,o?oe:null);_.dispose();const{bed:n,geometry:t}=a,S=new K({vertexColors:!0,side:R,roughness:.73}),c=new Q({depthPacking:$,side:R}),r=o?de(o,n,t,c,i):null,h=new L,l=new L,f=new L,d=new D,A=new k,g={gardenAir:{value:h},gardenParts:{value:l},gardenStyle:{value:f},gardenWalker:{value:A},gardenWave:{value:d}};y&&Object.assign(g,{streetFlow:{value:new k},linkPlant:{value:new L(0,0,0,0)},linkOverhang:{value:new D},optimiseLeaf:{value:-1}});for(const u of[S,c])u.customProgramCacheKey=()=>"wind-garden-"+i+(y?"-trellis":"")+(u===c?"-depth":r?"-wax":""),u.onBeforeCompile=z=>{Object.assign(z.uniforms,g);const G="#define GARDEN_"+i+`
`+(u===c?`#define GARDEN_DEPTH
`:""),N=y?"trellisShift(site,(modelMatrix*vec4(gardenRoot,1.)).xyz)":"gardenShift(site)";z.vertexShader=G+ie+(y?ae:"")+z.vertexShader.replace("#include <begin_vertex>",`
        vec3 site=(modelMatrix*vec4(position,1.)).xyz;
        vec3 transformed=position+${N}*mat3(modelMatrix);
        #if defined(GARDEN_BSL) && defined(GARDEN_DEPTH)
          if(garden.x==2.&&gardenStyle.w<0.)transformed=vec3(0.);
        #endif
      `),u!==c&&(z.vertexShader=`varying float upCrop;
`+z.vertexShader.replace("#include <project_vertex>",`
        upCrop=garden.x==2.?gardenStyle.w:0.;
        #include <project_vertex>
      `),z.fragmentShader=`varying float upCrop;
`+z.fragmentShader.replace("#include <normal_fragment_maps>",`
          #include <normal_fragment_maps>
          if(abs(upCrop)>1.5)normal=mat3(viewMatrix)*vec3(0.,1.,0.);
        `).replace("#include <lights_fragment_end>",`
          #include <lights_fragment_end>
          if(abs(upCrop)==1.)reflectedLight.indirectDiffuse*=1.8;
          #if NUM_DIR_LIGHTS > 0
            vec3 sun=directionalLights[0].direction;
            float scatter=pow(max(0.,dot(sun,-normalize(vViewPosition))),3.);
            reflectedLight.directDiffuse+=directionalLights[0].color*diffuseColor.rgb*(.03+.36*scatter)*max(0.,-dot(normal,sun))*vec3(1.,.82,.42);
          #endif
        `),y&&ne(z),r==null||r.compile(z))};const p=new O(t,S);return p.name="Garden leaves",p.customDepthMaterial=c,p.castShadow=p.receiveShadow=!0,n.add(p),w.add(n),{air:h,parts:l,style:f,wave:d,walker:A,uniforms:g,extended:y,lightPass:r,dispose(){r==null||r.dispose(),n.removeFromParent(),a.dispose();for(const u of[t,S,c])u.dispose()}}}function he(w,b,i,e,y,T=!1,o=null){const _=q(i,!1,T);let s,x,v,a;function n(){s&&(s.dispose(),s=x=null,y.invalidate(2))}return{shot:_,overhead:q(i,!0,T),dispose:n,update(t,S,c,r,h,l,f,d){var W;const A=!!(t.waxworkActive&&o&&d),g=!!t.trellisActive;if(!t.enabled||!t.breezeActive&&!g&&!A){n();return}s&&(g!==s.extended||A!==!!s.lightPass)&&n(),s??(s=xe(w,b,i,_,g,T,A?o:null));const{air:p,parts:u,wave:z,style:G,walker:N}=s,B=l?1.25:S;if(x===t&&v===c&&a===B&&(l||N.equals(h.position)))return;x=t,v=c,a=B;const M=t.downpourActive?ee(e,t,c,Date.UTC(r.getFullYear(),r.getMonth(),r.getDate())/864e5,h.position.y):null,m=t.breezeActive?t:{Breeze_WAVING_LILY_PAD:!0,Breeze_INTERACTIVE_FOLIAGE:!0},V=M?i==="ITT"?M.wet:M.rain:m.Breeze_weather??0;p.set(B,V,Math.min(1,Math.max(0,(Math.cos((c-750)*Math.PI/720)+.1)/.6)),+(m.Breeze_SHADOW_WAVING_PLANTS??!0));const P=m.Breeze_WAVY_PLANTS??m.Breeze_WAVING_PLANTS??!0;if(u.set(+(m.Breeze_WAVING_LILYPAD??m.Breeze_WAVING_LILY_PAD??!1),+(m.Breeze_WAVING_CROPS??m.Breeze_WAVING_CROP??m.Breeze_WAVING_SUGAR_CANE??P),+(g||(m.Breeze_WAVING_VINE??m.Breeze_WAVING_VINES??!1)),+P),z.set(m.Breeze_WAVY_STRENGTH??1,m.Breeze_WAVY_SPEED??1),G.set(+(m.Breeze_NO_WAVING_INDOORS??!1),(m.Breeze_WAVING_I_RAIN_MULT??100)*.01,+!!m.Breeze_INTERACTIVE_FOLIAGE,i==="BSL"?(m.Breeze_NORMAL_PLANTS?2:1)*(m.Breeze_SHADOW_VEGETATION?1:-1):0),g){const C=s.uniforms;if(C.optimiseLeaf.value=t.Trellis_LEAF_SHADOW_OPTIMISATION_DEFINE===1?p.z:-1,i==="EP"){C.streetFlow.value.fromArray(te(f,l));const I=j=>+!!(t.Trellis_MCWIND_USER&&t["Trellis_MCWIND_"+j]);C.linkPlant.value.set(I("LILY_PAD"),I("STALKS"),I("VINES"),I("FOLIAGE")),C.linkOverhang.value.set(I("LEAVES"),I("PENDANTS"))}}l?N.set(1e4,0,1e4):N.copy(h.position),(W=s.lightPass)==null||W.update(t,d),y.invalidate()}}}export{he as breeze};
