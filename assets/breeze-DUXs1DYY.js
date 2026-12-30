import{w as P,V as z,as as Y,dO as F,b5 as q,b8 as U,O as R,H as K,av as B,$ as G,o as X,D as V,aN as Q,aO as $}from"./index-CIm68akk.js";import{g as k,b as J}from"./breezeBeds-CjA6JeFN.js";import{g as Z}from"./breezeMotion-CHNR_kkE.js";import{s as ee}from"./stormColumns-DesBGT7F.js";import{s as te}from"./stormCycle-B8mdaL2l.js";import{w as ae,t as ne,a as oe}from"./trellisMotion-BtEuoKZE.js";import{l as re}from"./sceneHours-BmMCDglZ.js";import"./tick-Bskt9D3F.js";function ie(v,{plant:b,point:r,rod:e,band:S},T){if(v==="ITT")return;const i=(u,d,a)=>new z(u,d,a),A=2*Math.PI;function s(u,d){b(u,T(d.x,d.z),()=>0,d)}if(v==="EP"){const u=i(.46,.37,.13);s(12,u);const d=i(.46,.97,.13);e(u,d,.022,.012,8671540),s(13,d),e(i(.46,.88,.055),i(.46,1.08,.055),.1,.1,16751145),s(10,d);for(let a=-2;a<=2;a++)for(let n=-2;n<=2;n++){if(Math.abs(n+a)>2)continue;const t=.46+.089*(n+.5*a),_=.97+.077*a,l=new P((n-a)%2?16752939:14972944);for(const[o,h,c,f]of[[0,.19,.041,.191],[.041,.191,.043,.221],[.043,.221,.051,.221],[.051,.221,.051,.149],[.051,.149,0,.149]])for(let x=0;x<=6;x++){const y=A*(x+.5)/6,g=(w,M)=>i(t+w*Math.cos(y),_+w*Math.sin(y),M),m=r(g(o,h),l,o===.043?1.32:.68);r(g(c,f),l,c===.051?1.15:.89),x&&S(m-2,m-1,m,m+1)}}for(const[a,n]of[[-.27,.86],[.02,.67],[-.52,.63]]){const t=i(a,n,.22);s(12,t),e(i(a,.37,.22),t,.008,.006,4681324),s(9,t);for(let _=0;_<6;_++){const l=A*_/6,o=(c,f,x)=>i(a+c*Math.cos(l)-f*Math.sin(l),n+c*Math.sin(l)+f*Math.cos(l),.22+x),h=new P(_%2?11528959:7260159);for(const c of[-1,1])for(let f=0;f<=8;f++){const x=f/8,y=.04*Math.sin(Math.PI*x),g=.165*x,m=r(o(g,c*y,.068*x),h,.55+.42*x);r(o(g,0,.068*x+.52*y),h,1.25),f&&S(m-2,m-1,m,m+1)}}}return}for(const[u,d,a,n]of[[-.46,1.01,.36,.18],[.39,.8,.42,.135],[.55,1,.27,.087]]){const t=i(u,d,a);s(12,t),e(t,i(u-.065,.18,a),.003,.007,6771765),e(i(u,d-n*.42,a),i(u,d+n*.43,a),n*.075,n*.047,6041907),s(11,t);for(const _ of[-1,1]){e(i(u,d+n*.4,a),i(u+.23*n*_,d+n*.73,a),.002,.001,3482152);for(const l of[-1,1])for(let o=0;o<10;o++){const h=new P([4269113,16759642,14705974,16763225,6237239][o%5]);for(let c=0;c<=9;c++){let f=function(y){const g=y*.128-.22,m=c/9,w=n*m*(l<0?.69:1)*(.86+.18*Math.sin(g*3.14));return i(u+_*Math.cos(g)*w,d+l*(Math.sin(g)*w+n*.12),a+.33*w)};const x=r(f(o),h,c===9?.2:1);r(f(o+1),h,c===9?.2:.82),c&&S(x-2,x-1,x,x+1)}}}}}const se=`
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
`,le=se+`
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
`;function ce(v,b,r){Object.assign(v.uniforms,r),v.vertexShader=`varying vec3 waxSite,waxTag;
`+v.vertexShader.replace("#include <project_vertex>",`
    waxSite=(modelMatrix*vec4(transformed,1.)).xyz;
    waxTag=garden;
    #include <project_vertex>
  `),v.fragmentShader="#define WAX_"+b+`
`+le+v.fragmentShader.replace("#include <lights_fragment_end>",`
      #include <lights_fragment_end>
      waxLighting(diffuseColor.rgb,normal*mat3(viewMatrix),reflectedLight.directDiffuse,reflectedLight.indirectDiffuse);
    `)}function fe(v,b,r){const e=S=>Number(b["Waxwork_"+S]??0);return v==="EP"?[[e("SSS_STRENGTH"),e("BETTER_LABPBR_SSS"),e("SKYLIGHT_SSS"),e("BLOCKLIGHT_SSS")],[e("SSS_SNOW_ICE"),e("SSS_HONEYCOMB"),0,0],[0,r,0,0]]:v==="BL"?[[e("SSS_TYPE"),e("sss_density_multiplier"),e("sss_absorbance_multiplier"),e("LabSSS_Curve")],[e("MISC_BLOCK_SSS"),e("MOB_SSS"),e("Ambient_SSS"),e("ambientsss_brightness")],[e("SSS_view"),r,0,0]]:[[e("SSS_QUALITY"),e("SSS_STRENGTH"),e("SSS_STRENGTH_OFFSET"),e("SSS_BRIGHTNESS")],[e("SSS_NORMAL"),0,0,0],[0,r,0,0]]}function xe(v,b,r,e,S){const i=new Y(768,768,{depthTexture:new F(768,768)}),A=new q(-1.9,1.9,1.9,-1.9,.1,6.1),s=new U,u=new R(r,e);u.position.copy(b.position),u.quaternion.copy(b.quaternion),s.add(u);const d=b.localToWorld(new z(0,.86,0)),a=new z,n=b.localToWorld(new z(.46,.98,.055)),t=new P,_=new P,l=new K,o={waxMap:{value:i.depthTexture},waxProjection:{value:l},waxColor:{value:t},waxLight:{value:a},waxBulb:{value:n},waxA:{value:new B},waxB:{value:new B},waxC:{value:new B}};return{compile:h=>ce(h,S,o),update(h,c){const f=re(c.profile,c.current.minute),x=Math.max(0,Math.min(1,.5+Math.sin(f.elevation*Math.PI/180)*6)),y=fe(S,h,x);for(const[m,w]of["waxA","waxB","waxC"].entries())o[w].value.fromArray(y[m]);t.set(f.a.sun).lerp(_.set(f.b.sun),f.t).multiplyScalar(.16+.63*f.power),a.set(.59*Math.sin((f.minute-750)*Math.PI/750),.17+Math.abs(f.elevation)*.029,-1).normalize().applyQuaternion(b.quaternion),A.position.copy(d).addScaledVector(a,3.1),A.lookAt(d),A.updateMatrixWorld(),l.multiplyMatrices(A.projectionMatrix,A.matrixWorldInverse);const g=v.getRenderTarget();try{v.setRenderTarget(i),v.clear(),v.render(s,A)}finally{v.setRenderTarget(g)}},dispose(){s.clear(),i.dispose()}}}function ue(v,b,r,e,S,T,i){const A=ee(b),s=new G,u=new z().fromArray(e.target);A.move(u,s);const a=J(r,w=>{const M=Math.floor((w.x-s.x)*8),E=Math.floor((w.z-s.y)*8),I=A.map.image.data;let N=0;for(let L=-2;L<=2;L++)for(let p=-2;p<=2;p++)I[(E+p)*512+M+L]<w.y+.37&&N++;return .74+.26*N/25},S,T,i?ie:null);A.dispose();const{bed:n,geometry:t}=a,_=new X({vertexColors:!0,side:V,roughness:.73}),l=new Q({depthPacking:$,side:V}),o=i?xe(i,n,t,l,r):null,h=new B,c=new B,f=new B,x=new G,y=new z,g={gardenAir:{value:h},gardenParts:{value:c},gardenStyle:{value:f},gardenWalker:{value:y},gardenWave:{value:x}};S&&Object.assign(g,{streetFlow:{value:new z},linkPlant:{value:new B(0,0,0,0)},linkOverhang:{value:new G},optimiseLeaf:{value:-1}});for(const w of[_,l])w.customProgramCacheKey=()=>"wind-garden-"+r+(S?"-trellis":"")+(w===l?"-depth":o?"-wax":""),w.onBeforeCompile=M=>{Object.assign(M.uniforms,g);const E="#define GARDEN_"+r+`
`+(w===l?`#define GARDEN_DEPTH
`:""),I=S?"trellisShift(site,(modelMatrix*vec4(gardenRoot,1.)).xyz)":"gardenShift(site)";M.vertexShader=E+Z+(S?ne:"")+M.vertexShader.replace("#include <begin_vertex>",`
        vec3 site=(modelMatrix*vec4(position,1.)).xyz;
        vec3 transformed=position+${I}*mat3(modelMatrix);
        #if defined(GARDEN_BSL) && defined(GARDEN_DEPTH)
          if(garden.x==2.&&gardenStyle.w<0.)transformed=vec3(0.);
        #endif
      `),w!==l&&(M.vertexShader=`varying float upCrop;
`+M.vertexShader.replace("#include <project_vertex>",`
        upCrop=garden.x==2.?gardenStyle.w:0.;
        #include <project_vertex>
      `),M.fragmentShader=`varying float upCrop;
`+M.fragmentShader.replace("#include <normal_fragment_maps>",`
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
        `),S&&oe(M),o==null||o.compile(M))};const m=new R(t,_);return m.name="Garden leaves",m.customDepthMaterial=l,m.castShadow=m.receiveShadow=!0,n.add(m),v.add(n),{air:h,parts:c,style:f,wave:x,walker:y,uniforms:g,extended:S,lightPass:o,dispose(){o==null||o.dispose(),n.removeFromParent(),a.dispose();for(const w of[t,_,l])w.dispose()}}}function _e(v,b,r,e,S,T=!1,i=null){const A=k(r,!1,T);let s,u,d,a;function n(){s&&(s.dispose(),s=u=null,S.invalidate(2))}return{shot:A,overhead:k(r,!0,T),dispose:n,update(t,_,l,o,h,c,f,x){var W;const y=!!(t.waxworkActive&&i&&x),g=!!t.trellisActive;if(!t.enabled||!t.breezeActive&&!g&&!y){n();return}s&&(g!==s.extended||y!==!!s.lightPass)&&n(),s??(s=ue(v,b,r,A,g,T,y?i:null));const{air:m,parts:w,wave:M,style:E,walker:I}=s,N=c?1.25:_;if(u===t&&d===l&&a===N&&(c||I.equals(h.position)))return;u=t,d=l,a=N;const L=t.downpourActive?te(e,t,l,Date.UTC(o.getFullYear(),o.getMonth(),o.getDate())/864e5,h.position.y):null,p=t.breezeActive?t:{Breeze_WAVING_LILY_PAD:!0,Breeze_INTERACTIVE_FOLIAGE:!0},j=L?r==="ITT"?L.wet:L.rain:p.Breeze_weather??0;m.set(N,j,Math.min(1,Math.max(0,(Math.cos((l-750)*Math.PI/720)+.1)/.6)),+(p.Breeze_SHADOW_WAVING_PLANTS??!0));const O=p.Breeze_WAVY_PLANTS??p.Breeze_WAVING_PLANTS??!0;if(w.set(+(p.Breeze_WAVING_LILYPAD??p.Breeze_WAVING_LILY_PAD??!1),+(p.Breeze_WAVING_CROPS??p.Breeze_WAVING_CROP??p.Breeze_WAVING_SUGAR_CANE??O),+(g||(p.Breeze_WAVING_VINE??p.Breeze_WAVING_VINES??!1)),+O),M.set(p.Breeze_WAVY_STRENGTH??1,p.Breeze_WAVY_SPEED??1),E.set(+(p.Breeze_NO_WAVING_INDOORS??!1),(p.Breeze_WAVING_I_RAIN_MULT??100)*.01,+!!p.Breeze_INTERACTIVE_FOLIAGE,r==="BSL"?(p.Breeze_NORMAL_PLANTS?2:1)*(p.Breeze_SHADOW_VEGETATION?1:-1):0),g){const D=s.uniforms;if(D.optimiseLeaf.value=t.Trellis_LEAF_SHADOW_OPTIMISATION_DEFINE===1?m.z:-1,r==="EP"){D.streetFlow.value.fromArray(ae(f,c));const C=H=>+!!(t.Trellis_MCWIND_USER&&t["Trellis_MCWIND_"+H]);D.linkPlant.value.set(C("LILY_PAD"),C("STALKS"),C("VINES"),C("FOLIAGE")),D.linkOverhang.value.set(C("LEAVES"),C("PENDANTS"))}}c?I.set(1e4,0,1e4):I.copy(h.position),(W=s.lightPass)==null||W.update(t,x),S.invalidate()}}}export{_e as breeze};
