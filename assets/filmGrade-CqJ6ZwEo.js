import{b8 as N,a1 as C,o as E,aH as O,az as I,O as a,z as b,ch as k,b0 as M,t as D,R as L,av as H,V as P,w as A}from"./index-CIm68akk.js";class F extends N{constructor(){super();const e=new C;e.deleteAttribute("uv");const i=new E({side:O}),t=new E,c=new I(16777215,900,28,2);c.position.set(.418,16.199,.3),this.add(c);const T=new a(e,i);T.position.set(-.757,13.219,.717),T.scale.set(31.713,28.305,28.591),this.add(T);const r=new a(e,t);r.position.set(-10.906,2.009,1.846),r.rotation.set(0,-.195,0),r.scale.set(2.328,7.905,4.651),this.add(r);const l=new a(e,t);l.position.set(-5.607,-.754,-.758),l.rotation.set(0,.994,0),l.scale.set(1.97,1.534,3.955),this.add(l);const n=new a(e,t);n.position.set(6.167,.857,7.803),n.rotation.set(0,.561,0),n.scale.set(3.927,6.285,3.687),this.add(n);const d=new a(e,t);d.position.set(-2.017,.018,6.124),d.rotation.set(0,.333,0),d.scale.set(2.002,4.566,2.064),this.add(d);const u=new a(e,t);u.position.set(2.291,-.756,-2.621),u.rotation.set(0,-.286,0),u.scale.set(1.546,1.552,1.496),this.add(u);const f=new a(e,t);f.position.set(-2.193,-.369,-5.547),f.rotation.set(0,.516,0),f.scale.set(3.875,3.487,2.986),this.add(f);const m=new a(e,x(50));m.position.set(-16.116,14.37,8.208),m.scale.set(.1,2.428,2.739),this.add(m);const v=new a(e,x(50));v.position.set(-16.109,18.021,-8.207),v.scale.set(.1,2.425,2.751),this.add(v);const p=new a(e,x(17));p.position.set(14.904,12.198,-1.832),p.scale.set(.15,4.265,6.331),this.add(p);const o=new a(e,x(43));o.position.set(-.462,8.89,14.52),o.scale.set(4.38,5.441,.088),this.add(o);const h=new a(e,x(20));h.position.set(3.235,11.486,-12.541),h.scale.set(2.5,2,.1),this.add(h);const R=new a(e,x(100));R.position.set(0,20,0),R.scale.set(1,.1,1),this.add(R)}dispose(){const e=new Set;this.traverse(i=>{i.isMesh&&(e.add(i.geometry),e.add(i.material))});for(const i of e)i.dispose()}}function x(s){const e=new b;return e.color.setScalar(s),e}function z(){const e=new Uint8Array(262144);let i=716;for(let c=0;c<e.length;c++)i=Math.imul(1664525,i)+1013904223>>>0,e[c]=i>>>24;const t=new k(e,64,64,64);return t.format=M,t.userData.transient=!0,t.minFilter=t.magFilter=D,t.wrapS=t.wrapT=t.wrapR=L,t.needsUpdate=!0,t}const B=`
  uniform highp sampler3D uWeather;
  float airNoise(vec3 p){return textureLod(uWeather,p/64.,0.).r;}
  float airField(vec3 p){
    float a=airNoise(p)*.52 + airNoise(p*2.05+7.2)*.26;
    return a + airNoise(p*4.15-2.8)*.14 + airNoise(p*8.4)*.08;
  }
`,_=`
  ${B}
  uniform vec4 uBank; // threshold, thickness, frequency, drift
  uniform vec3 uKey, uAirTop, uAirRim, uLitCloud, uDarkCloud;
  uniform float uDisc, uWindTime;
  float bank(vec3 p){
    float h=p.y/uBank.y;
    float mask=smoothstep(.0,.17,h)*(1.-smoothstep(.58,1.,h));
    p.xz+=vec2(.003,.001)*uWindTime;
    p.x+=uBank.w;
    p.y*=.82;
    p*=uBank.z;
    float cover=airField(p + .56*airNoise(p*.7));
    cover+=.06*(airNoise(p*18.)-.5)+.028*(airNoise(p*37.)-.5);
    return smoothstep(uBank.x,uBank.x+.19,cover-.17*h*h-.23*(1.-mask))*mask;
  }
  vec3 skyline(vec3 d){
    float mu=max(0.,dot(d,uKey));
    float y=max(.0,d.y);
    vec3 clear=mix(uAirRim,uAirTop,1.-exp(-3.4*y));
    clear+=uLitCloud*uDisc*(pow(mu,10.)*.28+pow(mu,180.)*.55+smoothstep(.99972,.99993,mu)*4.);
    if(y<.025) return clear;
    float stride=uBank.y/(40.*y);
    vec3 p=d*(.94/y)+cameraPosition*.001;
    p.y=0.;
    vec3 sum=vec3(0.);
    float trans=1.;
    for(int i=0;i<40;i++){
      p+=d*stride;
      float rho=bank(p);
      if(rho<.002) continue;
      float tau=12.*(.04*bank(p+.02*uKey)+.08*bank(p+.08*uKey)+.16*bank(p+.2*uKey)
                       +.32*bank(p+.44*uKey)+.56*bank(p+.88*uKey));
      // Higher orders have broader phase functions and shallower effective extinction.
      float primary=exp(-tau)*(.73+.58*pow(mu,7.)+1.15*pow(mu,62.));
      float bounce=.23*exp(-.44*tau)*(1.+.41*mu*mu)+.16*exp(-.17*tau);
      vec3 shadow=uDarkCloud*(.65+.56*p.y/uBank.y);
      vec3 scatter=shadow+(uLitCloud-shadow)*(primary+bounce);
      float a=1.-exp(-rho*stride*10.);
      sum+=trans*a*scatter;
      trans*=1.-a;
      if(trans<.012) break;
    }
    return mix(clear,sum+clear*trans,smoothstep(.025,.21,y));
  }
`;function V(s,e,i,t,c=!1){const[T,r,l,n,d,u,f]=e,m={uWeather:{value:i},uWindTime:t,uAirTop:{value:new A(T)},uAirRim:{value:new A(r)},uLitCloud:{value:new A(l)},uDarkCloud:{value:new A(n)},uKey:{value:new P(...d).normalize()},uDisc:{value:u},uBank:{value:new H(...f)}};c&&(m.uBank.value.x-=.045);const v=new Set;s.traverse(p=>{var h;const o=p.material;if(!(!((h=o==null?void 0:o.uniforms)!=null&&h.uCloudLit)||v.has(o))){if(v.add(o),o.uniforms.uAmp){if(!o.fragmentShader.includes("vec3 sky = skyColor("))return;o.fragmentShader=_+o.fragmentShader.replace("vec3 sky = skyColor(","vec3 sky = skyline(")}else if(o.vertexShader.includes("vDir"))o.vertexShader=o.vertexShader.replace("normalize(position)","normalize(mat3(modelMatrix)*position)"),o.fragmentShader=_+`
        varying vec3 vDir;
        void main(){ gl_FragColor=vec4(skyline(normalize(vDir)),1.); }
      `,p.renderOrder=900;else return;Object.assign(o.uniforms,m)}})}const W=`
  #ifndef MARINE_VOLUME
    uniform highp sampler3D uCloudField;
  #endif
  uniform float uUpperTime;
  #if defined(WEATHER_DECK) && !defined(MARINE_VOLUME)
    uniform float uCloudStudy;
  #endif
  float veilNoise(vec3 q) { return textureLod(uCloudField,q/64.,0.).r; }
  float veilField(vec3 q) {
    return .52*veilNoise(q)+.27*veilNoise(q*2.11+8.)+
           .145*veilNoise(q*4.37-4.)+.065*veilNoise(q*9.31);
  }
  uniform vec4 uOptics;
  uniform float uHalo;
  // A 22 degree ice halo. The red edge is on the inside. Near the
  // horizon the two parhelia lie on the light's circle of elevation.
  vec3 halo(vec3 d, vec3 light) {
    float cosA=dot(d,light);
    if (cosA<.78 || cosA>.986) return vec3(0.);
    float a=acos(cosA);
    vec3 z=(vec3(a)-vec3(.378,.388,.397))/vec3(.011,.014,.017);
    float limb=exp(-abs(a-.397)*24.);
    float dogs=exp(-abs(d.y-light.y)*52.)*(1.-smoothstep(.32,.67,light.y));
    return uOptics.x*uHalo*(exp(-z*z)*(.22+.93*dogs)+.18*limb);
  }
  #ifdef COAST_NIGHT
    uniform float uStarlight, uTwinkle, uGalaxy, uFold;
    // A soft second curtain under the main folds. Wrap around the sky
    // using unit directions, not discontinuous longitude coordinates.
    vec3 ribbons(vec3 d) {
      if (uAurora<.001 || d.y>.83 || uFold<=0.) return vec3(0.);
      vec2 q=d.xz/max(length(d.xz),.001);
      float fold=skyFbm(q*3.3+uAuroraSeed+vec2(.018*uUpperTime,0.));
      float y=d.y-.18-.29*fold-.037*sin(q.x*18.+fold*7.);
      float fibres=skyNoise(q*135.+fold*8.+.026*uUpperTime);
      float amp=(.24+.85*fibres*fibres)*exp(-max(y,0.)*9.)*smoothstep(-.048,.008,y);
      vec3 tint=mix(uAuroraLow,uAuroraTop,smoothstep(-.04,.22,y));
      return tint*amp*uOptics.w*uFold*uAurora*.61;
    }
    uniform vec3 uPole;
    uniform vec4 uNightSky;
    // Broad illumination from a curtain, filtered over a wider angle than
    // the visible threads. The original palette remains local to each sky.
    vec3 curtainLight(vec3 d) {
      vec2 axis=d.xz/max(.001,length(d.xz));
      float fold=skyNoise(axis*3.1+vec2(uAuroraSeed,uUpperTime*.006));
      float band=exp(-4.*abs(d.y-.18-.28*fold));
      vec3 tint=mix(uAuroraLow,uAuroraMid,smoothstep(.16,.54,d.y));
      return tint*uAurora*uNightSky.z*band*(.35+.77*fold);
    }
    #ifndef SEA_MIRROR
    // Stereographic projection has no azimuth seam or singularity overhead.
    vec3 pinpoints(vec2 q,float coverage) {
      float area=dot(dFdx(q),dFdx(q))+dot(dFdy(q),dFdy(q));
      float blur=.006+area*.16;
      vec2 cell=floor(q);
      float pick=skyHash2(cell);
      if (pick>=coverage) return vec3(0.);
      vec2 offset=vec2(skyHash2(cell+51.),skyHash2(cell-37.))*.68+.16;
      vec2 v=fract(q)-offset;
      float temp=skyHash2(cell-16.);
      vec3 colour=mix(vec3(1.3,.69,.41),vec3(.67,.83,1.32),smoothstep(.0,.64,temp));
      float bright=pow(skyHash2(cell+13.),6.);
      float time=uUpperTime*(.72+1.8*temp);
      float scintillation=1.+uTwinkle*.23*sin(time+41.*pick)*sin(.71*time);
      float core=exp(-dot(v,v)/blur);
      float glow=.12*bright*exp(-dot(v,v)/(.043+blur));
      return colour*uStarlight*scintillation*(.006/blur)*(core*(.18+2.3*bright)+glow);
    }
    #endif
    #ifdef COAST_METEOR
    uniform vec3 uMeteor;
    uniform float uTrail;
    float meteor(vec3 d) {
      // One short trail per interval, never at entry or in reduced motion.
      float age=mod(uUpperTime,uMeteor.x)-7.;
      if(age<=0. || age>=1.35) return 0.;
      float seed=floor(uUpperTime/uMeteor.x);
      float angle=seed*2.4+uMeteor.z;
      vec3 north=vec3(sin(angle),0.,-cos(angle));
      vec3 east=vec3(cos(angle),0.,sin(angle));
      float z=dot(d,north);
      if(z<.56) return 0.;
      vec2 q=vec2(dot(d,east),d.y)/z;
      vec2 axis=vec2(.8,-.6);
      vec2 head=vec2(-.21,.78)+axis*(age*.51);
      float tail=dot(head-q,axis)/uMeteor.y;
      float side=dot(head-q,vec2(.6,.8));
      float streak=smoothstep(-.024,0.,tail)*(1.-smoothstep(.0,1.,tail));
      float light=exp(-side*side*360000.)+.11*exp(-side*side*14600.);
      return uTrail*streak*light*smoothstep(.0,.28,age)*(1.-smoothstep(.79,1.35,age));
    }
    #endif
    vec3 upperSky(vec3 d,vec3 col) {
      if(d.y<.025) return col;
      float clear=smoothstep(.04,.32,d.y)*(1.-.94*pow(max(0.,dot(d,uMoonDir)),21.));
      float lat=dot(d,uPole);
      float clouds=veilField(d*8.+13.);
      float filaments=veilField(d*49.+clouds*2.);
      float offset=lat+.21*(clouds-.5)+.037*(filaments-.5);
      float dust=exp(-offset*offset*336.)*smoothstep(.28,.7,filaments);
      float band=exp(-lat*lat*34.);
      float core=exp(-offset*offset*133.);
      float glow=(.32*band+core)*(.24+2.4*clouds*filaments)*(1.-.91*dust);
      vec3 tint=mix(vec3(.065,.14,.34),vec3(.41,.17,.29),smoothstep(.34,.65,clouds));
      vec3 stars=tint*glow*uNightSky.x*uGalaxy;
      #ifdef POLAR_SKY
        if(uPolarMask>1.5)stars=vec3(0.);
      #endif
      vec3 ice=halo(d,uMoonDir)*uMoon*vec3(.105,.19,.32)*(.38+.82*clouds);
      #ifdef CUSTOM_SKY
        if(uCustomSky>.5)return col+clear*stars+ice*smoothstep(.025,.18,d.y);
      #endif
      #ifdef POLAR_SKY
        col+=(ice+(mod(uPolarMask,2.)>.5?vec3(0.):ribbons(d)))*smoothstep(.025,.18,d.y);
      #else
        col+=(ice+ribbons(d))*smoothstep(.025,.18,d.y);
      #endif
      #ifndef SEA_MIRROR
        vec2 uv=d.xz/(1.+d.y);
        float amount=(.023+.19*band)*uNightSky.y;
        stars+=vec3(.87,.91,1.)*pinpoints(uv*104.,amount);
        stars+=vec3(.69,.82,1.)*pinpoints(uv*176.+71.,amount*.72)*.57;
      #endif
      #ifdef COAST_METEOR
        stars+=vec3(1.35,1.87,2.4)*meteor(d);
      #endif
      // Luminous ice ripples just above the horizon, separate from aurora.
      vec2 q=d.xz/(d.y+.18)+vec2(.001*uUpperTime,0.);
      float ripple=skyNoise(q*vec2(5.,34.)+veilField(d*6.)*9.);
      float silver=exp(-64.*(d.y-.19)*(d.y-.19))*smoothstep(.44,.75,clouds)*ripple;
      return col+clear*stars+vec3(.19,.55,.92)*silver*uNightSky.w*smoothstep(.025,.15,d.y);
    }
  #else
    #ifdef COVE_TRAIL
      uniform float uStudyTrail;
      vec3 studyArc(vec3 d,vec3 col) {
      // A world-space wake above the cove. The water sees the same arc,
      // sampled on the reflected ray. The field card remains usable alone.
      if(uStudyTrail>=0.){
        vec3 axis=normalize(vec3(14.,8.3,-26.));
        vec3 right=normalize(cross(axis,vec3(0.,1.,0.)));
        float x=dot(d,right)*1.55+.5;
        if(x>0. && x<1. && dot(d,axis)>.72){
          float y=dot(d,cross(right,axis));
          float path=uStudyTrail<.5?.02+.28*x*(2.-x):
            uStudyTrail<1.5?.30-.28*x*(2.-x):.15+.095*sin(6.283185*x);
          float dist=abs(y-path);
          float glow=exp(-dist*57.)+.9*exp(-dist*440.);
          col+=vec3(.69,1.27,2.15)*glow*smoothstep(0.,.65,x)*(1.-smoothstep(.96,1.,x));
        }
      }
        return col;
      }
    #endif
    uniform vec4 uIceLayer, uShear;
    uniform float uPearl, uSpikes;
    vec3 curtainLight(vec3 d){return vec3(0.);}
    vec3 upperSky(vec3 d,vec3 col) {
      if(d.y<=.038) return col;
      // Curved shell intersection bounds the path toward the horizon.
      float radius=6371.;
      // At the beaches the ice sheet is 5.8–7.2 km overhead. A step
      // should not re-sample the fine threads across the sun. The
      // lower deck still has parallax. Wind and rotation affect both.
      #ifdef COAST_ICE_HORIZON
        vec3 originKm=vec3(0.);
      #else
        vec3 originKm=cameraPosition*.001;
      #endif
      float height=uIceLayer.x-originKm.y;
      float distanceKm=2.*height/(d.y+sqrt(d.y*d.y+2.*height/radius));
      vec2 sheet=originKm.xz+d.xz*distanceKm;
      vec2 wind=uShear.xy;
      vec2 q=vec2(dot(sheet,wind),dot(sheet,vec2(-wind.y,wind.x)));
      q.x-=uShear.z*uUpperTime;
      float billow=skyFbm(q*.14+9.);
      q.y+=uShear.w*(2.8*billow+sin(q.x*.34+.5*q.y)*.62);
      float curl=skyFbm(q*vec2(.32,1.73));
      q.y+=.38*uShear.w*curl;
      // Fade unresolved threads instead of sampling individual filaments
      // in a distant or wave-distorted reflection.
      vec2 threads=q*vec2(.53,5.3);
      float footprint=length(fwidth(threads));
      float wisp=mix(skyFbm(threads),.49,smoothstep(.18,1.25,footprint));
      float flecks=veilField(vec3(q*1.41,5.+billow));
      float ice=.43*billow+.27*curl+.30*mix(wisp,flecks,uIceLayer.w);
      float mask=smoothstep(.61-.26*uIceLayer.y,.83-.26*uIceLayer.y,ice);
      float sun=clamp(dot(d,uSunDir),0.,1.);
      float sunset=1.-smoothstep(.12,.4,uSunDir.y);
      vec3 tint=mix(vec3(.84,.94,1.1),vec3(1.42,.55,.36),sunset);
      tint+=uGlow*(.28*pow(sun,5.)+.74*pow(sun,24.));
      float opacity=mask*uIceLayer.z*smoothstep(.038,.26,d.y)*(1.-smoothstep(.982,.999,sun));
      #ifdef WEATHER_DECK
        if(uCloudStudy>.5)opacity=0.;
      #endif
      float angle=acos(sun);
      float thin=4.*mask*(1.-mask);
      // Only thin ice, close to the sun, splits light into coloured bands.
      vec3 pearl=cos(vec3(.0,2.1,4.2)+angle*41.+ice*9.+billow*4.);
      tint+=pearl*.42*thin*uOptics.y*uPearl*exp(-angle*3.4);
      vec3 light=halo(d,uSunDir)*(.13+.34*ice);
      #ifndef SEA_MIRROR
        // Six soft rays, behind the occluding low cloud layer.
        if(sun>.925){
          vec3 right=normalize(cross(uSunDir,vec3(.0001,1.,0.)));
          vec2 p=vec2(dot(d,right),dot(d,cross(right,uSunDir)));
          float a=atan(p.y,p.x+.000001)+.21;
          float axes=abs(sin(3.*a));
          float rays=exp(-axes*angle*75.)*exp(-angle*10.);
          light+=uGlow*uSpikes*uOptics.z*(rays*1.45+.48*exp(-abs(p.y)*280.-angle*6.));
        }
      #endif
      return mix(col+light*smoothstep(.038,.14,d.y),tint,opacity);
    }
  #endif
`,Y=`
uniform float uFilmTime,uFilmCrouch;
float filmY(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
float filmNoise(vec2 p){
  vec3 a=fract(p.xyx*vec3(.1223,.1701,.1031));
  a+=dot(a,a.zxy+23.71);
  return fract(a.x*(a.y+a.z));
}
vec3 filmPow(vec3 x,vec3 e){
  return exp2(e*log2(max(vec3(.000001),x)))*step(vec3(.000001),x);
}
vec3 filmChroma(vec3 c,float vivid,float sat){
  float y=filmY(c);
  float spread=max(max(c.r,c.g),c.b)-min(min(c.r,c.g),c.b);
  float muted=1.-smoothstep(.01,.65,spread);
  return max(vec3(0.),vec3(y)+(c-y)*sat*(1.+(vivid-1.)*muted));
}
vec3 filmTap(vec2 uv){return textureLod(tComp,clamp(uv,vec2(0.),vec2(1.)),0.).rgb;}
vec3 filmOptics(vec3 c,vec2 uv,float split,float detail,float limit){
  vec3 here=filmTap(uv);
  // Apply a bounded residual, retaining the existing DoF and motion blur.
  vec3 delta=vec3(0.);
  if(split>0.){
    vec2 d=uv-.5;
    vec2 offset=d*dot(d,d)*split*.004;
    delta.r=filmTap(uv+offset).r-here.r;
    delta.b=filmTap(uv-offset).b-here.b;
  }
  if(detail>0.){
    vec3 w=filmTap(uv-vec2(uTexel.x,0.)),e=filmTap(uv+vec2(uTexel.x,0.));
    vec3 n=filmTap(uv-vec2(0.,uTexel.y)),s=filmTap(uv+vec2(0.,uTexel.y));
    vec3 lo=min(min(w,e),min(n,s)),hi=max(max(w,e),max(n,s));
    vec3 edge=(here-.25*(w+e+n+s))*detail;
    if(limit>.5)edge=clamp(edge,min(lo-here,vec3(0.)),max(hi-here,vec3(0.)));
    if(limit<-.5)edge*=1.-smoothstep(.04,.8,filmY(hi-lo));
    delta+=edge;
  }
  return max(vec3(0.),c+clamp(delta,vec3(-.28),vec3(.28)));
}
`,G=`
  if(COLOR_GRADING>.5){
    mat3 m=mat3(filmPow(vec3(CG_RR,CG_RG,CG_RB)/255.,vec3(2.2)),
                filmPow(vec3(CG_GR,CG_GG,CG_GB)/255.,vec3(2.2)),
                filmPow(vec3(CG_BR,CG_BG,CG_BB)/255.,vec3(2.2)));
    vec3 low=filmPow(vec3(CG_RM,CG_GM,CG_BM)/255.,vec3(2.2));
    c=mix(m*filmPow(c,vec3(CG_RC,CG_GC,CG_BC)),vec3(1.),low)*vec3(CG_RI,CG_GI,CG_BI);
    vec3 tint=filmPow(vec3(CG_TR,CG_TG,CG_TB)/255.,vec3(2.2));
    c=mix(c,tint*CG_TI*filmY(c),CG_TM);
  }
`,S=`
  c=filmOptics(c,uv,CHROMA_ABERRATION,IMAGE_SHARPENING*.062,0.);
  if(COLORGRADING>.5){
    mat3 mixRGB=mat3(GR_RR,GR_RG,GR_RB,GR_GR,GR_GG,GR_GB,GR_BR,GR_BG,GR_BB);
    c=mixRGB*filmPow(c,vec3(GR_RC,GR_GC,GR_BC))*.01;
  }
`,y=S+`
  c*=TM_EXPOSURE;
  float l=filmY(c);
  vec3 shaped=.18*filmPow(c/.18,vec3(TM_CONTRAST));
  c=mix(shaped,c,.32*(1.-smoothstep(.01,.14,l)));
  float white=pow(clamp(l*.0625,0.,1.),2.-TM_WHITE_PATH);
  c=mix(c,vec3(1.),smoothstep(0.,1.,white));
  c=filmChroma(c,T_VIBRANCE,T_SATURATION*(1.-TM_DARK_DESATURATION*(1.-smoothstep(0.,.1,l))));
  c*=1.-VIGNETTE_R*r2*(1.-clamp(filmY(c),0.,1.));
`,w=`
    if(CAMERA_NOISE_OVERLAY>.5){
      vec2 pixel=floor(uv/uTexel);
      float noise=filmNoise(pixel+floor(uFilmTime*24.))-.5;
      c+=noise*CAMERA_NOISE_OVERLAY_INTENSITY*.064*sqrt(min(c,vec3(1.))+.007);
    }
    if(LETTERBOXING>.5 && (LETTERBOXING<1.5 || uFilmCrouch>.5)){
      float halfHeight=.5*uTexel.y/(uTexel.x*ASPECT_RATIO);
      // The matte is on the display, beyond any lens projection.
      if(abs(vUv.y-.5)>halfHeight)c*=LETTERBOXING_TRANSPARENCY;
    }`,U=`
  if(gradeActive>.5){
    ${S}
  }
  c=toneDisplay(c,vUv.x);
  if(gradeActive>.5){
    c=filmChroma(c,T_VIBRANCE,T_SATURATION);
    c*=1.-VIGNETTE_R*r2*(1.-clamp(filmY(c),0.,1.));
    ${w}
  }
`,g={EP:y+w,CU:y,CR:y,BSL:`
    c=filmOptics(c,uv,CHROMATIC_ABERRATION,SHARPEN<0.?.14:.25*SHARPEN,SHARPEN_CLAMP);
    `+G+`
    c*=exp2(EXPOSURE)*(1.-VIGNETTE*VIGNETTE_STRENGTH*r2*.82);
    float wp=TONEMAP_WHITE_PATH*.066;
    vec3 base=mix(c,vec3(filmY(c)),wp);
    float knee=TONEMAP_WHITE_CURVE;
    vec3 compressed=base*pow(1.+pow(base,vec3(knee)),vec3(-1./knee));
    vec3 curve=mix(vec3(TONEMAP_LOWER_CURVE),vec3(TONEMAP_UPPER_CURVE),sqrt(compressed));
    vec3 mapped=filmPow(compressed,curve);
    c=filmChroma(mapped+(mapped-filmY(mapped))*(wp/(1.-wp)),VIBRANCE,SATURATION);`,LUX:`
    c=filmOptics(c,uv,0.,SHARPEN*.085,0.);
    `+G+`
    c*=TONEMAP_EXPOSURE;
    if(TONEMAP<1.5){
      c=1.12*c/(1.+.36*c);
    }else if(TONEMAP<2.5){
      vec3 x=filmPow(c,vec3(1.15))*1.25;
      c=x*1.21/(1.+x*.59);
      c=mix(c,vec3(filmY(c)),.15*smoothstep(.45,1.,filmY(c)));
    }else{
      // Compress in an LMS-like basis, preserving saturated highlights.
      mat3 basis=mat3(.41,.21,.09,.53,.68,.26,.06,.11,.65);
      vec3 cones=basis*c;
      vec3 response=1.08*cones*inversesqrt(1.+.79*cones*cones);
      c=inverse(basis)*response;
    }
    c=filmChroma(c,VIBRANCE,SATURATION)*(1.-VIGNETTE*VIGNETTE_STRENGTH*r2*.72);`,PH:`
    c=.18*exp2(GRADE_CONTRAST*log2(max(vec3(.000001),c*GRADE_BRIGHTNESS/.18)));
    if(GRADE_BRIGHTNESS==0.)c=vec3(0.);
    c=filmChroma(c,1.,GRADE_SATURATION);
    // White adaptation is centred on D65 and expressed in reciprocal kelvin.
    float warm=(1./6500.-1./GRADE_WHITE_BALANCE)*5600.;
    c*=exp2(warm*vec3(.51,-.045,-.77));
    float l=filmY(c);
    vec2 hue=vec2(c.r-.5*(c.g+c.b),.8660254*(c.g-c.b));
    vec2 axis=hue/max(.00001,length(hue));
    vec3 weights=pow(max(vec3(0.),vec3(dot(axis,vec2(.866,.5)),
      dot(axis,vec2(-1.,0.)),dot(axis,vec2(-.5,.866)))),vec3(5.));
    float shift=radians(GRADE_GREEN_HUE_SHIFT*weights.b);
    vec3 direction=vec3(.57735027);
    vec3 rotated=c*cos(shift)+cross(direction,c)*sin(shift)+direction*dot(direction,c)*(1.-cos(shift));
    float boost=dot(weights,vec3(GRADE_ORANGE_SAT_BOOST,GRADE_TEAL_SAT_BOOST,GRADE_GREEN_SAT_BOOST));
    c=(l+(rotated-filmY(rotated))*(1.+boost))*(1.-VIGNETTE*VIGNETTE_INTENSITY*r2*.67);`,SOL:`
    c=filmOptics(c,uv,CHROMATIC_ABERRATION*CHROMATIC_ABERRATION_STRENGTH,0.,0.);
    // A rational filmic shoulder. Keep the white reference independent
    // of the scene exposure and reduce pre-exposure for the lit composite.
    vec4 x=vec4(c*TONEMAP_BRIGHTNESS*.53,TONEMAP_WHITE_THRESHOLD);
    vec4 shoulder=x*TONEMAP_HIGHLIGHTS;
    float toe=TONEMAP_CONTRAST/35.;
    vec4 y=x*((1.-toe)*shoulder+.2*(TONEMAP_SHADOWS-toe))/(x*(shoulder+.2)+.0525);
    c=filmChroma(max(vec3(0.),y.rgb/max(y.a,.00001)),VIBRANCE,SATURATION);`,ITT:`
    if(ADVANCED_COLOR>.5){
      float y=max(filmY(c),.00001);
      c*=pow(y,LUMA_GAMMA-1.);
      c=filmChroma(c,1.,SATURATION)/max(.5,1.-WHITE_CLIP);
      c=filmPow(c,vec3(1./GAMMA));
    }
    float aspect=uTexel.y/uTexel.x;
    float radius=mix(r2,r2+(uv.x-.5)*(uv.x-.5)*(aspect*aspect-1.),VIGNETTE_ROUNDNESS);
    c*=exp2(-radius*(VIGNETTE*VIGNETTE_FALLOFF*2.+uFilmCrouch*SNEAKING_VIGNETTE*2.));`,BL:`
    c=filmOptics(c,uv,0.,SHARPENING,-1.);
    c=filmChroma(c,1.,1.+SATURATION-min(1.,filmY(c))*CROSSTALK);
    if(LUMINANCE_CURVE>.5){
      vec3 x=clamp(c,0.,1.);
      c+=1.6*(LOWER_CURVE*x*max(vec3(0.),.5-x)+UPPER_CURVE*(1.-x)*max(vec3(0.),x-.5));
    }
    if(COLOR_GRADING_ENABLED>.5){
      float y=filmY(c);
      vec3 shadow=vec3(SHADOWS_GRADE_R,SHADOWS_GRADE_G,SHADOWS_GRADE_B)*SHADOWS_GRADE_MUL;
      vec3 mid=vec3(MIDS_GRADE_R,MIDS_GRADE_G,MIDS_GRADE_B)*MIDS_GRADE_MUL;
      vec3 light=vec3(HIGHLIGHTS_GRADE_R,HIGHLIGHTS_GRADE_G,HIGHLIGHTS_GRADE_B)*HIGHLIGHTS_GRADE_MUL;
      c*=mix(mix(shadow,mid,smoothstep(.02,.35,y)),light,smoothstep(.35,.93,y));
    }`};function K(s,e=!1){const i=e&&s==="EP"?"if(toneActive>.5){"+U+"}else{"+g.EP+"}":g[s];return"vec3 grade"+s+`(vec3 c,vec2 uv){float r2=dot(uv-.5,uv-.5);
`+i+`
return clamp(c,0.,24.);}
`}export{F as R,W as U,K as a,B as d,Y as f,V as l,z as v};
