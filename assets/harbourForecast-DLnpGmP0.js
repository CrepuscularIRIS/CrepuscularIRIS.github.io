import{V as _,a9 as C,a$ as D,v as R,w as N,a4 as P,a2 as W,a3 as U,c5 as E}from"./index-wv5RTnng.js";const b=`
uniform vec3 wxLow,wxMid,wxHigh,wxOrigin,wxLight;
uniform vec4 wxFlow;
float weatherN(vec3 p){return textureLod(uCloudField,(p+.5)/64.,0.).r;}
float cumulusAt(vec3 p,vec3 layer){
  float h=(p.y-layer.x)*.01;
  if(h<=0.||h>=1.||layer.y<=0.||layer.z<=0.)return 0.;
  vec3 q=vec3((p.xz+vec2(wxFlow.x,.43*wxFlow.x))*.0057,p.y*.009);
  q.x+=.29*h*h;
  float field=weatherN(q*.48);
  q+=.43*field;
  float form=.31*field+.39*weatherN(q)+.22*weatherN(q*2.14+6.)+.08*weatherN(q*5.1+8.);
  float lip=smoothstep(.0,.14,h)*(1.-smoothstep(.48,1.,h));
  float bite=.63*weatherN(q*4.2)+.25*weatherN(q*9.3)+.12*weatherN(q*21.6);
  float cover=form+(layer.y-.65)*.39-.19*(1.-lip)-.045*h;
  return smoothstep(.374,.608,cover-.34*wxFlow.y*bite*bite)*lip*layer.z;
}
float highAt(vec2 p){
  vec2 q=p+vec2(wxFlow.x,-wxFlow.x);
  float area=max(0.,1.-weatherN(vec3(q*.00064,18.))+wxHigh.y-.7);
  float veil=weatherN(vec3((q-2.*wxFlow.x)*vec2(.0031,.009)+area*4.,7.3));
  float body=max(0.,area-.4*veil*clamp(1.5-area,0.,1.));
  return body*body*wxHigh.z;
}
float cloudPath(vec3 p,vec3 layer){
  if(layer.z<.0001||p.y>=layer.x+100.)return 0.;
  vec3 l=wxLight/max(.09,wxLight.y);
  float lo=max(0.,layer.x-p.y);
  float span=layer.x+100.-p.y-lo;
  float tau=0.;
  for(int j=0;j<4;j++){
    float s=(float(j)+.5)*.25;
    tau+=cumulusAt(p+l*(lo+s*span),layer);
  }
  return tau*span*.011/max(.22,wxLight.y);
}
float abovePath(vec3 p){
  if(wxHigh.z<=0.||wxHigh.y<=0.||p.y>=wxHigh.x)return 0.;
  vec2 q=p.xz+wxLight.xz*((wxHigh.x-p.y)/max(.09,wxLight.y));
  return 1.85*highAt(q);
}
`,V=`
varying vec2 coord;
uniform highp sampler3D uCloudField;
uniform vec3 uBcLit,uBcShade,uBcWarm,uHorizon,uZenith;
uniform vec4 wxTrace,wxFog,wxMist;
uniform vec3 wxAerosol,wxSky;
`+b+`
void layerLight(inout vec4 light,vec3 d,vec3 layer,bool low,float mu){
  if(layer.z<=0.||layer.y<=0.||light.a>.995)return;
  float first=max(0.,(layer.x-wxOrigin.y)/d.y);
  float last=min(26000.,(layer.x+100.-wxOrigin.y)/d.y);
  if(last<=first)return;
  int steps=int(clamp(wxTrace.x*exp2(-.5*d.y),1.,wxTrace.y));
  float stepSize=(last-first)/float(steps);
  vec3 ray=wxOrigin+d*(first+.5*stepSize);
  float air=exp(-first*.00012);
  vec3 direct=mix(uBcLit,uBcWarm,.35*mu*wxMist.w);
  for(int i=0;i<steps;i++,ray+=d*stepSize){
    float mass=cumulusAt(ray,layer);
    if(mass<=.001)continue;
    float tau=cloudPath(ray,layer)+abovePath(ray);
    if(low)tau+=cloudPath(ray,wxMid);
    float h=clamp((ray.y-layer.x)*.01,0.,1.);
    float forward=.51+.53*pow(mu,8.)+1.35*pow(mu,60.);
    float phase=forward*exp(-tau)+(.24+.13*mu)*exp(-.44*tau)+.14*exp(-.16*tau);
    vec3 base=uBcShade*(.73+.37*h);
    vec3 source=base+max(vec3(0.),direct-base)*phase;
    if(wxTrace.w>.5){
      float veil=wxFog.x+wxFog.y*weatherN(ray*.015)+wxFog.z;
      source=mix(source,uHorizon,1.-exp(-veil*.003*stepSize));
    }
    source=mix(uHorizon,source,air);
    float a=(1.-light.a)*(1.-exp(-mass*.049*stepSize));
    light+=vec4(source*a,a);
    if(light.a>.995)break;
  }
}
vec4 seaMist(vec3 d,float mu){
  float reach=310.;
  float optical=0.;
  float warmth=0.;
  for(int i=0;i<int(wxTrace.z);i++){
    float t=(float(i)+.5)/wxTrace.z;
    vec3 p=wxOrigin+reach*t*t*d;
    float h=max(0.,p.y-wxFog.w-3.);
    float patchValue=weatherN(vec3((p.xz-wxFlow.x*.27)*.017,p.y*.048));
    float broken=smoothstep(.32,.8,patchValue)*exp(-.05*max(h-20.,0.));
    float mass=wxFog.x*exp2(-.15*h)+wxFog.y*broken+wxFog.z*(.5*exp2(-.3*h)+exp2(-.06*h));
    if(wxTrace.w>.5){
      float path=cloudPath(p,wxLow)+cloudPath(p,wxMid);
      warmth+=mass*exp(-path)*t;
      mass+=.21*(cumulusAt(p,wxLow)+cumulusAt(p,wxMid));
    }
    optical+=mass*t;
  }
  float wet=optical*(4.6/wxTrace.z);
  float height=max(0.,wxOrigin.y+reach*d.y-wxMist.y);
  float haze=.13*wxMist.x*exp2(-height*(7./1200.))*exp(-d.y*6.);
  vec3 flux=1.-exp(-(wxAerosol*wet+wxSky*haze)/3.);
  float alpha=max(max(flux.r,flux.g),flux.b);
  vec3 mist=mix(uHorizon,uBcShade,.29)+.13*uBcLit*pow(mu,6.);
  mist+=uBcWarm*wxMist.w*.32*warmth/wxTrace.z;
  return vec4(mist*flux,alpha);
}
void main(){
  vec2 q=(coord-.5)*2.04;
  float r=dot(q,q);
  if(r>1.038){gl_FragColor=vec4(0.);return;}
  vec3 d=normalize(vec3(q.x*sqrt(2.-r),max(.009,1.-r),q.y*sqrt(2.-r)));
  float mu=clamp(dot(d,wxLight),0.,1.);
  vec4 light=vec4(0.);
  layerLight(light,d,wxLow,true,mu);
  layerLight(light,d,wxMid,false,mu);
  if(wxHigh.z>0.&&wxHigh.y>0.&&wxHigh.x>wxOrigin.y){
    float range=(wxHigh.x-wxOrigin.y)/d.y;
    float cirrus=highAt(wxOrigin.xz+range*d.xz);
    float a=(1.-light.a)*(1.-exp(-3.*cirrus))*exp(-range*.000016);
    light+=vec4(mix(uBcLit,uBcShade,.14+.41*min(1.,cirrus))*a,a);
  }
  light*=smoothstep(.035,.182,d.y)*(1.-.54*smoothstep(.985,.9999,mu));
  vec4 veil=seaMist(d,mu);
  gl_FragColor=light*(1.-veil.a)+veil;
}`;function j(p,i){const x="vec4 bcClouds(vec3 d){";if(!p.includes(x))throw Error("Missing marine cloud input");const w=p.replace(x,(i?b:"")+`
    uniform sampler2D wxMap;
    vec4 bcClouds(vec3 d){
      if(d.y<-.02)return vec4(0.);
      vec2 coord=.5+d.xz/(2.04*sqrt(1.+max(0.,d.y)));
      vec4 radiance=texture2D(wxMap,coord);
      // At grazing angles one texel spans many metres of the deck.
      if(d.y<.24){
        vec2 dx=vec2(1./float(textureSize(wxMap,0).x),0.);
        vec4 blur=.25*(texture2D(wxMap,coord+dx)+texture2D(wxMap,coord-dx)
                      +texture2D(wxMap,coord+dx.yx)+texture2D(wxMap,coord-dx.yx));
        radiance=mix(radiance,blur,.72*(1.-smoothstep(.045,.24,d.y)));
      }
      return vec4(radiance.rgb/max(radiance.a,.0001),radiance.a*smoothstep(-.02,.006,d.y));
    }
    vec4 originalClouds(vec3 d){`);return i?w.replace("if(uCloudStudy>.5)body*=1.-.32*deckShadow(vWorld);",`
    if(wxFlow.z>0.){
      vec3 wp=vWorld+vec3(0.,63.,0.);
      float path=cloudPath(wp,wxLow)+cloudPath(wp,wxMid)+abovePath(wp);
      body*=1.-.66*wxFlow.z*(1.-exp(-path));
    }`):w}const G=`
  varying vec2 coord;
  void main(){
    coord=uv;
    gl_Position=vec4(position.xy,0.,1.);
  }`;function I(p,i){const x=[];let a,w;return p.traverse(t=>{var s;const e=t.material;if(e){if((s=e.defines)!=null&&s.MARINE_VOLUME&&e.uniforms.uBcLit){const{fragmentShader:r,vertexShader:c}=e;e.uniforms.uWT||(a=e.uniforms,e.vertexShader=c.replace("max(uCloudStudy,uCustomSky)>.5","true")),e.fragmentShader=j(r,!!e.uniforms.uWT),Object.assign(e.uniforms,i),e.needsUpdate=!0,x.push(()=>{e.dispose(),e.vertexShader=c,e.fragmentShader=r;for(const g of Object.keys(i))delete e.uniforms[g];e.needsUpdate=!0})}if(e.isMeshBasicMaterial&&e.transparent&&e.map&&t.renderOrder===-900){w=t;const r=e.clone();r.onBeforeCompile=c=>{Object.assign(c.uniforms,{wxFog:i.wxFog,wxAerosol:i.wxAerosol,wxRim:a.uHorizon}),c.fragmentShader=`uniform vec4 wxFog;uniform vec3 wxRim,wxAerosol;
`+c.fragmentShader.replace("#include <opaque_fragment>",`
          float wxAmount=wxFog.x+wxFog.y*(.5+.4*sin(vMapUv.x*93.))+wxFog.z;
          float wxBase=exp2(-.066*max(0.,63.+52.*vMapUv.y-wxFog.w-3.));
          outgoingLight=mix(outgoingLight,wxRim,1.-exp(-.57*wxAerosol*wxAmount*wxBase));
          #include <opaque_fragment>`)},t.material=r,x.push(()=>{t.material=e,r.dispose()})}}}),{sky:a,skyline:w,restore(){for(const t of x)t()}}}function Y(p,i,x){const a={wxMap:{value:null}};for(const n of["Low","Mid","High","Light","Origin","Sky","Aerosol"])a["wx"+n]={value:new _};for(const n of["Trace","Flow","Mist","Fog"])a["wx"+n]={value:new C};const w=new D(-1,1,1,-1,0,1);let t,e,s,r;function c(){t&&(t.restore(),s.dispose(),e.material.dispose(),e.geometry.dispose(),t=s=e=r=a.wxMap.value=null)}function g(n,d,u,h){const l=x.current;if(!(l!=null&&l.enabled)||!l.forecastActive)return c();const v=Math.round(1280*l.Forecast_CLOUDS_QUALITY);if(!t){t=I(p,a);const{uBcLit:m,uBcShade:M,uBcWarm:y,uHorizon:O,uZenith:T,uCloudField:B}=t.sky,A={...a,uBcLit:m,uBcShade:M,uBcWarm:y,uHorizon:O,uZenith:T,uCloudField:B};delete A.wxMap,e=new R(new N(2,2),new P({uniforms:A,vertexShader:G,fragmentShader:V,depthWrite:!1,depthTest:!1})),e.frustumCulled=!1,s=new W(v,v,{type:U,depthBuffer:!1}),a.wxMap.value=s.texture}const S=n.position;if(r&&r.v===l&&r.minute===d&&r.date===u&&r.seconds===h&&r.position.equals(S))return;s.setSize(v,v);const f=E(l,u,d,h),{uSunDir:z,uMoonDir:k}=t.sky,F=z.value.y>0;a.wxLight.value.copy(F?z.value:k.value).normalize(),a.wxOrigin.value.copy(S),a.wxOrigin.value.y+=63,a.wxLow.value.fromArray(f.decks[0]),a.wxMid.value.fromArray(f.decks[1]),a.wxHigh.value.fromArray(f.decks[2]);const o=m=>l["Forecast_"+m],L=l.forecastHQ?"":"LQ";a.wxTrace.value.set(o("minRayMarchSteps"+L),o("maxRayMarchSteps"+L),o("VL_SAMPLES"),+o("RAYMARCH_CLOUDS_WITH_FOG")),a.wxFlow.value.set(f.drift,o("fbmAmount"),o("CLOUDS_SHADOWS")?o("CLOUD_SHADOW_STRENGTH"):0,0),a.wxFog.value.set(f.mist,f.patches,f.rain,o("FOG_START_HEIGHT")),a.wxMist.value.set(o("Haze_amount"),o("SEA_LEVEL"),0,+F);for(const[m,M]of[["sky",a.wxSky],["fog",a.wxAerosol]]){const y=m+"_coefficientMie";M.value.set(o(y+"R"),o(y+"G"),o(y+"B"))}const q=i.getRenderTarget();try{i.setRenderTarget(s),i.render(e,w),r={v:l,minute:d,date:u,seconds:h,position:S.clone()}}finally{i.setRenderTarget(q)}}function H(n,d){const u=t==null?void 0:t.skyline;if(!u)return n.render(d);const h=u.layers.mask;try{u.layers.enable(0),n.render(d)}finally{u.layers.mask=h}}return{prepare:g,dispose:c,reflect:H}}export{Y as harbourForecast};
