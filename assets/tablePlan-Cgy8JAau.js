import{fa as _e,ar as Be,b2 as We,aq as Ne,av as Fe,E as ce,at as H,v as g,V as z,d9 as Oe,Q as Pe,au as Re,as as M,aF as ve,K as N,O as me,J as U,cA as Ue,cB as fe,Y as Le,G as Ee,D as se,aD as he,U as V,z as re,aP as ye,a6 as Ge,aN as $e,aE as te}from"./index-BgG1q8oj.js";import{L as j,a as X,g as L,n as Y,i as ae,P as de,B as P,I as He,T as je}from"./kit-7LRS6E3H.js";import{flat as qe,toon as we}from"./mats-CdsNEeRS.js";import{p as oe}from"./pbr-x0HkdIsF.js";function Ve(e,a="high"){var n;const t=e.extensions.has("EXT_color_buffer_float"),s=e.getContext(),r=t?s.RGBA16F:s.RGBA8,o=((n=_e[a])==null?void 0:n.msaa)??(a==="low"?0:4),i=o?Array.from(s.getInternalformatParameter(s.RENDERBUFFER,r,s.SAMPLES)||[]):[];return{frameBufferType:t?Be:We,multisampling:Math.max(0,...i.filter(l=>l<=o))}}function Ie(e,a,t,s,r=1,o="y"){e.updateMatrixWorld();const i=new z().setFromMatrixPosition(e.matrixWorld);if((i[o]-a)*r<=.01)return!1;const n=new Pe().setFromRotationMatrix(e.matrixWorld),l=new z(0,0,-1).applyQuaternion(n).add(i);t.position.copy(i),t.position[o]=2*a-i[o],l[o]=2*a-l[o],t.up.set(0,1,0).applyQuaternion(n),t.up[o]*=-1,t.lookAt(l),t.near=e.near,t.far=e.far,t.updateMatrixWorld(),t.projectionMatrix.copy(e.projectionMatrix),s.set(.5,0,0,.5,0,.5,0,.5,0,0,.5,.5,0,0,0,1).multiply(t.projectionMatrix).multiply(t.matrixWorldInverse);const v=new z;v[o]=r;const p=new Re(v,-a*r).applyMatrix4(t.matrixWorldInverse),f=new H(p.normal.x,p.normal.y,p.normal.z,p.constant),d=t.projectionMatrix.elements,m=new H((Math.sign(f.x)+d[8])/d[0],(Math.sign(f.y)+d[9])/d[5],-1,(1+d[10])/d[14]),c=f.dot(m);return!Number.isFinite(c)||Math.abs(c)<1e-5?!1:(f.multiplyScalar(2/c),d[2]=f.x,d[6]=f.y,d[10]=f.z+1,d[14]=f.w,t.projectionMatrixInverse.copy(t.projectionMatrix).invert(),!0)}function Wt(e,a,t,s=1,r="y"){const o=new Ne(1,1,{type:Ve(e,"low").frameBufferType,samples:0}),i=new Fe,n=new ce,l=new H,v=new H,p=new g,f=[...t];t.some(m=>m.name==="sea"||m.name==="bay-water")&&a.traverse(m=>{var y,h,b;const c=(y=m.material)==null?void 0:y.uniforms;(c!=null&&c.uCloudLit&&!c.uWT||(b=(h=m.geometry)==null?void 0:h.attributes)!=null&&b.wet)&&f.push(m)});for(const m of t)m.material.uniforms.uReflection.value=o.texture,m.material.uniforms.uReflectionMatrix.value=n;const d={projection:new ce,texture:null};return{depth(m){return m!==!!o.depthTexture&&(o.dispose(),o.depthTexture=m?new Oe(o.width,o.height):null,d.texture=o.depthTexture),d},render(m,c,y){const h=t.find(A=>{let u=A;for(;u;){if(!u.visible)return!1;u=u.parent}return!0});if(!h)return;h.updateWorldMatrix(!0,!1);const b=new z().fromBufferAttribute(h.geometry.attributes.position,0).applyMatrix4(h.matrixWorld);if(!Ie(m,b[r],i,n,s,r))return;o.depthTexture&&d.projection.multiplyMatrices(i.projectionMatrix,i.matrixWorldInverse);const w=Math.max(1,Math.ceil(c)),T=Math.max(1,Math.ceil(y));(o.width!==w||o.height!==T)&&o.setSize(w,T);const F=e.getRenderTarget(),O=a.background,k=e.getClearAlpha(),S=e.shadowMap.autoUpdate,G=e.xr.enabled,ee=e.getScissorTest();e.getViewport(l),e.getScissor(v),e.getClearColor(p);const q=f.map(A=>A.visible),$=m.visible;try{f.forEach(A=>A.visible=!1),m.visible=!1,a.background=null,e.setClearColor(0,0),e.xr.enabled=!1,e.shadowMap.autoUpdate=!1,e.setRenderTarget(o),e.setScissorTest(!1),e.clear(),e.render(a,i)}finally{f.forEach((A,u)=>A.visible=q[u]),m.visible=$,a.background=O,e.setClearColor(p,k),e.xr.enabled=G,e.shadowMap.autoUpdate=S,e.setRenderTarget(F),e.setViewport(l),e.setScissor(v),e.setScissorTest(ee)}},dispose(){o.dispose()}}}function Nt(e){const a=e.getObjectByName("tinbot");if(!a||!a.children.length)return;const t=a.position;Math.abs(t.x-.16)>.001||Math.abs(t.z-.12)>.001||(t.set(.093,.73,.324),a.updateMatrix(),a.updateWorldMatrix(!0,!0))}function Ft(e){var r;const[a,t,s]=((r=e.anchorOf)==null?void 0:r.call(e,"home-tinbot"))||[.16,.8175,.12];return(o,i,n)=>[a+o,t+i,s+n]}const Ke=`
  vec2 windSlope(vec2 p, float t){
    vec2 q = mat2(0.86, 0.51, -0.51, 0.86) * p;
    float width = length(fwidth(q));
    vec2 drift = vec2(t * 0.56, -t * 0.93);
    vec2 warp = vec2(vn(q * 0.86 + drift * 0.32), vn(q * 0.63 + 9.5));
    q += warp * 0.65;
    vec2 swell = q * vec2(1.6, 5.8) + drift;
    vec2 chop = q * vec2(7.7, 14.5) - drift * 1.37;
    vec2 a = vec2(vn(swell), vn(swell + 17.2)) - 0.5;
    vec2 b = vec2(vn(chop), vn(chop + 8.1)) - 0.5;
    return a * (1.0 - smoothstep(0.055, 0.42, width))
         + b * 0.52 * (1.0 - smoothstep(0.018, 0.13, width));
  }
  float sunPath(vec3 R, vec3 sun, float falloff){
    float align = dot(normalize(R.xz + 1e-5), normalize(sun.xz + 1e-5));
    float dy = R.y - sun.y;
    return exp(-320.0 * max(0.0, 1.0 - align) - falloff * dy * dy);
  }
`,ge=`
#ifdef WEATHER_DECK
uniform float uCloudStudy,uDeckClock;
struct CloudBank {
  vec4 shape;   // floor km, depth km, extinction multiplier, noise frequency
  vec4 wind;    // km/s X and Z, erosion, coverage bias
  vec4 budget;  // horizon, zenith, direct and ambient samples
  vec4 pattern; // shape family, axial stretch, seed, weather
};
uniform CloudBank uBanks[2];
uniform vec4 uDeckClimate; // world scale, shadow intensity, haze, visibility km
uniform vec4 uDeckSurface; // opacity, brightness, celestial reveal, projection
uniform vec4 uDeckSheet,uDeckFibres,uDeckTufts,uDeckCurl;

vec2 cloudRandom(vec2 p){return vec2(bcH(p),bcH(p+92.67));}
float cloudGradient(vec2 pos){
  vec2 p=floor(pos), f=fract(pos);
  vec2 w=f*f*f*(f*(f*6.-15.)+10.);
  float value=0.;
  for(int i=0;i<4;i++){
    vec2 corner=vec2(float(i%2),float(i/2));
    vec2 grad=normalize(cloudRandom(p+corner)*2.-.9999);
    vec2 weight=mix(1.-w,w,corner);
    value+=weight.x*weight.y*dot(f-corner,grad);
  }
  return .5+.62*value;
}
float cloudCells(vec2 pos){
  vec2 p=floor(pos), f=fract(pos);
  float nearest=2.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    vec2 cell=vec2(float(i),float(j));
    vec2 offset=cell-f+.12+.76*cloudRandom(p+cell);
    nearest=min(nearest,dot(offset,offset));
  }
  return .79-.68*sqrt(nearest);
}
float deckDensity(CloudBank b,vec3 p,bool full){
  float h=(p.y-b.shape.x)/max(b.shape.y,.00001);
  if(h<=0. || h>=1.)return 0.;
  vec2 drift=p.xz-b.wind.xy*uDeckClock;
  drift.x*=b.pattern.y;
  vec3 q=vec3(drift.x,h*.83,drift.y)*b.shape.w+vec3(uCloudShape.w,3.,b.pattern.z);
  if(b.pattern.x>2.5){
    vec2 cell=floor(q.xz*2.5);
    float size=bcH(cell*.23)+.56*skyNoiseB(cell*.11);
    return step(.73,size)*step(h,.44+.56*bcH(cell+19.));
  }
  q.x+=.39*h*h;
  float base=seaNoise(q*.62);
  if(b.pattern.x>.5)base=b.pattern.x<1.5?cloudGradient(q.xz*.77):cloudCells(q.xz*.78);
  float weather=b.pattern.w*(.08*sin(uDeckClock*.006+uCloudShape.w)+.055*cos(uDeckClock*.011+base*4.));
  q+=.54*base;
  float bulk=.57*seaNoise(q)+.26*seaNoise(2.1*q+5.)+.17*seaNoise(4.5*q);
  float profile=smoothstep(.0,.12,h)*(1.-smoothstep(.51,1.,h));
  float erosion=0.;
  if(full){
    vec3 edge=q*11.+vec3(.0,.001*uDeckClock,0.);
    erosion=(.083*(seaNoise(edge)-.5)+.048*(seaNoise(edge*2.4)-.5)
      +.024*(seaNoise(edge*5.2)-.5))*b.wind.z;
  }
  float noise=bulk+(base-.5)*.32+b.wind.w+weather+erosion-.23*(1.-profile)-.13*h*h;
  return profile*smoothstep(.495,.675,noise);
}

// Bound each shadow ray by the actual upper surface. Quadratic spacing saves
// more samples for the small-scale edges immediately above a dense core.
float deckDepth(CloudBank b,vec3 p,vec3 light,int count,float reach){
  float span=min(reach,(b.shape.x+b.shape.y-p.y)/max(.035,light.y));
  float optical=0.,lastStep=0.;
  for(int i=0;i<12;i++){
    if(i>=count)break;
    float f=(float(i)+1.)/float(count);
    float end=span*f*f;
    optical+=deckDensity(b,p+light*((end+lastStep)*.5),false)*(end-lastStep);
    lastStep=end;
  }
  return optical*13.*b.shape.z;
}

float deckShadow(vec3 world){
  vec3 light=normalize(bcLight());
  if(light.y<.04 || uDeckClimate.y<=0.)return 0.;
  vec3 at=world*(.001*uDeckClimate.x);
  float depth=0.;
  for(int i=0;i<2;i++){
    CloudBank b=uBanks[i];
    if(b.shape.z<=0.)continue;
    float first=max(0.,(b.shape.x-at.y)/light.y);
    if(first>uDeckClimate.w)continue;
    depth+=deckDepth(b,at+light*first,light,int(b.budget.z),uDeckClimate.w-first);
  }
  return (1.-exp(-depth))*uDeckClimate.y*smoothstep(.04,.14,light.y);
}

vec4 deckVolume(CloudBank b,vec3 eye,vec3 d,vec3 sun,float mu){
  if(b.shape.z<=0.)return vec4(0.);
  float first=max(0.,(b.shape.x-eye.y)/d.y);
  float end=min(uDeckClimate.w,(b.shape.x+b.shape.y-eye.y)/d.y);
  if(end<=first)return vec4(0.);
  // A fractional budget keeps adjacent directions on the same sampling
  // lattice. Rounding it to an integer produced horizontal contour lines.
  float budget=mix(b.budget.x,b.budget.y,d.y);
  #ifdef SEA_MIRROR
    budget=max(1.,budget*.5);
  #endif
  float stride=(end-first)/budget;
  float beam=.65+.39*pow(mu,8.)+2.24*pow(mu,55.);
  float fog=1.-exp(-first*.0029*uDeckClimate.z);
  float sunset=1.-smoothstep(.03,.46,sun.y);
  vec3 lit=mix(uBcLit,uBcWarm,step(.0,uSunDir.y)*(.22+.5*sunset)*(.42+.58*mu));
  vec3 sum=vec3(0.);
  float T=1.;
  for(int i=0;i<80;i++){
    float fraction=min(1.,budget-float(i));
    if(fraction<=.0 || T<.008)break;
    vec3 p=eye+d*(first+(float(i)+.5*fraction)*stride);
    float rho=deckDensity(b,p,true);
    if(rho<.001)continue;
    float tau=deckDepth(b,p,sun,int(b.budget.z),1.85);
    float above=deckDepth(b,p,vec3(0.,1.,0.),int(b.budget.w),1.3);
    float h=(p.y-b.shape.x)/b.shape.y;
    float scatter=beam*exp(-tau)+(.29+.08*mu*mu)*exp(-.42*tau)+.21*exp(-.16*tau);
    vec3 shade=uBcShade*(.53+.22*h+.48*exp(-.43*above));
    vec3 source=shade+max(lit-shade,vec3(0.))*scatter;
    float a=1.-exp(-rho*stride*fraction*13.*b.shape.z);
    sum+=T*a*mix(source,.6*uBcLit+.4*uBcShade,fog);
    T*=1.-a;
  }
  float reveal=1.-uDeckSurface.z*.8*smoothstep(.977,.9998,mu);
  float alpha=(1.-T)*reveal*uDeckSurface.x*(1.-smoothstep(uDeckClimate.w*.75,uDeckClimate.w,first));
  return vec4(sum*(uDeckSurface.y/max(.00001,1.-T)),alpha);
}

// Cirrus has a fine, anisotropic fibre direction. Cirrocumulus uses a second
// noise spectrum to form a broken pattern of small puffs on the same sheet.
float sheetMass(vec2 at){
  vec2 a=at/uDeckFibres.z;
  float curl=skyNoiseB(a*.26)-.5;
  a.y+=uDeckCurl.x*(3.8*curl+.31*sin(.7*a.x+curl));
  float fibre=.54*skyNoiseB(a*vec2(.25,1.54))+.46*skyNoiseB(a*vec2(.51,2.8));
  fibre+=uDeckFibres.w*.22*(skyNoiseB(a*vec2(1.5,13.))-.5);
  float mass=uDeckFibres.x*smoothstep(.51,.86,fibre+.26*(uDeckFibres.y-1.));
  if(uDeckTufts.x>0.){
    vec2 b=at/uDeckTufts.z;
    b+=uDeckCurl.y*vec2(skyNoiseB(.38*b),skyNoiseB(.37*b+16.))*1.9;
    float patches=skyNoiseB(b*.65);
    float cells=.52*skyNoiseB(b*2.8)+.48*skyNoiseB(b*5.);
    cells+=uDeckTufts.w*.26*(skyNoiseB(b*13.)-.5);
    mass+=uDeckTufts.x*smoothstep(.34,.79,patches)*smoothstep(.54,.84,cells+.26*(uDeckTufts.y-1.));
  }
  return mass;
}
vec4 deckIce(vec3 eye,vec3 d,vec3 sun,float mu){
  float altitude=uDeckSheet.x-eye.y;
  if(altitude<=0.)return vec4(0.);
  float path=2.*altitude/(d.y+sqrt(d.y*d.y+2.*altitude/6371.));
  vec2 at=eye.xz+path*d.xz-uDeckClock*uDeckSheet.zw;
  float mass=sheetMass(at);
  if(mass<=.001)return vec4(0.);
  float depth=0.;
  for(int i=0;i<12;i++){
    if(float(i)>=uDeckSheet.y)break;
    depth+=sheetMass(at+sun.xz*((float(i)+.5)/uDeckSheet.y));
  }
  vec3 tint=mix(uBcLit,uBcWarm,step(.0,uSunDir.y)*pow(mu,4.)*.65);
  vec3 lit=mix(uBcShade,tint,.38+.78*exp(-1.25*depth/uDeckSheet.y));
  float alpha=(1.-exp(-mass*.92))*smoothstep(.06,.22,d.y)*uDeckCurl.w*exp(-.006*path);
  return vec4(lit*uDeckCurl.z,alpha);
}

vec4 deckOver(vec4 front,vec4 back){
  float weight=back.a*(1.-front.a);
  float alpha=front.a+weight;
  return vec4((front.rgb*front.a+back.rgb*weight)/max(alpha,.00001),alpha);
}
vec4 layeredClouds(vec3 d){
  if(d.y<.018)return vec4(0.);
  vec3 eye=cameraPosition*(uDeckClimate.x*.001);
  if(uDeckSurface.w==1.)eye=vec3(0.);
  vec3 sun=normalize(bcLight());
  float mu=clamp(dot(d,sun),0.,1.);
  vec4 low=deckVolume(uBanks[0],eye,d,sun,mu);
  vec4 mid=deckVolume(uBanks[1],eye,d,sun,mu);
  vec4 ice=deckIce(eye,d,sun,mu);
  // User-selected altitudes may invert the authored order.
  float a=uBanks[0].shape.x, b=uBanks[1].shape.x, c=uDeckSheet.x;
  if(a>b){float h=a;a=b;b=h;vec4 v=low;low=mid;mid=v;}
  vec4 cloud=c<a?deckOver(ice,deckOver(low,mid)):
    c<b?deckOver(low,deckOver(ice,mid)):deckOver(low,deckOver(mid,ice));
  cloud.a*=smoothstep(.018,.134,d.y);
  #ifdef CUSTOM_SKY
    if(uCustomSky>.5)cloud.rgb+=nightBounce(d)*(1.-.72*cloud.a);
  #endif
  #ifdef COAST_NIGHT
    #ifdef CUSTOM_SKY
      if(uCustomSky<.5)
    #endif
    cloud.rgb+=curtainLight(d)*(1.-.72*cloud.a);
  #endif
  return cloud;
}
#endif
`,Ot=Object.freeze(Object.defineProperty({__proto__:null,LAYERED_CLOUDS:ge},Symbol.toStringTag,{value:"Module"})),xe=`
  uniform highp sampler3D uCloudField;
  uniform vec4 uCloudShape; // floor, thickness, spatial frequency, seed
  float seaNoise(vec3 p){ return textureLod(uCloudField, p/64., 0.).r; }
  ${ge}
  float cumulus(vec3 p){
    float h = (p.y-uCloudShape.x)/uCloudShape.y;
    if(h<=0. || h>=1.) return 0.;
    vec3 q = p*uCloudShape.z + vec3(.006*uTime+uCloudShape.w, .001*uTime, .002*uTime);
    q.x += .33*h*h;
    float base = seaNoise(q*.63);
    q += .46*base;
    float core = .53*seaNoise(q)+.27*seaNoise(q*2.13+4.8)+.14*seaNoise(q*4.55)+.06*seaNoise(q*10.);
    float edge = smoothstep(.0,.13,h)*(1.-smoothstep(.52,1.,h));
    float bulk = core + .21*(base-.5) + uBcCover - .12*h*h - .22*(1.-edge);
    float curl = .051*(seaNoise(q*21.)-.5)+.028*(seaNoise(q*46.)-.5);
    return edge*smoothstep(.49,.665,bulk+curl);
  }
  float cloudOpticalDepth(vec3 p, vec3 light){
    // Expanding intervals retain near-field occlusion at the bright edges.
    return 13.*(.05*cumulus(p+light*.025) + .10*cumulus(p+light*.10)
              + .19*cumulus(p+light*.245) + .36*cumulus(p+light*.52)
              + .56*cumulus(p+light*.98));
  }
  vec4 bcClouds(vec3 d){
    #ifdef WEATHER_DECK
      if(uCloudStudy>.5)return layeredClouds(d);
    #endif
    if(d.y<.018) return vec4(0.);
    vec3 light = normalize(bcLight());
    float mu = clamp(dot(light,d),0.,1.);
    vec3 eye = cameraPosition*.001;
    float first = (uCloudShape.x-eye.y)/d.y;
    float end = min(first + uCloudShape.y/d.y, 28.);
    if(first>=end) return vec4(0.);
    #ifdef SEA_MIRROR
    const int steps = 16;
    #else
    const int steps = 40;
    #endif
    float stride = (end-first)/float(steps);
    vec3 p = eye + d*(first+.5*stride);
    vec3 radiance = vec3(0.);
    float T = 1.;
    for(int i=0; i<steps; i++,p+=d*stride){
      float rho = cumulus(p);
      if(rho<.001) continue;
      float tau = cloudOpticalDepth(p,light);
      // Three scattering orders: progressive angular broadening and shorter
      // effective optical paths model illumination diffusing into the core.
      float beam = exp(-tau);
      float single = (.65+.47*pow(mu,9.)+1.4*pow(mu,56.))*beam;
      float second = (.28+.09*mu*mu)*exp(-tau*.43);
      float third = .17*exp(-tau*.18);
      float h = (p.y-uCloudShape.x)/uCloudShape.y;
      vec3 ambient = uBcShade*(.72+.34*h);
      vec3 sun = mix(uBcLit,uBcWarm,.47*mu*step(.0,uSunDir.y));
      vec3 source = ambient + max(sun-ambient,vec3(0.))*(single+second+third);
      float a = 1.-exp(-rho*stride*13.);
      radiance += T*a*source;
      T *= 1.-a;
      if(T<.007) break;
    }
    float opacity = (1.-T)*uBcAlpha*smoothstep(.018,.135,d.y);
    // Keep the sun or moon visible behind a translucent fringe.
    opacity *= 1.-.78*smoothstep(.984,.9999,mu);
    vec3 cloud = radiance/max(.00001,1.-T);
    #ifdef CUSTOM_SKY
      if(uCustomSky>.5)cloud+=nightBounce(d)*(.25+.75*T);
    #endif
    #ifdef COAST_NIGHT
      #ifdef CUSTOM_SKY
        if(uCustomSky<.5)
      #endif
      cloud += curtainLight(d) * (.25+.75*T);
    #endif
    return vec4(cloud,opacity);
  }
  float bcShadow(vec3 g){
    #ifdef WEATHER_DECK
      if(uCloudStudy>.5)return deckShadow(g);
    #endif
    vec3 sun = normalize(bcLight());
    if(sun.y<.04) return 0.;
    vec3 start = g*.001;
    start += sun*((uCloudShape.x-start.y)/sun.y);
    return 1.-exp(-cloudOpticalDepth(start,sun));
  }
`,Pt=Object.freeze(Object.defineProperty({__proto__:null,MARINE_CLOUD:xe},Symbol.toStringTag,{value:"Module"})),Xe=`
  vec3 polarCurtains(vec3 d){
    vec2 axis = normalize(d.xz + vec2(0.00001));
    float t = uTime * 0.037;
    vec3 radiance = vec3(0.0);
    for (int i = 0; i < 2; i++) {
      float j = float(i);
      vec2 a = axis + vec2(4.0 * j + uAuroraSeed, 3.0 * j);
      float fold = skyNoise(a * 3.1 + vec2(t * 0.21, 0.0));
      float arc = 0.115 + 0.17 * j + 0.13 * fold
                + 0.085 * sin(4.8 * axis.x + 3.6 * axis.y + 4.3 * fold + j * 1.5 + t);
      float alt = d.y - arc;
      vec2 strand = a + vec2(0.064, -0.041) * alt + vec2(0.024 * fold, 0.003 * t);
      float rays = 0.48 * skyNoise(strand * 29.0) + 0.34 * skyNoise(strand * 88.0)
                 + 0.18 * skyNoise(strand * 205.0);
      float curtain = smoothstep(-0.042, 0.023, alt) * exp(-max(alt, 0.0) * 6.8);
      float veil = exp(-abs(alt - 0.11) * 5.4);
      float pulse = skyNoise(a * 5.5 + vec2(0.0, t * 0.32));
      float energy = curtain * (0.15 + 2.1 * rays * rays) + 0.14 * veil;
      vec3 tint = mix(uAuroraLow, uAuroraMid, smoothstep(-0.025, 0.14, alt + 0.08 * j));
      tint = mix(tint, uAuroraTop, smoothstep(0.10, 0.34, alt + 0.13 * (1.0 - fold)));
      radiance += tint * energy * (0.13 + 0.87 * pulse) * (1.0 - j * 0.34);
    }
    return radiance * (1.0 - smoothstep(0.70, 0.97, d.y));
  }
`,ie=`
  uniform vec3 uSunDir, uZenith, uHorizon, uGround, uSunColor, uCloudLit, uCloudShade, uGlow;
  uniform float uTime, uSunSize, uSunPower, uGradPow, uHaze;
  uniform float uCover, uCloudAlt, uCloudScale, uCloudSoft, uCloudDark, uCloudLayerHigh, uCloudBase, uCloudVert;
  uniform float uStars, uAurora, uAuroraSeed, uAuroraStyle, uMoon, uRainbow, uSunRays, uCityGlow, uGlowBelow;
  uniform vec3 uMoonDir, uCityColor;
  uniform vec3 uAuroraLow, uAuroraMid, uAuroraTop;

  float skyHash(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float skyHash2(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }   // sin-free: sin() hashes band and block on real GPUs
  float skyNoise(vec2 p){
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(skyHash2(i), skyHash2(i + vec2(1, 0)), f.x), mix(skyHash2(i + vec2(0, 1)), skyHash2(i + vec2(1, 1)), f.x), f.y);
  }
  float skyFbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 5; i++) { s += a * skyNoise(p); p = p * 2.03 + vec2(17.1, 9.2); a *= 0.5; } return s; }

  ${Xe}
  /* cellular puffs: round blobs of random size per cell, so clouds read as separate cumulus with gaps between them */
  float skyCell(vec2 p){
    vec2 i = floor(p), f = fract(p); float m = 0.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      vec2 g = vec2(float(x), float(y));
      vec2 o = vec2(skyHash2(i + g), skyHash2(i + g + 17.3));
      float r = 0.30 + 0.34 * skyHash2(i + g + 3.1);
      float dd = length(g + o - f) / r;
      m = max(m, smoothstep(1.0, 0.25, dd) * (0.55 + 0.45 * skyHash2(i + g + 9.0)));
    }
    return m;
  }
  /* cumulus layer: density on a plane at altitude uCloudAlt */
  float cloudDensity(vec2 p){
    float big = skyCell(p * 0.5);
    float mid = skyCell(p * 1.1 + 4.2);
    float small = skyCell(p * 2.6 + 8.7);
    float d = (big * 0.62 + mid * 0.42) * (0.75 + 0.55 * small) * (0.6 + 0.8 * skyFbm(p * 1.7));   // lumpy union of bumps, ragged edge
    float thr = 0.62 - 0.4 * uCover;
    return smoothstep(thr, thr + uCloudSoft, d);
  }

  #ifdef CUSTOM_SKY
    uniform float uCustomSky;
    vec3 customNight(vec3 d);
    vec3 nightBounce(vec3 d);
    #ifndef COAST_SKY
      uniform float uUpperTime;
    #endif
  #endif
  #ifdef COAST_SKY
    vec3 upperSky(vec3 d,vec3 clearSky);
    #ifdef COVE_TRAIL
      vec3 studyArc(vec3 d,vec3 col);
    #endif
    vec3 curtainLight(vec3 d);
  #endif
  vec3 skyColor(vec3 d){
    float sunUp = smoothstep(-0.12, 0.08, uSunDir.y);       // 0 at night, 1 by day
    float h = d.y;
    float sd = max(dot(d, uSunDir), 0.0);

    /* gradient: ground haze below the horizon, horizon band, then zenith */
    vec3 col = mix(uHorizon, uZenith, pow(clamp(h, 0.0, 1.0), uGradPow));
    col = mix(col, uGround, smoothstep(0.0, -0.35, h));
    /* warm scattering toward the sun, a broad one and a tight one */
    /* uGlowBelow (default 1) keeps or fades the additive glows under the horizon (a view down past a near edge) */
    float below = mix(uGlowBelow, 1.0, smoothstep(-0.12, 0.0, h));
    col += uGlow * (pow(sd, 6.0) * 0.10 + pow(sd, 40.0) * 0.45) * (1.0 - clamp(h * 1.4, 0.0, 0.7)) * below;
    /* sun disc with a soft edge and a bright core */
    float disc = smoothstep(uSunSize, uSunSize * 0.82, 1.0 - sd);
    col += uSunColor * (disc * uSunPower + pow(sd, 900.0) * uSunPower * 0.6);

    /* stars: fixed cells, steady brightness (no twinkle) */
    bool legacySky=true;
    #ifdef CUSTOM_SKY
      legacySky=uCustomSky<.5;
      if(!legacySky)col+=customNight(d);
    #endif
    if (legacySky && uStars > 0.0 && h > 0.0) {
      vec3 q = d * 260.0; vec3 c = floor(q); float r = skyHash(c);
      float star = step(0.9965, r) * smoothstep(0.32, 0.0, length(fract(q) - 0.5)) * (0.45 + 0.4 * skyHash(c + 7.0));
      col += vec3(0.9, 0.95, 1.0) * star * uStars * (1.0 - sunUp) * smoothstep(0.0, 0.15, h);
    }

    /* aurora (Lux / Photon style): style 0 stacked curtains, 1 folded ribbons, 2 vertical ray corona, 3 low arcs */
    if (legacySky && uAurora > 0.001 && h > 0.04) {
      vec3 a = vec3(0.0);
      float az0 = atan(d.x, -d.z);
      if (uAuroraStyle > 2.5) {
        a = polarCurtains(d);
      } else if (uAuroraStyle < 1.5) {
        for (int i = 0; i < 10; i++) {
          float fi = float(i) / 9.0;
          float alt = mix(2.2, 5.5, fi);
          float t = alt / h;
          vec2 p = d.xz * t * 0.16 + vec2(uAuroraSeed, uTime * 0.012);
          if (uAuroraStyle > 0.5) p.x += sin(p.y * 2.3 + uTime * 0.05 + fi * 3.0) * 0.55;   // folds
          float ridge = 1.0 - abs(2.0 * skyFbm(vec2(p.x * 0.9, p.y * 0.35)) - 1.0);
          float curtain = pow(ridge, mix(5.0, 9.0, step(0.5, uAuroraStyle))) * smoothstep(0.0, 0.35, skyFbm(p * 0.5 + 9.0));
          vec3 c = mix(uAuroraLow, mix(uAuroraMid, uAuroraTop, smoothstep(0.45, 1.0, fi)), smoothstep(0.0, 0.55, fi));
          a += c * curtain * (0.35 + 0.65 * (1.0 - fi)) / 10.0;
        }
      } else {
        float arc = smoothstep(0.55, 0.0, abs(h - 0.42 - 0.12 * skyNoise(vec2(az0 * 2.0 + uAuroraSeed, uTime * 0.01))));
        float rays = pow(skyNoise(vec2(az0 * 38.0 + uAuroraSeed, uTime * 0.03)), 2.0) * (0.6 + 0.8 * skyNoise(vec2(az0 * 5.0, 3.0)));
        float up = smoothstep(0.04, 0.2, h) * (1.0 - smoothstep(0.3, 0.95, h));
        vec3 c = mix(uAuroraLow, uAuroraTop, smoothstep(0.1, 0.8, h));
        a += c * rays * arc * up * 0.9 + uAuroraMid * arc * up * 0.12;
      }
      col += a * uAurora * 3.0 * (1.0 - sunUp) * smoothstep(0.04, uAuroraStyle > 2.5 ? 0.16 : 0.3, h);
    }

    /* moon: disc and halo */
    if (uMoon > 0.0) {
      float md = max(dot(d, uMoonDir), 0.0);
      col += vec3(0.85, 0.9, 1.0) * (smoothstep(0.00042, 0.00028, 1.0 - md) * 2.2 + pow(md, 300.0) * 0.5 + pow(md, 24.0) * 0.07) * uMoon;
    }

    /* rainbow opposite the sun: 40 to 43 degrees from the antisolar point, only while the sun is up and the sky is clear */
    if (uRainbow > 0.0 && sunUp > 0.1 && h > 0.0) {
      float ang = acos(clamp(dot(d, -uSunDir), -1.0, 1.0));
      float t = (ang - 0.70) / 0.075;
      if (t > 0.0 && t < 1.0) {
        vec3 rb = clamp(abs(mod(t * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
        col = mix(col, col + rb * 0.7, uRainbow * sin(t * 3.14159) * sunUp * smoothstep(0.0, 0.1, h));
      }
    }

    /* crepuscular rays: angular streaks around the sun, strongest when the sun is low */
    if (uSunRays > 0.0 && sunUp > 0.0) {
      vec3 sr = normalize(cross(uSunDir, vec3(0.0, 1.0, 0.0001))), su = cross(sr, uSunDir);
      float ang = atan(dot(d, su), dot(d, sr));
      float streak = skyNoise(vec2(ang * 7.0, uTime * 0.01)) * 0.6 + skyNoise(vec2(ang * 19.0, 4.0)) * 0.4;
      col += uGlow * pow(sd, 3.0) * streak * uSunRays * (1.0 - clamp(uSunDir.y * 1.5, 0.0, 0.8));
    }

    /* city glow hugging the horizon on the far side */
    col += uCityColor * uCityGlow * pow(1.0 - clamp(h * 3.0, 0.0, 1.0), 3.0) * below * (1.0 - sunUp);

    /* cumulus + high cirrus.  Low in the sky the clouds are mapped on a cylinder (azimuth, elevation) so they keep their
       height as tall towers; overhead they are mapped on a plane.  The two blend between 16 and 30 degrees.  A flat
       base cuts every cloud at constant elevation (the look of Complementary's cumulus). */
    if (h > 0.01 && uCover > 0.0) {
      float az = atan(d.x, -d.z);
      float sunAz = atan(uSunDir.x, -uSunDir.z);
      float wP = smoothstep(0.28, 0.5, h), wC = 1.0 - wP;
      vec2 drift = vec2(uTime * 0.004, uTime * 0.0015);
      float dens = 0.0, shC = 0.0, shP = 0.0;
      if (wC > 0.001) {
        vec2 p = vec2(az * 4.0, h * uCloudVert) * uCloudScale * 2.2 + drift;
        float dA = sunAz - az; dA = dA - 6.2831853 * floor((dA + 3.1415927) / 6.2831853);
        vec2 ts = normalize(vec2(dA * 2.0, (uSunDir.y - h) * 4.0 + 0.0001)) * 0.2;
        float dc = cloudDensity(p);
        if (dc > 0.002) shC = cloudDensity(p + ts) * 0.4 + cloudDensity(p + ts * 2.6) * 0.35 + cloudDensity(p + ts * 5.5) * 0.25;
        dens += dc * wC;
      }
      if (wP > 0.001) {
        float t = uCloudAlt / (h + 0.22);
        vec2 p = d.xz * t * uCloudScale + drift;
        vec2 toSun = normalize(uSunDir.xz + 1e-4) * 0.16;
        float dp = cloudDensity(p);
        if (dp > 0.002) shP = cloudDensity(p + toSun) * 0.4 + cloudDensity(p + toSun * 2.6) * 0.35 + cloudDensity(p + toSun * 5.5) * 0.25;
        dens += dp * wP;
      }
      dens *= smoothstep(uCloudBase, uCloudBase + 0.05, h);
      if (dens > 0.002) {
        float sh = shC * wC + shP * wP;
        float lit = smoothstep(0.0, 1.0, clamp(1.0 - sh * uCloudDark, 0.0, 1.0));
        vec3 body = mix(uCloudShade, uCloudLit, lit);
        float edge = clamp(1.0 - dens * 1.6, 0.0, 1.0);                  // thin edges catch the sun
        body += uSunColor * pow(sd, 8.0) * edge * 0.25 * lit;
        body *= mix(0.35, 1.0, sunUp);                                    // night clouds are dim
        float fade = smoothstep(0.0, 0.2, h);                             // melt into the horizon haze
        col = mix(col, mix(body, uHorizon, uHaze * (1.0 - fade)), dens * fade);
      }
      if (uCloudLayerHigh > 0.0) {
        float t2 = (uCloudAlt * 2.6) / h;
        vec2 q = d.xz * t2 * uCloudScale * vec2(0.5, 1.8) + vec2(uTime * 0.002, 4.0);
        float ci = smoothstep(0.58, 0.95, skyFbm(q * 1.4)) * smoothstep(0.02, 0.25, h);
        col = mix(col, mix(uCloudLit, uGlow, 0.35 * pow(sd, 3.0)), ci * uCloudLayerHigh * (0.4 + 0.6 * sunUp));
      }
    }
    #ifdef COAST_SKY
      #ifdef COVE_TRAIL
        col=studyArc(d,col);
      #endif
      return upperSky(d,col);
    #else
      return col;
    #endif
  }
`,Ye=`
  varying vec3 vDir;
  void main(){
    vDir = normalize(position);
    vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = p.xyww; /* at the far plane */
  }`,Ze=`
  varying vec3 vDir;
  uniform float uExposure;
  ${ie}
  void main(){
    gl_FragColor = vec4(skyColor(normalize(vDir)) * uExposure, 1.0);
  }`,D=e=>new g(e);function Se(e={}){const a=new z(...e.sunDir||[.4,.45,-.8]).normalize(),t={cover:.5,alt:1,scale:.35,soft:.28,dark:1.1,high:0,base:.015,vert:7,lit:16775920,shade:9084344,...e.clouds||{}},s={low:4259728,mid:3203280,top:10510591,seed:3,...e.auroraColors||{}};return{uTime:{value:0},uSunDir:{value:a},uZenith:{value:D(e.zenith??3832024)},uHorizon:{value:D(e.horizon??13164788)},uGround:{value:D(e.ground??6982312)},uSunColor:{value:D(e.sunColor??16773328)},uGlow:{value:D(e.glow??16763024)},uSunSize:{value:e.sunSize??9e-4},uSunPower:{value:e.sunPower??6},uGradPow:{value:e.gradPow??.55},uHaze:{value:e.haze??.75},uCover:{value:t.cover},uCloudAlt:{value:t.alt},uCloudScale:{value:t.scale},uCloudSoft:{value:t.soft},uCloudDark:{value:t.dark},uCloudLayerHigh:{value:t.high},uCloudBase:{value:t.base},uCloudVert:{value:t.vert},uCloudLit:{value:D(t.lit)},uCloudShade:{value:D(t.shade)},uStars:{value:e.stars??0},uAurora:{value:e.aurora??0},uAuroraSeed:{value:s.seed},uAuroraStyle:{value:e.auroraStyle??0},uMoon:{value:e.moon??0},uMoonDir:{value:new z(...e.moonDir||[-.4,.5,-.75]).normalize()},uRainbow:{value:e.rainbow??0},uSunRays:{value:e.sunRays??0},uCityGlow:{value:e.cityGlow??0},uGlowBelow:{value:e.glowBelow??1},uCityColor:{value:D(e.cityColor??16744640)},uAuroraLow:{value:D(s.low)},uAuroraMid:{value:D(s.mid)},uAuroraTop:{value:D(s.top)},uExposure:{value:e.exposure??1}}}function Je(e={}){const a=Se(e),t=new M({uniforms:a,vertexShader:Ye,fragmentShader:Ze,side:ve,depthWrite:!1,depthTest:!0,fog:!1}),s=new N(new me(1,48,24),t);return s.name="skyDome",s.renderOrder=-1e3,s.frustumCulled=!1,s.layers.set(j),s.scale.setScalar(e.radius??300),s.onBeforeRender=(r,o,i)=>s.position.copy(i.position),s.userData.uniforms=a,s.userData.update=r=>{a.uTime.value=r},s.userData.dispose=()=>{s.geometry.dispose(),t.dispose()},s}const Rt=Object.freeze(Object.defineProperty({__proto__:null,SKY_GLSL:ie,skyDome:Je,skyUniforms:Se},Symbol.toStringTag,{value:"Module"})),Qe=e=>({uBcLit:{value:new g(e.bc.lit)},uBcShade:{value:new g(e.bc.shade)},uBcWarm:{value:new g(e.bc.warm)},uBcCover:{value:e.bc.cover},uBcAlpha:{value:e.bc.alpha}}),be=`
  uniform float uTime; uniform vec3 uSunDir, uMoonDir;
`,ne=`
  uniform vec3 uBcLit, uBcShade, uBcWarm;
  uniform float uBcCover, uBcAlpha;
  // The sand also includes this block without the sky shader.
  float bcH(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float skyNoiseB(vec2 p){
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(bcH(i), bcH(i + vec2(1, 0)), f.x), mix(bcH(i + vec2(0, 1)), bcH(i + vec2(1, 1)), f.x), f.y);
  }
  // One wind field for the visible deck, its reflection and the shadow on the strand.
  vec2 bcPlane(vec3 d){
    return d.xz * (2.05 / (max(d.y, 0.0) + 0.22)) + vec2(0.006, 0.002) * uTime + vec2(8.7, 2.3);
  }
  // The long masses break into scalloped edges. Rotate successive octaves so the
  // noise grid cannot line up with the horizon. Filter before thresholding.
  float bcMass(vec2 p, float foot){
    vec2 warp = vec2(skyNoiseB(p * 0.77), skyNoiseB(p * 0.77 + 31.0));
    vec2 q = p + 0.58 * (warp - 0.5);
    float m = 0.0, a = 0.49;
    for(int i = 0; i < 6; ++i){
      float keep = 1.0 - smoothstep(0.32, 0.88, foot);
      m += a * (skyNoiseB(q) - 0.5) * keep;
      q = mat2(1.68, 1.27, -1.27, 1.68) * q + 13.6;
      a *= 0.55;
      foot *= 2.1;
    }
    return m + uBcCover;
  }
  vec3 bcLight(){ return uSunDir.y > 0.0 ? uSunDir : uMoonDir; }
  #ifdef MARINE_VOLUME
  ${xe}
  #else
  vec4 bcClouds(vec3 d){
    vec2 p = bcPlane(d);
    float foot = min(length(fwidth(p)), 0.25);
    float h = d.y;
    if (h < 0.012) return vec4(0.0);
    float m = bcMass(p, foot);
    float sd = clamp(dot(d, bcLight()), 0.0, 1.0);
    float air = smoothstep(0.012, 0.18, h);
    // Keep a break around the disc. In backlight, transmit through thin edges.
    float density = smoothstep(-0.012, 0.105 + foot * 0.24, m - 0.18 * pow(sd, 145.0));
    if (density < 0.001) return vec4(0.0);
    vec2 light = normalize(bcLight().xz + 1e-4);
    float rim = bcMass(p + light * 0.085, foot);
    float bank = bcMass(p + light * 0.34, foot);
    float trans = exp(-6.5 * max(0.0, rim) - 4.0 * max(0.0, bank));
    float lightFace = clamp(0.27 + (m - rim) * 2.6 + trans * 0.68 - m * 0.75, 0.0, 1.0);
    vec3 c = mix(uBcShade, uBcLit, lightFace);
    float forward = pow(sd, 9.0) + 1.25 * pow(sd, 45.0);
    vec3 scatter = uSunDir.y > 0.0 ? uBcWarm : uBcLit;
    c += scatter * forward * (0.06 + 0.32 * trans + 0.16 * (1.0 - density));
    return vec4(c, density * air * uBcAlpha);
  }
  float bcShadow(vec3 g){
    // A low virtual ceiling keeps the penumbra on a walkable scale.
    vec3 ray = normalize(g + bcLight() * (55.0 / max(0.18, bcLight().y)));
    return smoothstep(0.0, 0.15, bcMass(bcPlane(ray), 0.12));
  }
  #endif
`,et=`
  varying vec3 vDir;
  void main(){
    vDir = normalize(position);
    vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = p.xyww;
  }`;function tt(e,a,t){const s={...a,...t},r=new M({uniforms:s,vertexShader:et,side:ve,transparent:!0,depthWrite:!1,depthTest:!0,fog:!1,fragmentShader:`
      varying vec3 vDir;
      ${ie}
      ${ne}
      void main(){
        vec4 c = bcClouds(normalize(vDir));
        if (c.a < 0.002) discard;
        gl_FragColor = vec4(c.rgb, c.a);
      }`}),o=new N(new me(1,48,24),r);return o.name="cloudDeck",o.renderOrder=-999,o.frustumCulled=!1,o.layers.set(j),o.scale.setScalar(590),o.onBeforeRender=(i,n,l)=>o.position.copy(l.position),o.userData.dynamic=!0,e.add(o),o}const Ut=Object.freeze(Object.defineProperty({__proto__:null,BC_GLSL:ne,BC_NOISE:be,bcUniforms:Qe,buildCloudLayer:tt},Symbol.toStringTag,{value:"Module"})),Ce=`
  float h21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
`;function at(e){let a=e>>>0||1;return()=>(a=a*1664525+1013904223>>>0)/4294967296}function ot(e={}){const{pos:a=[0,0,0],height:t=6,spread:s=1.4,size:r=1.2,count:o=28,speed:i=.12,wind:n=[.6,.2],seed:l=1,glow:v=0}=e,p=new g(e.color??9079446),f=new g(e.colorTop??e.color??13158612),d=e.opacity??.5,m=e.decay??1.4,c=e.edge??.9,y=e.near??0,h=at(l),b=new U(1,1),w=new Ue;w.index=b.index,w.attributes.position=b.attributes.position,w.attributes.uv=b.attributes.uv;const T=new Float32Array(o),F=new Float32Array(o*2);for(let S=0;S<o;S++)T[S]=(S+h()*.8)/o,F[S*2]=h(),F[S*2+1]=h();w.setAttribute("aPhase",new fe(T,1)),w.setAttribute("aSeed",new fe(F,2)),w.instanceCount=o;const O=new M({transparent:!0,depthWrite:!1,fog:!1,uniforms:{uTime:{value:0},uPos:{value:new z(...a)},uHeight:{value:t},uSpread:{value:s},uSize:{value:r},uSpeed:{value:i},uWind:{value:new Le(...n)},uColor:{value:p},uTop:{value:f},uOpacity:{value:d},uGlow:{value:v},uGlowColor:{value:new g(e.glowColor??16751184)},uDecay:{value:m},uEdge:{value:c},uNear:{value:y}},vertexShader:`
      attribute float aPhase; attribute vec2 aSeed;
      uniform float uTime, uHeight, uSpread, uSize, uSpeed; uniform vec3 uPos; uniform vec2 uWind;
      varying vec2 vUv; varying float vAge; varying vec2 vSeed; varying float vDepth;
      void main(){
        float age = fract(uTime * uSpeed + aPhase);
        vAge = age; vSeed = aSeed; vUv = uv;
        vec3 c = uPos;
        c.y += age * uHeight;
        c.xz += uWind * age * age * uHeight * 0.5;
        float ang = aSeed.x * 6.2831 + uTime * 0.15 * (aSeed.y - 0.5);
        c.xz += vec2(cos(ang), sin(ang)) * uSpread * age * (0.3 + aSeed.y);
        float sz = uSize * (0.35 + age * 2.4) * (0.7 + 0.6 * aSeed.y);
        vec4 mv = viewMatrix * vec4(c, 1.0);
        mv.xy += position.xy * sz;
        vDepth = -mv.z;
        gl_Position = projectionMatrix * mv;
      }`,fragmentShader:`
      uniform vec3 uColor, uTop, uGlowColor; uniform float uOpacity, uGlow, uTime, uDecay, uEdge, uNear;
      varying vec2 vUv; varying float vAge; varying vec2 vSeed; varying float vDepth;
      ${Ce}
      void main(){
        vec2 p = vUv - 0.5;
        float r = length(p) * 2.0;
        float n = fbm(p * 3.2 + vSeed * 17.0 + vec2(0.0, -uTime * 0.05));
        float blob = smoothstep(1.0, 0.15, r + (n - 0.5) * uEdge);
        float life = smoothstep(0.0, 0.08, vAge) * pow(1.0 - vAge, uDecay);
        float a = blob * life * uOpacity;
        if (uNear > 0.0) a *= smoothstep(uNear * 0.35, uNear, vDepth);
        vec3 col = mix(uColor, uTop, smoothstep(0.0, 0.8, vAge));
        col = mix(col, uGlowColor, uGlow * (1.0 - smoothstep(0.0, 0.3, vAge)) * 0.8);
        col *= 0.75 + 0.35 * n;
        gl_FragColor = vec4(col, a);
      }`}),k=new N(w,O);return k.name="smokePlume",k.frustumCulled=!1,k.renderOrder=8,k.layers.set(j),k.userData.dynamic=!0,k.userData.update=S=>{O.uniforms.uTime.value=S},k.userData.dispose=()=>{w.dispose(),O.dispose()},k}function Lt(e={}){var d,m;const{size:a=[60,60],y:t=.3,layers:s=4,height:r=1.4,scale:o=.12,speed:i=.01,seed:n=2}=e,l=new g(e.color??13160672),v=e.opacity??.22,p=new Ee;p.name="groundMist";const f=[];for(let c=0;c<s;c++){const y=new M({transparent:!0,depthWrite:!1,fog:!1,side:se,uniforms:{uTime:{value:0},uColor:{value:l},uOpacity:{value:v/Math.sqrt(s)},uScale:{value:o},uSpeed:{value:i*(.7+.6*((c*7+n)%5)/5)},uOff:{value:c*13.7+n}},vertexShader:"varying vec2 vUv; varying vec3 vW; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
        uniform vec3 uColor; uniform float uTime, uOpacity, uScale, uSpeed, uOff; varying vec2 vUv; varying vec3 vW;
        ${Ce}
        void main(){
          vec2 e = min(vUv, 1.0 - vUv); float edge = smoothstep(0.0, 0.25, min(e.x, e.y));
          float n = fbm(vW.xz * uScale + vec2(uTime * uSpeed, uOff)) * 0.7 + fbm(vW.xz * uScale * 2.7 - vec2(uOff, uTime * uSpeed * 1.6)) * 0.3;
          float d = smoothstep(0.38, 0.8, n);
          gl_FragColor = vec4(uColor, d * edge * uOpacity);
        }`});f.push(y);const h=new N(new U(a[0],a[1]),y);h.rotation.x=-Math.PI/2,h.position.y=t+(s>1?c/(s-1)*r:0),h.renderOrder=7,h.layers.set(j),p.add(h)}return p.position.set(((d=e.pos)==null?void 0:d[0])??0,0,((m=e.pos)==null?void 0:m[1])??0),p.userData.dynamic=!0,p.userData.update=c=>{for(const y of f)y.uniforms.uTime.value=c},p.userData.dispose=()=>{p.traverse(c=>{c.isMesh&&(c.geometry.dispose(),c.material.dispose())})},p}const st=`
  uniform float uTime, uSize, uScale;
  uniform vec3 uBox0, uBoxSize, uFocus; uniform float uFocusR;
  attribute vec4 aSeed;
  varying float vA;
  void main(){
    vec3 p = uBox0 + uBoxSize * aSeed.xyz;
    float t = uTime * (0.012 + aSeed.w * 0.016); /* slow drift: fast specks read as flicker */
    p += vec3(sin(t * 3.1 + aSeed.w * 40.0), sin(t * 2.3 + aSeed.x * 31.0) * 0.6 + t * 0.1, cos(t * 2.7 + aSeed.y * 27.0)) * 0.18;
    p = uBox0 + mod(p - uBox0, uBoxSize);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    float tw = 0.8 + 0.2 * sin(uTime * 0.07 + aSeed.z * 20.0); /* no twinkle: brightness stays steady */
    float f = uFocusR > 0.0 ? 1.0 - smoothstep(0.0, uFocusR, distance(p, uFocus)) : 1.0;
    vA = tw * f * (0.4 + 0.6 * aSeed.w);
    gl_PointSize = clamp(uSize * uScale * (0.6 + aSeed.w * 0.8) / max(0.2, -mv.z), 1.0, 5.0);
  }`,rt=`
  uniform vec3 uColor; uniform float uOpacity; varying float vA;
  void main(){
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float a = smoothstep(1.0, 0.0, d); a *= a;
    gl_FragColor = vec4(uColor, a * vA * uOpacity);
  }`;function pe({box:e,count:a=200,color:t=16769728,size:s=.03,opacity:r=.5,focus:o=null,seed:i=5,height:n=1080}={}){const l=X(i),v=new Float32Array(a*4);for(let m=0;m<v.length;m++)v[m]=l();const p=new he;p.setAttribute("position",new V(new Float32Array(a*3),3)),p.setAttribute("aSeed",new V(v,4));const f=new M({uniforms:{uTime:{value:0},uSize:{value:s},uScale:{value:n*.5},uBox0:{value:new z(e[0],e[1],e[2])},uBoxSize:{value:new z(e[3]-e[0],e[4]-e[1],e[5]-e[2])},uFocus:{value:new z(...o?o.pos:[0,0,0])},uFocusR:{value:o?o.radius:0},uColor:{value:new g(t)},uOpacity:{value:r}},vertexShader:st,fragmentShader:rt,transparent:!0,depthWrite:!1,blending:re}),d=new ye(p,f);return d.frustumCulled=!1,d.layers.set(j),d.name="motes",d.userData.update=m=>{f.uniforms.uTime.value=m},d.userData.dispose=()=>{p.dispose(),f.dispose()},d}const x={surf:3.3,floor:-2.5,back:-16,side:9},ke={value:0},it=`varying vec3 vUwP;
varying vec3 vUwN;
uniform float uUwT;
uniform float uUwS;
`,nt=`
{ float uwh = clamp( position.y, 0.0, 3.0 );
  vec3 uwo = vec3( 0.0 );
  #ifdef USE_INSTANCING
    uwo = instanceMatrix[ 3 ].xyz;
  #endif
  float uwph = uwo.x * 1.7 + uwo.z * 2.3;
  transformed.x += sin( uUwT * 0.8 + uwh * 2.4 + uwph ) * uUwS * uwh * uwh;
  transformed.z += sin( uUwT * 0.65 + uwh * 2.1 + uwph * 1.3 ) * uUwS * 0.6 * uwh * uwh; }
`,ut=`
{ vec4 uwp = vec4( transformed, 1.0 );
  vec3 uwn = normal;
  #ifdef USE_INSTANCING
    uwp = instanceMatrix * uwp;
    uwn = mat3( instanceMatrix ) * uwn;
  #endif
  vUwP = ( modelMatrix * uwp ).xyz;
  vUwN = normalize( mat3( modelMatrix ) * uwn ); }
`,lt=`
varying vec3 vUwP;
varying vec3 vUwN;
uniform float uUwT;
uniform float uUwK;
uniform float uUwC;
`,ct=`
{ vec3 P = vUwP;
  float full = distance( cameraPosition, P );
  float frac = cameraPosition.z < 0.0 ? 1.0 : clamp( -P.z / max( 1e-3, cameraPosition.z - P.z ), 0.0, 1.0 );
  float path = full * frac;
  /* caustics on up-facing surfaces, fading with depth below the surface */
  /* tiling caustic network (iterated domain warp, bright thin cells), two scales drifting against each other */
  vec2 q = P.xz * 2.0 + vec2( P.y * 0.25, -P.y * 0.15 );
  float c = 0.0;
  for ( int s = 0; s < 2; s ++ ) {
    float sc = s == 0 ? 1.0 : 1.65;
    float tt = uUwT * ( s == 0 ? 0.3 : -0.22 ) + 20.0;
    vec2 pp = mod( q * sc, 6.2831853 ) - 250.0;
    vec2 ii = pp;
    float cc = 1.0;
    for ( int n = 0; n < 4; n ++ ) {
      float t2 = tt * ( 1.0 - 3.5 / float( n + 1 ) );
      ii = pp + vec2( cos( t2 - ii.x ) + sin( t2 + ii.y ), sin( t2 - ii.y ) + cos( t2 + ii.x ) );
      cc += 1.0 / length( vec2( pp.x / ( sin( ii.x + t2 ) / 0.006 ), pp.y / ( cos( ii.y + t2 ) / 0.006 ) ) );
    }
    cc /= 4.0;
    cc = 1.17 - pow( cc, 1.4 );
    c += pow( abs( cc ), 8.0 ) * ( s == 0 ? 1.0 : 0.55 );
  }
  c = clamp( c, 0.0, 1.6 );
  float up = 0.12 + 0.88 * smoothstep( 0.05, 0.8, vUwN.y );
  float nearSurf = smoothstep( ${x.floor.toFixed(1)} - 1.0, ${x.surf.toFixed(1)}, P.y );
  gl_FragColor.rgb += vec3( 0.22, 0.68, 0.60 ) * c * up * ( 0.2 + 0.8 * nearSurf ) * uUwC * 0.45;
  /* absorption + in-scatter toward a depth graded water colour */
  gl_FragColor.rgb *= exp( -path * vec3( 0.32, 0.08, 0.065 ) * uUwK );
  float h = smoothstep( -2.2, ${x.surf.toFixed(1)} + 0.3, P.y + 0.12 * cameraPosition.y );
  vec3 deep = vec3( 0.005, 0.024, 0.032 ); /* near-black teal, never #000 at the deep floor and back wall */
  vec3 mid = vec3( 0.003, 0.045, 0.075 );
  vec3 top = vec3( 0.025, 0.28, 0.36 );
  vec3 wc = mix( mix( deep, mid, smoothstep( 0.0, 0.5, h ) ), top, smoothstep( 0.5, 1.0, h ) );
  float fog = 1.0 - exp( -max( 0.0, path - 1.2 ) * 0.15 * uUwK );
  gl_FragColor.rgb = mix( gl_FragColor.rgb, wc, fog ); }
`;function ue(e,{k:a=1,caustic:t=1,sway:s=0,surf:r=x.surf,floor:o=x.floor}={}){const i=r!==x.surf||o!==x.floor,n=e.onBeforeCompile,l=e.customProgramCacheKey?e.customProgramCacheKey():"";return e.onBeforeCompile=(v,p)=>{n&&n.call(e,v,p),v.uniforms.uUwT=ke,v.uniforms.uUwK={value:a},v.uniforms.uUwC={value:t},v.uniforms.uUwS={value:s};let f=ct,d=lt;i&&(v.uniforms.uUwSurf={value:r},v.uniforms.uUwFloor={value:o},d+=`uniform float uUwSurf;
uniform float uUwFloor;
`,f=f.replace(`${x.floor.toFixed(1)} - 1.0`,"uUwFloor - 1.0").replace(`${x.surf.toFixed(1)}, P.y`,"uUwSurf, P.y").replace(`${x.surf.toFixed(1)} + 0.3`,"uUwSurf + 0.3")),v.vertexShader=v.vertexShader.replace("#include <common>",`#include <common>
${it}`).replace("#include <project_vertex>",`#include <project_vertex>
${ut}`).replace("#include <begin_vertex>",`#include <begin_vertex>
${s>0?nt:""}`),v.fragmentShader=v.fragmentShader.replace("#include <common>",`#include <common>
${d}`).replace("#include <fog_fragment>",`${f}
#include <fog_fragment>`)},e.customProgramCacheKey=()=>`uw${s>0?"s":""}${i?`b${r},${o}`:""}|${l}`,e.fog=!1,e.userData.uw=!0,e}const R=new Map;function ze(e,a={},t={}){const s=`t|${e}|${JSON.stringify(a,(r,o)=>o&&o.isTexture?o.uuid:o)}|${JSON.stringify(t)}`;return R.has(s)||R.set(s,ue(we(e,{...a,uniq:!0}),t)),R.get(s)}function ft(e,a={},t={}){const s=`f|${e}|${JSON.stringify(a,(r,o)=>o&&o.isTexture?o.uuid:o)}|${JSON.stringify(t)}`;return R.has(s)||R.set(s,ue(qe(e,{...a,uniq:!0}),{caustic:0,...t})),R.get(s)}function dt(e,a=.25,t={},s={}){const r=new g(e).multiplyScalar(a);return ze(e,{...t,emissive:r.getHex()},s)}const Et=Object.freeze(Object.defineProperty({__proto__:null,W:x,uTime:ke,underwater:ue,uwFlat:ft,uwLit:dt,uwToon:ze},Symbol.toStringTag,{value:"Module"})),Te=`
  float h21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
`,Z=`
  float caustic(vec2 p0, float t){
    vec2 pp = mod(p0, 6.2831853) - 250.0, ii = pp; float cc = 1.0;
    for (int n = 0; n < 4; n++) {
      float t2 = (t + 20.0) * (1.0 - 3.5 / float(n + 1));
      ii = pp + vec2(cos(t2 - ii.x) + sin(t2 + ii.y), sin(t2 - ii.y) + cos(t2 + ii.x));
      cc += 1.0 / length(vec2(pp.x / (sin(ii.x + t2) / 0.006), pp.y / (cos(ii.y + t2) / 0.006)));
    }
    cc /= 4.0; cc = 1.17 - pow(cc, 1.4);
    return pow(abs(cc), 8.0);
  }
`,pt=(e,a)=>new M({transparent:!0,depthWrite:!1,blending:re,side:se,fog:!1,uniforms:{uT:{value:0},uColor:{value:new g(e)},uI:{value:a},uSeed:{value:0},uTop:{value:x.surf},uBot:{value:x.floor}},vertexShader:"varying vec3 vW; varying vec3 vN; varying vec2 vUv; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal); gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
    uniform float uT, uI, uSeed, uTop, uBot; uniform vec3 uColor; varying vec3 vW; varying vec3 vN; varying vec2 vUv;
    ${Te}
    void main(){
      vec3 V = normalize(cameraPosition - vW);
      float facing = abs(dot(normalize(vN), V));
      float edge = pow(facing, 1.6);                              /* the cone fades toward its silhouette: reads as a volume */
      float v = clamp((vW.y - uBot) / (uTop - uBot), 0.0, 1.0);    /* 1 at the surface */
      float vert = pow(v, 1.5) * smoothstep(0.0, 0.22, 1.0 - v);   /* strongest a little under the surface (a slow top fade: no stripe along the surface line), gone at the floor */
      float band = 0.55 + 0.45 * vn(vec2(vUv.x * 6.0 + uSeed, v * 5.0 - uT * 0.05));      /* drifting light and dark bands along the shaft */
      float pulse = 0.7 + 0.3 * sin(uT * 0.18 + uSeed * 4.0);
      float dist = distance(cameraPosition, vW);
      float near = smoothstep(0.4, 2.5, dist);   /* no hard slab when the camera nears a shaft */
      float far = mix(1.0, 0.2, smoothstep(7.0, 15.0, dist));   /* the water swallows the far shafts: no pale band stacked on the back wall */
      gl_FragColor = vec4(uColor * edge * vert * band * pulse * uI * near * far, 1.0);
    }`});function vt(e,a,{count:t=16,seed:s=7}={}){const r=L(e,"godRays"),o=X(s),i=x.surf-x.floor+.6,n=[];for(let l=0;l<t;l++){const v=.18+o()*.42,p=v*(1.8+o()*1.2),f=pt(l%3===0?12906213:8571078,.16+o()*.12);f.uniforms.uSeed.value=o()*20,n.push(f);const d=new N(new Ge(v,p,i,24,1,!0),f),m=-7+l/(t-1)*14+(o()-.5)*1.4,c=-1.5-o()*11,y=.14+o()*.06;d.position.set(m-Math.sin(y)*i*.5,x.surf-i*.5*Math.cos(y),c+i*.12),d.rotation.set(-.22,0,y),d.renderOrder=4,d.frustumCulled=!1,r.add(Y(d))}return a.push(l=>{for(const v of n)v.uniforms.uT.value=l}),r}function mt(e,a,t,{floorY:s=x.floor+.12}={}){const r=L(e,"bubbleColumns"),o=X(31);for(const[i,n,l,v]of t){const p=new he,f=new Float32Array(l*4);for(let c=0;c<f.length;c++)f[c]=o();p.setAttribute("position",new V(new Float32Array(l*3),3)),p.setAttribute("aSeed",new V(f,4));const d=new M({transparent:!0,depthWrite:!1,fog:!1,uniforms:{uT:{value:0},uV:{value:new z(i,s,n)},uTop:{value:x.surf-.05},uSize:{value:v},uScale:{value:540}},vertexShader:`
        attribute vec4 aSeed; uniform float uT, uTop, uSize, uScale; uniform vec3 uV; varying float vA; varying float vH;
        void main(){
          float rise = 0.02 + 0.018 * aSeed.w;                         /* slow, bigger bubbles faster */
          float u = fract(aSeed.x + uT * rise * (0.7 + aSeed.y));
          float h = u * (uTop - uV.y);
          vec3 p = uV + vec3(0.0, h, 0.0);
          float w = 0.04 + 0.22 * u;                                  /* column widens as it rises */
          p.x += (aSeed.y - 0.5) * w * 2.0 + sin(uT * 0.9 + aSeed.z * 30.0 + u * 8.0) * 0.05 * (0.3 + u);
          p.z += (aSeed.z - 0.5) * w * 2.0 + cos(uT * 0.8 + aSeed.w * 30.0 + u * 7.0) * 0.05 * (0.3 + u);
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          float rad = uSize * (0.45 + 0.9 * aSeed.w) * (0.6 + 0.8 * u);
          gl_PointSize = clamp(rad * uScale / max(0.3, -mv.z), 1.5, 26.0);
          vA = smoothstep(0.0, 0.04, u) * (1.0 - smoothstep(0.93, 1.0, u));
          vH = u;
        }`,fragmentShader:`
        varying float vA; varying float vH;
        void main(){
          vec2 p = gl_PointCoord - 0.5; float d = length(p) * 2.0;
          float rim = smoothstep(0.55, 0.9, d) * (1.0 - smoothstep(0.92, 1.0, d));     /* thin bright shell */
          float spec = smoothstep(0.35, 0.0, length(p - vec2(-0.16, 0.18)));          /* window glint */
          float body = (1.0 - smoothstep(0.85, 1.0, d)) * 0.08;
          float a = (rim * 0.75 + spec * 0.8 + body) * vA;
          gl_FragColor = vec4(mix(vec3(0.5, 0.82, 1.0), vec3(0.92, 0.99, 1.0), spec + rim * 0.4) , a);
        }`}),m=new ye(p,d);m.frustumCulled=!1,m.renderOrder=6,r.add(Y(m)),a.push(c=>{d.uniforms.uT.value=c})}return r}function ht(e,a){const t=L(e,"silt");for(const[o,i,n,l,v]of[[-3,-4.5,3.2,1.7,3],[2.8,-3.5,2.8,1.5,9],[.5,-8,3.6,2.2,5]]){const p=ot({pos:[o,x.floor+.1,i],height:n,spread:1.6,size:l,count:24,speed:.02,wind:[.5,.1],seed:v,color:1853004,colorTop:3764080,opacity:.065});t.add(p),a.push(f=>p.userData.update(f))}const s=pe({box:[-6,-2.2,-9,6,3.1,-.4],count:260,color:8635581,size:.03,opacity:.42,seed:8}),r=pe({box:[-3,-1,-3.2,3.5,2.6,-.3],count:90,color:13166815,size:.024,opacity:.36,seed:21});for(const o of[s,r])t.add(o),a.push(i=>o.userData.update(i*3));return t}function yt(e,a,{x0:t=-6.2,x1:s=6.2,z0:r=.18,z1:o=3.4,y:i=.014}={}){const n=new M({transparent:!0,depthWrite:!1,blending:re,fog:!1,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-2,uniforms:{uT:{value:0},uC:{value:new g(6473924)},uZ0:{value:r},uZ1:{value:o},uX0:{value:t},uX1:{value:s}},vertexShader:"varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
      uniform float uT, uZ0, uZ1, uX0, uX1; uniform vec3 uC; varying vec3 vW;
      ${Z}
      void main(){
        float f = 1.0 - smoothstep(0.0, 1.0, (vW.z - uZ0) / (uZ1 - uZ0));
        float sx = smoothstep(uX0, uX0 + 1.5, vW.x) * (1.0 - smoothstep(uX1 - 1.5, uX1, vW.x));
        float c = caustic(vW.xz * 2.2, uT * 0.16) + 0.6 * caustic(vW.xz * 3.7 + 3.0, -uT * 0.12);
        float pools = 0.55 + 0.45 * sin(vW.x * 0.9 + 1.0) * sin(vW.x * 0.37 + 2.0);   /* the light comes through three panes, not evenly */
        gl_FragColor = vec4(uC * c * f * f * sx * pools * 0.42, 1.0);
      }`}),l=new N(new U(s-t,o-r),n);return l.rotation.x=-Math.PI/2,l.position.set((t+s)/2,i,(r+o)/2),l.renderOrder=3,e.add(Y(l)),a.push(v=>{n.uniforms.uT.value=v}),l}function wt(e,a){const t=new M({side:se,fog:!1,uniforms:{uT:{value:0}},vertexShader:"varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
      uniform float uT; varying vec3 vW;
      ${Te}
      ${Z}
      void main(){
        float d = distance(cameraPosition, vW);
        vec3 V = normalize(vW - cameraPosition);
        float swell = vn(vW.xz * 0.25 + uT * 0.02) * 0.6 + vn(vW.xz * 0.7 - uT * 0.03) * 0.4;
        float c = caustic(vW.xz * 0.9 + swell * 1.2, uT * 0.25);
        float c2 = caustic(vW.xz * 1.7 + 4.0 - swell, -uT * 0.2);
        float net = clamp(c * 0.9 + c2 * 0.5, 0.0, 1.4);
        vec3 deepc = vec3(0.012, 0.16, 0.19), lit = vec3(0.28, 0.72, 0.70);
        vec3 col = mix(deepc, lit, clamp(net * 0.7 + 0.14 * swell, 0.0, 1.0));
        float window = pow(max(-V.y, 0.0), 6.0);                     /* straight overhead is brightest (Snell's window) */
        col += vec3(0.08, 0.26, 0.27) * window;
        col = mix(col, vec3(0.02, 0.22, 0.29), 1.0 - exp(-d * 0.075));   /* the far edge melts into the water just below it, not into a brighter band */
        /* toward the back and side walls the sheet sinks into the same dark water as the rock under its edge: a long
           ramp (7 m), so the far surface never reads as a pale strip with a level seam against the walls */
        float e = min(vW.z - (${x.back.toFixed(1)}), ${x.side.toFixed(1)} - abs(vW.x));
        col = mix(vec3(0.002, 0.02, 0.026), col, smoothstep(0.0, 7.0, e));
        gl_FragColor = vec4(col, 1.0);
      }`});t.polygonOffset=!0;const s=new N(new U(20,17),t);return s.rotation.x=Math.PI/2,s.position.set(0,x.surf,-8.3),s.castShadow=!1,e.add(s),a.push(r=>{t.uniforms.uT.value=r}),s}const Gt=Object.freeze(Object.defineProperty({__proto__:null,CAUSTIC:Z,bubbleColumns:mt,floorCaustics:yt,godRays:vt,silt:ht,surfaceSheet:wt},Symbol.toStringTag,{value:"Module"})),W=[[40,9],[8,3.8],[-3,2.45],[-5.6,2.05],[-10,.4],[-20,-2.2],[-40,-6.8],[-70,-13.5],[-112,-22.9],[-200,-38],[-400,-60]];function J(e){for(let a=0;a<W.length-1;a++){const[t,s]=W[a],[r,o]=W[a+1];if(e<=t&&e>=r)return He(s,o,(t-e)/(t-r))}return e>W[0][0]?W[0][1]:W[W.length-1][1]}const De=`
  uniform vec4 uSwash;
  float swH(float n){ return fract(sin(n * 127.1) * 43758.5453); }
  float swN(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    float a = swH(i.x + i.y * 57.0), b = swH(i.x + 1.0 + i.y * 57.0), c = swH(i.x + (i.y + 1.0) * 57.0), d = swH(i.x + 1.0 + (i.y + 1.0) * 57.0);
    return 2.0 * mix(mix(a, b, f.x), mix(c, d, f.x), f.y) - 1.0; }
  vec4 swRun(float al, float n, float tau){   /* R, rise time, drain time, time since the front set off */
    float lobes = 1.0 + 0.26 * sin(al * 0.3696 + swN(vec2(al / 60.0, 0.5)) * 1.8) + swN(vec2(al / 6.5, n * 1.37)) * 0.22 + swN(vec2(al / 2.3, n * 2.71 + 5.5)) * 0.12;
    float R = max(uSwash.x * (0.72 + 0.25 * sin(n * 0.9973 + 0.7) + (swH(n + 5000.0) - 0.5) * 0.22) * lobes, 0.05);
    return vec4(R, R * 0.38 + 1.4, R * 0.6 + 2.0, max(tau - swN(vec2(al / 13.0, n * 3.3 + 8.1)) * 0.45, 0.0));
  }
  float swFront(vec4 r){   /* decelerating run-up, then the drain */
    float u = r.w / r.y, v = (r.w - r.y) / r.z;
    return u < 1.0 ? r.x * (1.0 - (1.0 - u) * (1.0 - u)) : max(r.x - (r.x + uSwash.z) * v * v, -uSwash.z);
  }
  float swFilm(vec4 r, float s){   /* covered since the front got here, then a film draining for ~2 s */
    float reach = r.y * (1.0 - sqrt(1.0 - clamp(s / r.x, 0.0, 1.0)));
    float unc = r.y + r.z * sqrt(max((r.x - s) / (r.x + uSwash.z), 0.0));
    return (r.w > reach && s < r.x) ? exp(-max(r.w - unc, 0.0) / 2.2) : 0.0;
  }
  float swStrand(vec4 r, float f, float s){
    return smoothstep(r.y, r.y + 0.3, r.w) * exp(-(r.w - r.y) / 1.7) * (1.0 - smoothstep(0.06, 0.4, abs(s - (r.x - 0.1)))) * smoothstep(0.0, 0.15, s - f);
  }
  vec4 swash(float s, float al, float t, out vec2 sh){
    float n = floor(t / uSwash.y), tau = t - n * uSwash.y;
    vec4 a = swRun(al, n, tau), b = swRun(al, n - 1.0, tau + uSwash.y);
    float fa = swFront(a), fb = swFront(b);
    sh = vec2(min(max(mix(0.035, 0.011, smoothstep(a.y, a.y + 1.8, a.w)) * (fa - s), mix(0.035, 0.011, smoothstep(b.y, b.y + 1.8, b.w)) * (fb - s)), 0.2), max(fa, fb));
    float ua = a.w / a.y;
    float lip = smoothstep(-0.05, 0.05, fa - s) * (1.0 - smoothstep(0.0, ua * 0.8 + 0.45, fa - s)) * (1.0 - smoothstep(0.65, 1.0, ua));
    float sf = smoothstep(0.0, 0.4, fa - s) * exp(-a.w / 2.2) * 0.85;
    return vec4(lip, sf, max(swFilm(a, s), swFilm(b, s) * 0.85), max(swStrand(a, fa, s), swStrand(b, fb, s) * 0.5));
  }`,gt=`
  uniform vec3 uExt, uSeaSh, uSeaNear, uSeaFar; uniform float uSeaGain;
  vec3 seaBody(vec3 p){ return mix(uSeaSh, mix(uSeaNear, uSeaFar, smoothstep(20.0, 110.0, length(p.xz))), smoothstep(0.0, 5.0, -p.y / 0.07)) * uSeaGain; }`;function Q(e){return-4.3+(e+6.7)*.281}function I(e,a){const t=J(a)-e;if(t<0)return Math.max(-2.2,t*.07);const s=Q(a)-e;let r=Math.min(.35,t*.045)+.05*Math.sin(e*.7+a*.3)*P(t/6,0,1);return s>-1.5&&(r+=.35*P((s+1.5)/4,0,1)**1.5),r}const xt=`
  float vn(vec2 p){ return skyNoiseB(p); }
  ${Ke}
  vec2 submergedUV(vec2 uv, vec3 point){
    float depth = max(-point.y, 0.0);
    vec3 eye = cameraPosition - point;
    vec2 surface = point.xz + eye.xz * (depth / max(0.01, eye.y));
    vec2 slope = windSlope(surface, uTime * 0.3);
    if (depth <= 0.0 || eye.y <= 0.01) return uv;
    vec3 normal = normalize(vec3(slope.x * 0.15, 1.0, slope.y * 0.15));
    vec3 ray = refract(-normalize(eye), normal, 1.0 / 1.333);
    vec2 bent = surface + ray.xz * (depth / max(0.1, -ray.y));
    float fade = 1.0 - smoothstep(10.0, 24.0, length(eye));
    return uv + (bent - point.xz) * vec2(1.0, -1.0) * (fade / 2.2);
  }
`;function St(e,a,t,s){const r=L(e,"shore"),o=new U(160,260,160,260);o.rotateX(-de/2),o.translate(-20,0,-90);const i=o.attributes.position,n=[],l=[],v=new g(a.sandDry),p=new g(a.sandPink),f=new g(a.sandWet),d=new g(a.seaShallow),m=new g(a.dune),c=new g,y=!!a.waterExt,h=!!a.swash,b=[];for(let u=0;u<i.count;u++){const C=i.getX(u),_=i.getZ(u);i.setY(u,I(C,_));const B=J(_)-C,le=Q(_)-C;b.push(B),B<0?c.copy(f).lerp(d,y?0:P(-B/3,0,1)):B<.8?c.copy(f).lerp(p,B/.8):c.copy(p).lerp(v,P((B-.8)/1.5,0,1)),le>0&&c.lerp(m,P(le/2,0,1)),c.multiplyScalar(a.sandGain??1),n.push(c.r,c.g,c.b),l.push(B<0?1:P(1-B/1.4,0,1)**1.5)}o.setAttribute("color",new te(n,3)),o.computeVertexNormals(),o.setAttribute("wet",new te(l,1)),h&&o.setAttribute("shoreD",new te(b,1));const w=oe("Ground090",{repeat:[160/2.2,260/2.2],rough:.95,normal:.9}).clone();w.vertexColors=!0,w.roughnessMap=null,w.roughness=.93,w.normalScale.set(.3,.3);const T=a.causticGain||0,F=T?`${Z}
  float sandCaustic(vec3 p){
    float band = (1.0 - smoothstep(-0.02, -0.003, p.y)) * smoothstep(-0.1, -0.05, p.y) * (1.0 - smoothstep(12.0, 35.0, distance(cameraPosition, p)));
    return band > 0.0 ? band * (caustic(p.xz * 2.2, uTime * 0.16) + 0.6 * caustic(p.xz * 3.7 + 3.0, -uTime * 0.12)) * ${T.toFixed(3)} : 0.0;
  }`:"",O=h?{uSwash:{value:new H(...a.swash)}}:{},k=y?{uExt:{value:new z(...a.waterExt)},uSeaGain:{value:a.seaGain??.5},uSeaSh:{value:new g(a.seaShallow)},uSeaNear:{value:new g(a.seaNear)},uSeaFar:{value:new g(a.seaFar)}}:{},S=(u,C,_)=>{if(u.split(C).length!==2)throw new Error(`Beach sand: splice anchor not unique: ${C.slice(0,40)}`);return u.replace(C,_)};w.onBeforeCompile=u=>{u.uniforms.uTime=t.uTime,u.uniforms.uSunDir=t.uSunDir,u.uniforms.uMoonDir=t.uMoonDir;for(const C of Object.keys(s))u.uniforms[C]=s[C];Object.assign(u.uniforms,O,k),u.vertexShader=u.vertexShader.replace("#include <common>",`#include <common>
attribute float wet; varying float vWet; varying vec3 vWp;`).replace("#include <begin_vertex>",`#include <begin_vertex>
vWet = wet; vWp = (modelMatrix * vec4(transformed, 1.0)).xyz;`),u.fragmentShader=u.fragmentShader.replace("#include <common>",`#include <common>
varying float vWet; varying vec3 vWp;
${be}
${ne}${xt}${F}`).replace("#include <opaque_fragment>",`outgoingLight *= 1.0 - 0.2 * bcShadow(vWp);${T?`
outgoingLight += diffuseColor.rgb * sandCaustic(vWp);`:""}
#include <opaque_fragment>`).replace("#include <roughnessmap_fragment>",`#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.78, vWet);`).replace("#include <map_fragment>","vec4 sc = texture2D(map, submergedUV(vMapUv, vWp)); diffuseColor.rgb *= vec3(dot(sc.rgb, vec3(0.299, 0.587, 0.114)) * 1.5);").replace("#include <color_fragment>",`#include <color_fragment>
diffuseColor.rgb *= mix(1.0, 0.8, vWet);`),h&&(u.vertexShader=S(u.vertexShader,"varying vec3 vWp;","varying vec3 vWp; attribute float shoreD; varying float vShD;"),u.vertexShader=S(u.vertexShader,"vWet = wet;","vWet = wet; vShD = shoreD;"),u.fragmentShader=S(u.fragmentShader,`varying vec3 vWp;
`,`varying vec3 vWp; varying float vShD;
${De}
`),u.fragmentShader=S(u.fragmentShader,"diffuseColor.rgb *= mix(1.0, 0.8, vWet);",`diffuseColor.rgb *= mix(1.0, 0.8, vWet);
vec2 swSh; vec4 swV = swash(vShD, vWp.z, uTime, swSh);
float swCov = smoothstep(-0.03, 0.03, swSh.y - vShD), swFilmV = max(swV.z, swCov) * smoothstep(-0.3, 0.0, vShD);
float swFoamV = clamp((swV.x + swV.y * swCov * 0.5 + swV.w * 0.8) * (0.75 + 0.45 * swN(vWp.xz * vec2(2.2, 1.1))), 0.0, 1.0) * smoothstep(-0.05, 0.0, vShD);
diffuseColor.rgb *= mix(1.0, 0.78, swFilmV);
diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.9), swFoamV * 0.95);`),u.fragmentShader=S(u.fragmentShader,"roughnessFactor = mix(roughnessFactor, 0.78, vWet);",`roughnessFactor = mix(roughnessFactor, 0.78, vWet);
roughnessFactor = mix(mix(roughnessFactor, uSwash.w, swFilmV), 0.9, swFoamV);`)),u.fragmentShader=S(u.fragmentShader,"#include <normal_fragment_maps>",`
#include <normal_fragment_maps>
#ifdef MARINE_VOLUME
  float film = ${h?"swFilmV * (1.0 - swFoamV)":".22 * vWet * vWet"};
  float sandGrain = sc.g - .5;
  roughnessFactor = clamp(roughnessFactor + sandGrain*.23 - .31*film, .26, .98);
  normal = normalize(mix(normal, nonPerturbedNormal, .46*film));
#endif`),y&&(u.fragmentShader=S(u.fragmentShader,`#include <common>
`,`#include <common>
${gt}
`),u.fragmentShader=S(u.fragmentShader,`
#include <opaque_fragment>`,`
if (vWp.y < 0.0) {
  float wd = distance(cameraPosition, vWp) * clamp(-vWp.y / max(0.01, cameraPosition.y - vWp.y), 0.0, 1.0);
  ${h?"wd *= 1.0 - smoothstep(0.02, 0.35, vShD - swSh.y);":""}
  vec3 T = exp(-uExt * wd);
  outgoingLight = outgoingLight * T + seaBody(vWp) * (1.0 - T);
}
#include <opaque_fragment>`))},w.customProgramCacheKey=()=>T?`beach-sand-c${T}`:h||y?`beach-sand-w${+h}${+y}`:"beach-sand";const G=new N(o,w);G.receiveShadow=!0,G.userData.dynamic=!0,r.add(G);const ee=we(a.footprint,{ramp:"smooth",rim:0,polygonOffset:!0}),q=[];for(let u=0;u<16;u++){const C=-1.2-u*.62,_=.9-u*.12+(u%2?.13:-.13);q.push([_,I(_,C)+.004,C,.25*(u%3),.06,1,.13])}const $=ae(new U(1,1).rotateX(-de/2),ee,q);$.castShadow=!1;const A=L(r,"footprints");return A.userData.dynamic=!0,A.add(Y($)),$.userData.dynamic=!0,{g:r,update(){},placeGlitter(){}}}function bt(e,a){const t=L(e,"headlands"),s=X(21),r=[],o=[],i=(l,v,p,f,d,m)=>{for(let c=0;c<m;c++){const y=l+s()*(v-l),h=p+s()*(f-p),b=1-Math.abs((h-(p+f)/2)/((f-p)/2)),w=.8+s()*1.6+b*d*.4;(s()<.5?r:o).push([h,I(h,y)+w*.3+b*d*.5,y,s()*je,w*(1+s()*.5),w*.75,w,(s()-.5)*.4])}};i(10,17,-14,14,5,90),i(-71,-75,Q(-73)-2,J(-73)+4,1.5,26);const n=new $e(1,1);return t.add(ae(n,oe("Rock051",{repeat:[1,1],tint:16777215,rough:.9,normal:1.4}),r)),t.add(ae(n,oe("Rock051",{repeat:[1,1],tint:13156568,rough:.9,normal:1.4}),o)),t}const $t=Object.freeze(Object.defineProperty({__proto__:null,SHORE:W,SWASH_GLSL:De,buildHeadlands:bt,buildShore:St,sandY:I,shoreX:J,vegX:Q},Symbol.toStringTag,{value:"Module"})),Ae=.752,K={x:.62,y:Ae+.002,z:.8},E=[{x:1,z:1.05,candles:!0,state:"mains",hero:!0,foods:["tart","board"]},{x:3.65,z:1.3,candles:!0,state:"reserved"},{x:6.9,z:1.25,candles:!1,state:"soup"},{x:9.8,z:1.2,candles:!1,state:"mains",foods:["meat","fish"]},{x:12.6,z:1.2,candles:!1,state:"dessert"},{x:-1.9,z:1.2,candles:!1,state:"cleared"},{x:2.2,z:4.6,candles:!1,state:"soup"},{x:5.4,z:4.8,candles:!0,state:"mains",foods:["fish","meat"]},{x:8.6,z:4.8,candles:!1,state:"dessert"},{x:11.8,z:4.6,candles:!1,state:"reserved"},{x:-2.1,z:5.2,candles:!0,state:"cleared"}],Ct=E.map(({x:e,z:a,candles:t})=>[e,a,t]),Me=E.flatMap((e,a)=>[1,-1].map((t,s)=>{const r=e.state,o=r==="mains"?e.foods[s]:r==="soup"?"soup":r==="dessert"?"pie":null,i=r==="dessert"||r==="cleared"&&t===-1,n=o==="board",l=(r==="reserved"||r==="mains")&&!n;return{tableIndex:a,side:t,state:r,food:o,cup:i,plate:l,hero:!!e.hero,setting:r!=="cleared",fork:r!=="cleared"&&r!=="soup"&&!n,knife:l,glass:r==="reserved"||r==="mains"||r==="soup",x:n?K.x:e.x,z:n?K.z:e.z+t*.38,contact:l||o==="soup"||o==="pie"||i}}));function kt(e){const{x:a,z:t,side:s,state:r,tableIndex:o}=e,i=((o*7+(s+1)*3)%5-2)*.012,n=s;return r==="mains"?{fork:[a-.1+i,t+n*.035,90-n*32],knife:[a+.1,t-n*.03+i,90+n*24],glass:[a+.14+i,t+n*.25]}:r==="dessert"?{fork:[a+.04+i,t+n*.1,90+n*55],glass:[a+.2,t+n*.2]}:{fork:[a-.19,t,90],knife:[a+.19,t,90],glass:[a+.2,t+n*.2]}}const zt=E.filter(e=>e.state==="cleared").map((e,a)=>({x:e.x,z:e.z,seed:11+a*7})),Tt=E.filter(e=>e.state==="reserved").map(e=>({x:e.x+.16,z:e.z+.04})),Dt=[...Me.filter(e=>e.contact).map(e=>({x:e.x,z:e.z,size:e.food==="soup"?.25:e.cup&&!e.plate?.2:.32})),...E.filter(e=>e.candles).map(e=>({x:e.x-.1,z:e.z-.15,size:.22})),{...K,size:.3}],Ht=Object.freeze(Object.defineProperty({__proto__:null,CLEARED:zt,CONTACTS:Dt,COVERS:Me,HERO_BOARD:K,RESERVED:Tt,T:Ae,TABLES:Ct,TABLE_STATES:E,servicePose:kt},Symbol.toStringTag,{value:"Module"}));export{J as A,ne as B,Dt as C,Ve as D,Ft as E,Wt as F,Me as G,K as H,kt as I,zt as J,E as K,Nt as L,xe as M,Ot as N,Pt as O,Rt as P,Ut as Q,Tt as R,ie as S,Ct as T,Et as U,Gt as V,Ke as W,$t as X,Ht as Y,ot as a,St as b,bt as c,I as d,Qe as e,tt as f,Lt as g,W as h,De as i,mt as j,ht as k,yt as l,pe as m,dt as n,x as o,ft as p,wt as q,vt as r,Je as s,ze as t,ke as u,Q as v,ue as w,Ae as x,be as y,Se as z};
