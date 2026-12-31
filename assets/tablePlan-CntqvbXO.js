import{au as T,aH as fe,O as N,U as de,V as M,w as g,K as W,dE as Ae,dF as ne,$ as _e,G as Be,D as ee,aF as pe,W as E,B as te,aS as ve,a8 as Me,aP as Ne,aG as Z,av as Oe}from"./index-B_hssQgy.js";import{L as G,a as q,g as P,n as V,i as J,P as le,B as O,I as Fe,T as We}from"./kit-Ccdp4Xf3.js";import{flat as Pe,toon as me}from"./mats-Dmom_CsZ.js";import{p as Q}from"./pbr-CQEwblQd.js";function St(e){const t=e.getObjectByName("tinbot");if(!t||!t.children.length)return;const o=t.position;Math.abs(o.x-.16)>.001||Math.abs(o.z-.12)>.001||(o.set(.093,.73,.324),t.updateMatrix(),t.updateWorldMatrix(!0,!0))}function bt(e){var r;const[t,o,a]=((r=e.anchorOf)==null?void 0:r.call(e,"home-tinbot"))||[.16,.8175,.12];return(s,u,i)=>[t+s,o+u,a+i]}const Ue=`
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
`,he=`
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
`,Ct=Object.freeze(Object.defineProperty({__proto__:null,LAYERED_CLOUDS:he},Symbol.toStringTag,{value:"Module"})),ye=`
  uniform highp sampler3D uCloudField;
  uniform vec4 uCloudShape; // floor, thickness, spatial frequency, seed
  float seaNoise(vec3 p){ return textureLod(uCloudField, p/64., 0.).r; }
  ${he}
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
`,kt=Object.freeze(Object.defineProperty({__proto__:null,MARINE_CLOUD:ye},Symbol.toStringTag,{value:"Module"})),Re=`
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
`,oe=`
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

  ${Re}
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
`,Le=`
  varying vec3 vDir;
  void main(){
    vDir = normalize(position);
    vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = p.xyww; /* at the far plane */
  }`,Ge=`
  varying vec3 vDir;
  uniform float uExposure;
  ${oe}
  void main(){
    gl_FragColor = vec4(skyColor(normalize(vDir)) * uExposure, 1.0);
  }`,C=e=>new g(e);function ge(e={}){const t=new M(...e.sunDir||[.4,.45,-.8]).normalize(),o={cover:.5,alt:1,scale:.35,soft:.28,dark:1.1,high:0,base:.015,vert:7,lit:16775920,shade:9084344,...e.clouds||{}},a={low:4259728,mid:3203280,top:10510591,seed:3,...e.auroraColors||{}};return{uTime:{value:0},uSunDir:{value:t},uZenith:{value:C(e.zenith??3832024)},uHorizon:{value:C(e.horizon??13164788)},uGround:{value:C(e.ground??6982312)},uSunColor:{value:C(e.sunColor??16773328)},uGlow:{value:C(e.glow??16763024)},uSunSize:{value:e.sunSize??9e-4},uSunPower:{value:e.sunPower??6},uGradPow:{value:e.gradPow??.55},uHaze:{value:e.haze??.75},uCover:{value:o.cover},uCloudAlt:{value:o.alt},uCloudScale:{value:o.scale},uCloudSoft:{value:o.soft},uCloudDark:{value:o.dark},uCloudLayerHigh:{value:o.high},uCloudBase:{value:o.base},uCloudVert:{value:o.vert},uCloudLit:{value:C(o.lit)},uCloudShade:{value:C(o.shade)},uStars:{value:e.stars??0},uAurora:{value:e.aurora??0},uAuroraSeed:{value:a.seed},uAuroraStyle:{value:e.auroraStyle??0},uMoon:{value:e.moon??0},uMoonDir:{value:new M(...e.moonDir||[-.4,.5,-.75]).normalize()},uRainbow:{value:e.rainbow??0},uSunRays:{value:e.sunRays??0},uCityGlow:{value:e.cityGlow??0},uGlowBelow:{value:e.glowBelow??1},uCityColor:{value:C(e.cityColor??16744640)},uAuroraLow:{value:C(a.low)},uAuroraMid:{value:C(a.mid)},uAuroraTop:{value:C(a.top)},uExposure:{value:e.exposure??1}}}function Ee(e={}){const t=ge(e),o=new T({uniforms:t,vertexShader:Le,fragmentShader:Ge,side:fe,depthWrite:!1,depthTest:!0,fog:!1}),a=new N(new de(1,48,24),o);return a.name="skyDome",a.renderOrder=-1e3,a.frustumCulled=!1,a.layers.set(G),a.scale.setScalar(e.radius??300),a.onBeforeRender=(r,s,u)=>a.position.copy(u.position),a.userData.uniforms=t,a.userData.update=r=>{t.uTime.value=r},a.userData.dispose=()=>{a.geometry.dispose(),o.dispose()},a}const zt=Object.freeze(Object.defineProperty({__proto__:null,SKY_GLSL:oe,skyDome:Ee,skyUniforms:ge},Symbol.toStringTag,{value:"Module"})),$e=e=>({uBcLit:{value:new g(e.bc.lit)},uBcShade:{value:new g(e.bc.shade)},uBcWarm:{value:new g(e.bc.warm)},uBcCover:{value:e.bc.cover},uBcAlpha:{value:e.bc.alpha}}),we=`
  uniform float uTime; uniform vec3 uSunDir, uMoonDir;
`,ae=`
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
  ${ye}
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
`,He=`
  varying vec3 vDir;
  void main(){
    vDir = normalize(position);
    vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = p.xyww;
  }`;function qe(e,t,o){const a={...t,...o},r=new T({uniforms:a,vertexShader:He,side:fe,transparent:!0,depthWrite:!1,depthTest:!0,fog:!1,fragmentShader:`
      varying vec3 vDir;
      ${oe}
      ${ae}
      void main(){
        vec4 c = bcClouds(normalize(vDir));
        if (c.a < 0.002) discard;
        gl_FragColor = vec4(c.rgb, c.a);
      }`}),s=new N(new de(1,48,24),r);return s.name="cloudDeck",s.renderOrder=-999,s.frustumCulled=!1,s.layers.set(G),s.scale.setScalar(590),s.onBeforeRender=(u,i,l)=>s.position.copy(l.position),s.userData.dynamic=!0,e.add(s),s}const Tt=Object.freeze(Object.defineProperty({__proto__:null,BC_GLSL:ae,BC_NOISE:we,bcUniforms:$e,buildCloudLayer:qe},Symbol.toStringTag,{value:"Module"})),xe=`
  float h21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
  float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
`;function Ve(e){let t=e>>>0||1;return()=>(t=t*1664525+1013904223>>>0)/4294967296}function je(e={}){const{pos:t=[0,0,0],height:o=6,spread:a=1.4,size:r=1.2,count:s=28,speed:u=.12,wind:i=[.6,.2],seed:l=1,glow:c=0}=e,f=new g(e.color??9079446),p=new g(e.colorTop??e.color??13158612),v=e.opacity??.5,w=e.decay??1.4,d=e.edge??.9,x=e.near??0,h=Ve(l),z=new W(1,1),y=new Ae;y.index=z.index,y.attributes.position=z.attributes.position,y.attributes.uv=z.attributes.uv;const D=new Float32Array(s),R=new Float32Array(s*2);for(let S=0;S<s;S++)D[S]=(S+h()*.8)/s,R[S*2]=h(),R[S*2+1]=h();y.setAttribute("aPhase",new ne(D,1)),y.setAttribute("aSeed",new ne(R,2)),y.instanceCount=s;const L=new T({transparent:!0,depthWrite:!1,fog:!1,uniforms:{uTime:{value:0},uPos:{value:new M(...t)},uHeight:{value:o},uSpread:{value:a},uSize:{value:r},uSpeed:{value:u},uWind:{value:new _e(...i)},uColor:{value:f},uTop:{value:p},uOpacity:{value:v},uGlow:{value:c},uGlowColor:{value:new g(e.glowColor??16751184)},uDecay:{value:w},uEdge:{value:d},uNear:{value:x}},vertexShader:`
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
      ${xe}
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
      }`}),k=new N(y,L);return k.name="smokePlume",k.frustumCulled=!1,k.renderOrder=8,k.layers.set(G),k.userData.dynamic=!0,k.userData.update=S=>{L.uniforms.uTime.value=S},k.userData.dispose=()=>{y.dispose(),L.dispose()},k}function Dt(e={}){var v,w;const{size:t=[60,60],y:o=.3,layers:a=4,height:r=1.4,scale:s=.12,speed:u=.01,seed:i=2}=e,l=new g(e.color??13160672),c=e.opacity??.22,f=new Be;f.name="groundMist";const p=[];for(let d=0;d<a;d++){const x=new T({transparent:!0,depthWrite:!1,fog:!1,side:ee,uniforms:{uTime:{value:0},uColor:{value:l},uOpacity:{value:c/Math.sqrt(a)},uScale:{value:s},uSpeed:{value:u*(.7+.6*((d*7+i)%5)/5)},uOff:{value:d*13.7+i}},vertexShader:"varying vec2 vUv; varying vec3 vW; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
        uniform vec3 uColor; uniform float uTime, uOpacity, uScale, uSpeed, uOff; varying vec2 vUv; varying vec3 vW;
        ${xe}
        void main(){
          vec2 e = min(vUv, 1.0 - vUv); float edge = smoothstep(0.0, 0.25, min(e.x, e.y));
          float n = fbm(vW.xz * uScale + vec2(uTime * uSpeed, uOff)) * 0.7 + fbm(vW.xz * uScale * 2.7 - vec2(uOff, uTime * uSpeed * 1.6)) * 0.3;
          float d = smoothstep(0.38, 0.8, n);
          gl_FragColor = vec4(uColor, d * edge * uOpacity);
        }`});p.push(x);const h=new N(new W(t[0],t[1]),x);h.rotation.x=-Math.PI/2,h.position.y=o+(a>1?d/(a-1)*r:0),h.renderOrder=7,h.layers.set(G),f.add(h)}return f.position.set(((v=e.pos)==null?void 0:v[0])??0,0,((w=e.pos)==null?void 0:w[1])??0),f.userData.dynamic=!0,f.userData.update=d=>{for(const x of p)x.uniforms.uTime.value=d},f.userData.dispose=()=>{f.traverse(d=>{d.isMesh&&(d.geometry.dispose(),d.material.dispose())})},f}const Ie=`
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
  }`,Ke=`
  uniform vec3 uColor; uniform float uOpacity; varying float vA;
  void main(){
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float a = smoothstep(1.0, 0.0, d); a *= a;
    gl_FragColor = vec4(uColor, a * vA * uOpacity);
  }`;function ce({box:e,count:t=200,color:o=16769728,size:a=.03,opacity:r=.5,focus:s=null,seed:u=5,height:i=1080}={}){const l=q(u),c=new Float32Array(t*4);for(let w=0;w<c.length;w++)c[w]=l();const f=new pe;f.setAttribute("position",new E(new Float32Array(t*3),3)),f.setAttribute("aSeed",new E(c,4));const p=new T({uniforms:{uTime:{value:0},uSize:{value:a},uScale:{value:i*.5},uBox0:{value:new M(e[0],e[1],e[2])},uBoxSize:{value:new M(e[3]-e[0],e[4]-e[1],e[5]-e[2])},uFocus:{value:new M(...s?s.pos:[0,0,0])},uFocusR:{value:s?s.radius:0},uColor:{value:new g(o)},uOpacity:{value:r}},vertexShader:Ie,fragmentShader:Ke,transparent:!0,depthWrite:!1,blending:te}),v=new ve(f,p);return v.frustumCulled=!1,v.layers.set(G),v.name="motes",v.userData.update=w=>{p.uniforms.uTime.value=w},v.userData.dispose=()=>{f.dispose(),p.dispose()},v}const m={surf:3.3,floor:-2.5,back:-16,side:9},Se={value:0},Xe=`varying vec3 vUwP;
varying vec3 vUwN;
uniform float uUwT;
uniform float uUwS;
`,Ye=`
{ float uwh = clamp( position.y, 0.0, 3.0 );
  vec3 uwo = vec3( 0.0 );
  #ifdef USE_INSTANCING
    uwo = instanceMatrix[ 3 ].xyz;
  #endif
  float uwph = uwo.x * 1.7 + uwo.z * 2.3;
  transformed.x += sin( uUwT * 0.8 + uwh * 2.4 + uwph ) * uUwS * uwh * uwh;
  transformed.z += sin( uUwT * 0.65 + uwh * 2.1 + uwph * 1.3 ) * uUwS * 0.6 * uwh * uwh; }
`,Ze=`
{ vec4 uwp = vec4( transformed, 1.0 );
  vec3 uwn = normal;
  #ifdef USE_INSTANCING
    uwp = instanceMatrix * uwp;
    uwn = mat3( instanceMatrix ) * uwn;
  #endif
  vUwP = ( modelMatrix * uwp ).xyz;
  vUwN = normalize( mat3( modelMatrix ) * uwn ); }
`,Je=`
varying vec3 vUwP;
varying vec3 vUwN;
uniform float uUwT;
uniform float uUwK;
uniform float uUwC;
`,Qe=`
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
  float nearSurf = smoothstep( ${m.floor.toFixed(1)} - 1.0, ${m.surf.toFixed(1)}, P.y );
  gl_FragColor.rgb += vec3( 0.22, 0.68, 0.60 ) * c * up * ( 0.2 + 0.8 * nearSurf ) * uUwC * 0.45;
  /* absorption + in-scatter toward a depth graded water colour */
  gl_FragColor.rgb *= exp( -path * vec3( 0.32, 0.08, 0.065 ) * uUwK );
  float h = smoothstep( -2.2, ${m.surf.toFixed(1)} + 0.3, P.y + 0.12 * cameraPosition.y );
  vec3 deep = vec3( 0.005, 0.024, 0.032 ); /* near-black teal, never #000 at the deep floor and back wall */
  vec3 mid = vec3( 0.003, 0.045, 0.075 );
  vec3 top = vec3( 0.025, 0.28, 0.36 );
  vec3 wc = mix( mix( deep, mid, smoothstep( 0.0, 0.5, h ) ), top, smoothstep( 0.5, 1.0, h ) );
  float fog = 1.0 - exp( -max( 0.0, path - 1.2 ) * 0.15 * uUwK );
  gl_FragColor.rgb = mix( gl_FragColor.rgb, wc, fog ); }
`;function se(e,{k:t=1,caustic:o=1,sway:a=0,surf:r=m.surf,floor:s=m.floor}={}){const u=r!==m.surf||s!==m.floor,i=e.onBeforeCompile,l=e.customProgramCacheKey?e.customProgramCacheKey():"";return e.onBeforeCompile=(c,f)=>{i&&i.call(e,c,f),c.uniforms.uUwT=Se,c.uniforms.uUwK={value:t},c.uniforms.uUwC={value:o},c.uniforms.uUwS={value:a};let p=Qe,v=Je;u&&(c.uniforms.uUwSurf={value:r},c.uniforms.uUwFloor={value:s},v+=`uniform float uUwSurf;
uniform float uUwFloor;
`,p=p.replace(`${m.floor.toFixed(1)} - 1.0`,"uUwFloor - 1.0").replace(`${m.surf.toFixed(1)}, P.y`,"uUwSurf, P.y").replace(`${m.surf.toFixed(1)} + 0.3`,"uUwSurf + 0.3")),c.vertexShader=c.vertexShader.replace("#include <common>",`#include <common>
${Xe}`).replace("#include <project_vertex>",`#include <project_vertex>
${Ze}`).replace("#include <begin_vertex>",`#include <begin_vertex>
${a>0?Ye:""}`),c.fragmentShader=c.fragmentShader.replace("#include <common>",`#include <common>
${v}`).replace("#include <fog_fragment>",`${p}
#include <fog_fragment>`)},e.customProgramCacheKey=()=>`uw${a>0?"s":""}${u?`b${r},${s}`:""}|${l}`,e.fog=!1,e.userData.uw=!0,e}const F=new Map;function be(e,t={},o={}){const a=`t|${e}|${JSON.stringify(t,(r,s)=>s&&s.isTexture?s.uuid:s)}|${JSON.stringify(o)}`;return F.has(a)||F.set(a,se(me(e,{...t,uniq:!0}),o)),F.get(a)}function et(e,t={},o={}){const a=`f|${e}|${JSON.stringify(t,(r,s)=>s&&s.isTexture?s.uuid:s)}|${JSON.stringify(o)}`;return F.has(a)||F.set(a,se(Pe(e,{...t,uniq:!0}),{caustic:0,...o})),F.get(a)}function tt(e,t=.25,o={},a={}){const r=new g(e).multiplyScalar(t);return be(e,{...o,emissive:r.getHex()},a)}const At=Object.freeze(Object.defineProperty({__proto__:null,W:m,uTime:Se,underwater:se,uwFlat:et,uwLit:tt,uwToon:be},Symbol.toStringTag,{value:"Module"})),Ce=`
  float h21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
`,j=`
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
`,ot=(e,t)=>new T({transparent:!0,depthWrite:!1,blending:te,side:ee,fog:!1,uniforms:{uT:{value:0},uColor:{value:new g(e)},uI:{value:t},uSeed:{value:0},uTop:{value:m.surf},uBot:{value:m.floor}},vertexShader:"varying vec3 vW; varying vec3 vN; varying vec2 vUv; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal); gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
    uniform float uT, uI, uSeed, uTop, uBot; uniform vec3 uColor; varying vec3 vW; varying vec3 vN; varying vec2 vUv;
    ${Ce}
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
    }`});function at(e,t,{count:o=16,seed:a=7}={}){const r=P(e,"godRays"),s=q(a),u=m.surf-m.floor+.6,i=[];for(let l=0;l<o;l++){const c=.18+s()*.42,f=c*(1.8+s()*1.2),p=ot(l%3===0?12906213:8571078,.16+s()*.12);p.uniforms.uSeed.value=s()*20,i.push(p);const v=new N(new Me(c,f,u,24,1,!0),p),w=-7+l/(o-1)*14+(s()-.5)*1.4,d=-1.5-s()*11,x=.14+s()*.06;v.position.set(w-Math.sin(x)*u*.5,m.surf-u*.5*Math.cos(x),d+u*.12),v.rotation.set(-.22,0,x),v.renderOrder=4,v.frustumCulled=!1,r.add(V(v))}return t.push(l=>{for(const c of i)c.uniforms.uT.value=l}),r}function st(e,t,o,{floorY:a=m.floor+.12}={}){const r=P(e,"bubbleColumns"),s=q(31);for(const[u,i,l,c]of o){const f=new pe,p=new Float32Array(l*4);for(let d=0;d<p.length;d++)p[d]=s();f.setAttribute("position",new E(new Float32Array(l*3),3)),f.setAttribute("aSeed",new E(p,4));const v=new T({transparent:!0,depthWrite:!1,fog:!1,uniforms:{uT:{value:0},uV:{value:new M(u,a,i)},uTop:{value:m.surf-.05},uSize:{value:c},uScale:{value:540}},vertexShader:`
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
        }`}),w=new ve(f,v);w.frustumCulled=!1,w.renderOrder=6,r.add(V(w)),t.push(d=>{v.uniforms.uT.value=d})}return r}function rt(e,t){const o=P(e,"silt");for(const[s,u,i,l,c]of[[-3,-4.5,3.2,1.7,3],[2.8,-3.5,2.8,1.5,9],[.5,-8,3.6,2.2,5]]){const f=je({pos:[s,m.floor+.1,u],height:i,spread:1.6,size:l,count:24,speed:.02,wind:[.5,.1],seed:c,color:1853004,colorTop:3764080,opacity:.065});o.add(f),t.push(p=>f.userData.update(p))}const a=ce({box:[-6,-2.2,-9,6,3.1,-.4],count:260,color:8635581,size:.03,opacity:.42,seed:8}),r=ce({box:[-3,-1,-3.2,3.5,2.6,-.3],count:90,color:13166815,size:.024,opacity:.36,seed:21});for(const s of[a,r])o.add(s),t.push(u=>s.userData.update(u*3));return o}function it(e,t,{x0:o=-6.2,x1:a=6.2,z0:r=.18,z1:s=3.4,y:u=.014}={}){const i=new T({transparent:!0,depthWrite:!1,blending:te,fog:!1,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-2,uniforms:{uT:{value:0},uC:{value:new g(6473924)},uZ0:{value:r},uZ1:{value:s},uX0:{value:o},uX1:{value:a}},vertexShader:"varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
      uniform float uT, uZ0, uZ1, uX0, uX1; uniform vec3 uC; varying vec3 vW;
      ${j}
      void main(){
        float f = 1.0 - smoothstep(0.0, 1.0, (vW.z - uZ0) / (uZ1 - uZ0));
        float sx = smoothstep(uX0, uX0 + 1.5, vW.x) * (1.0 - smoothstep(uX1 - 1.5, uX1, vW.x));
        float c = caustic(vW.xz * 2.2, uT * 0.16) + 0.6 * caustic(vW.xz * 3.7 + 3.0, -uT * 0.12);
        float pools = 0.55 + 0.45 * sin(vW.x * 0.9 + 1.0) * sin(vW.x * 0.37 + 2.0);   /* the light comes through three panes, not evenly */
        gl_FragColor = vec4(uC * c * f * f * sx * pools * 0.42, 1.0);
      }`}),l=new N(new W(a-o,s-r),i);return l.rotation.x=-Math.PI/2,l.position.set((o+a)/2,u,(r+s)/2),l.renderOrder=3,e.add(V(l)),t.push(c=>{i.uniforms.uT.value=c}),l}function ut(e,t){const o=new T({side:ee,fog:!1,uniforms:{uT:{value:0}},vertexShader:"varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",fragmentShader:`
      uniform float uT; varying vec3 vW;
      ${Ce}
      ${j}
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
        float e = min(vW.z - (${m.back.toFixed(1)}), ${m.side.toFixed(1)} - abs(vW.x));
        col = mix(vec3(0.002, 0.02, 0.026), col, smoothstep(0.0, 7.0, e));
        gl_FragColor = vec4(col, 1.0);
      }`});o.polygonOffset=!0;const a=new N(new W(20,17),o);return a.rotation.x=Math.PI/2,a.position.set(0,m.surf,-8.3),a.castShadow=!1,e.add(a),t.push(r=>{o.uniforms.uT.value=r}),a}const _t=Object.freeze(Object.defineProperty({__proto__:null,CAUSTIC:j,bubbleColumns:st,floorCaustics:it,godRays:at,silt:rt,surfaceSheet:ut},Symbol.toStringTag,{value:"Module"})),B=[[40,9],[8,3.8],[-3,2.45],[-5.6,2.05],[-10,.4],[-20,-2.2],[-40,-6.8],[-70,-13.5],[-112,-22.9],[-200,-38],[-400,-60]];function I(e){for(let t=0;t<B.length-1;t++){const[o,a]=B[t],[r,s]=B[t+1];if(e<=o&&e>=r)return Fe(a,s,(o-e)/(o-r))}return e>B[0][0]?B[0][1]:B[B.length-1][1]}const ke=`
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
  }`,nt=`
  uniform vec3 uExt, uSeaSh, uSeaNear, uSeaFar; uniform float uSeaGain;
  vec3 seaBody(vec3 p){ return mix(uSeaSh, mix(uSeaNear, uSeaFar, smoothstep(20.0, 110.0, length(p.xz))), smoothstep(0.0, 5.0, -p.y / 0.07)) * uSeaGain; }`;function K(e){return-4.3+(e+6.7)*.281}function $(e,t){const o=I(t)-e;if(o<0)return Math.max(-2.2,o*.07);const a=K(t)-e;let r=Math.min(.35,o*.045)+.05*Math.sin(e*.7+t*.3)*O(o/6,0,1);return a>-1.5&&(r+=.35*O((a+1.5)/4,0,1)**1.5),r}const lt=`
  float vn(vec2 p){ return skyNoiseB(p); }
  ${Ue}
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
`;function ct(e,t,o,a){const r=P(e,"shore"),s=new W(160,260,160,260);s.rotateX(-le/2),s.translate(-20,0,-90);const u=s.attributes.position,i=[],l=[],c=new g(t.sandDry),f=new g(t.sandPink),p=new g(t.sandWet),v=new g(t.seaShallow),w=new g(t.dune),d=new g,x=!!t.waterExt,h=!!t.swash,z=[];for(let n=0;n<u.count;n++){const b=u.getX(n),A=u.getZ(n);u.setY(n,$(b,A));const _=I(A)-b,ue=K(A)-b;z.push(_),_<0?d.copy(p).lerp(v,x?0:O(-_/3,0,1)):_<.8?d.copy(p).lerp(f,_/.8):d.copy(f).lerp(c,O((_-.8)/1.5,0,1)),ue>0&&d.lerp(w,O(ue/2,0,1)),d.multiplyScalar(t.sandGain??1),i.push(d.r,d.g,d.b),l.push(_<0?1:O(1-_/1.4,0,1)**1.5)}s.setAttribute("color",new Z(i,3)),s.computeVertexNormals(),s.setAttribute("wet",new Z(l,1)),h&&s.setAttribute("shoreD",new Z(z,1));const y=Q("Ground090",{repeat:[160/2.2,260/2.2],rough:.95,normal:.9}).clone();y.vertexColors=!0,y.roughnessMap=null,y.roughness=.93,y.normalScale.set(.3,.3);const D=t.causticGain||0,R=D?`${j}
  float sandCaustic(vec3 p){
    float band = (1.0 - smoothstep(-0.02, -0.003, p.y)) * smoothstep(-0.1, -0.05, p.y) * (1.0 - smoothstep(12.0, 35.0, distance(cameraPosition, p)));
    return band > 0.0 ? band * (caustic(p.xz * 2.2, uTime * 0.16) + 0.6 * caustic(p.xz * 3.7 + 3.0, -uTime * 0.12)) * ${D.toFixed(3)} : 0.0;
  }`:"",L=h?{uSwash:{value:new Oe(...t.swash)}}:{},k=x?{uExt:{value:new M(...t.waterExt)},uSeaGain:{value:t.seaGain??.5},uSeaSh:{value:new g(t.seaShallow)},uSeaNear:{value:new g(t.seaNear)},uSeaFar:{value:new g(t.seaFar)}}:{},S=(n,b,A)=>{if(n.split(b).length!==2)throw new Error(`Beach sand: splice anchor not unique: ${b.slice(0,40)}`);return n.replace(b,A)};y.onBeforeCompile=n=>{n.uniforms.uTime=o.uTime,n.uniforms.uSunDir=o.uSunDir,n.uniforms.uMoonDir=o.uMoonDir;for(const b of Object.keys(a))n.uniforms[b]=a[b];Object.assign(n.uniforms,L,k),n.vertexShader=n.vertexShader.replace("#include <common>",`#include <common>
attribute float wet; varying float vWet; varying vec3 vWp;`).replace("#include <begin_vertex>",`#include <begin_vertex>
vWet = wet; vWp = (modelMatrix * vec4(transformed, 1.0)).xyz;`),n.fragmentShader=n.fragmentShader.replace("#include <common>",`#include <common>
varying float vWet; varying vec3 vWp;
${we}
${ae}${lt}${R}`).replace("#include <opaque_fragment>",`outgoingLight *= 1.0 - 0.2 * bcShadow(vWp);${D?`
outgoingLight += diffuseColor.rgb * sandCaustic(vWp);`:""}
#include <opaque_fragment>`).replace("#include <roughnessmap_fragment>",`#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.78, vWet);`).replace("#include <map_fragment>","vec4 sc = texture2D(map, submergedUV(vMapUv, vWp)); diffuseColor.rgb *= vec3(dot(sc.rgb, vec3(0.299, 0.587, 0.114)) * 1.5);").replace("#include <color_fragment>",`#include <color_fragment>
diffuseColor.rgb *= mix(1.0, 0.8, vWet);`),h&&(n.vertexShader=S(n.vertexShader,"varying vec3 vWp;","varying vec3 vWp; attribute float shoreD; varying float vShD;"),n.vertexShader=S(n.vertexShader,"vWet = wet;","vWet = wet; vShD = shoreD;"),n.fragmentShader=S(n.fragmentShader,`varying vec3 vWp;
`,`varying vec3 vWp; varying float vShD;
${ke}
`),n.fragmentShader=S(n.fragmentShader,"diffuseColor.rgb *= mix(1.0, 0.8, vWet);",`diffuseColor.rgb *= mix(1.0, 0.8, vWet);
vec2 swSh; vec4 swV = swash(vShD, vWp.z, uTime, swSh);
float swCov = smoothstep(-0.03, 0.03, swSh.y - vShD), swFilmV = max(swV.z, swCov) * smoothstep(-0.3, 0.0, vShD);
float swFoamV = clamp((swV.x + swV.y * swCov * 0.5 + swV.w * 0.8) * (0.75 + 0.45 * swN(vWp.xz * vec2(2.2, 1.1))), 0.0, 1.0) * smoothstep(-0.05, 0.0, vShD);
diffuseColor.rgb *= mix(1.0, 0.78, swFilmV);
diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.9), swFoamV * 0.95);`),n.fragmentShader=S(n.fragmentShader,"roughnessFactor = mix(roughnessFactor, 0.78, vWet);",`roughnessFactor = mix(roughnessFactor, 0.78, vWet);
roughnessFactor = mix(mix(roughnessFactor, uSwash.w, swFilmV), 0.9, swFoamV);`)),n.fragmentShader=S(n.fragmentShader,"#include <normal_fragment_maps>",`
#include <normal_fragment_maps>
#ifdef MARINE_VOLUME
  float film = ${h?"swFilmV * (1.0 - swFoamV)":".22 * vWet * vWet"};
  float sandGrain = sc.g - .5;
  roughnessFactor = clamp(roughnessFactor + sandGrain*.23 - .31*film, .26, .98);
  normal = normalize(mix(normal, nonPerturbedNormal, .46*film));
#endif`),x&&(n.fragmentShader=S(n.fragmentShader,`#include <common>
`,`#include <common>
${nt}
`),n.fragmentShader=S(n.fragmentShader,`
#include <opaque_fragment>`,`
if (vWp.y < 0.0) {
  float wd = distance(cameraPosition, vWp) * clamp(-vWp.y / max(0.01, cameraPosition.y - vWp.y), 0.0, 1.0);
  ${h?"wd *= 1.0 - smoothstep(0.02, 0.35, vShD - swSh.y);":""}
  vec3 T = exp(-uExt * wd);
  outgoingLight = outgoingLight * T + seaBody(vWp) * (1.0 - T);
}
#include <opaque_fragment>`))},y.customProgramCacheKey=()=>D?`beach-sand-c${D}`:h||x?`beach-sand-w${+h}${+x}`:"beach-sand";const X=new N(s,y);X.receiveShadow=!0,X.userData.dynamic=!0,r.add(X);const De=me(t.footprint,{ramp:"smooth",rim:0,polygonOffset:!0}),re=[];for(let n=0;n<16;n++){const b=-1.2-n*.62,A=.9-n*.12+(n%2?.13:-.13);re.push([A,$(A,b)+.004,b,.25*(n%3),.06,1,.13])}const Y=J(new W(1,1).rotateX(-le/2),De,re);Y.castShadow=!1;const ie=P(r,"footprints");return ie.userData.dynamic=!0,ie.add(V(Y)),Y.userData.dynamic=!0,{g:r,update(){},placeGlitter(){}}}function ft(e,t){const o=P(e,"headlands"),a=q(21),r=[],s=[],u=(l,c,f,p,v,w)=>{for(let d=0;d<w;d++){const x=l+a()*(c-l),h=f+a()*(p-f),z=1-Math.abs((h-(f+p)/2)/((p-f)/2)),y=.8+a()*1.6+z*v*.4;(a()<.5?r:s).push([h,$(h,x)+y*.3+z*v*.5,x,a()*We,y*(1+a()*.5),y*.75,y,(a()-.5)*.4])}};u(10,17,-14,14,5,90),u(-71,-75,K(-73)-2,I(-73)+4,1.5,26);const i=new Ne(1,1);return o.add(J(i,Q("Rock051",{repeat:[1,1],tint:16777215,rough:.9,normal:1.4}),r)),o.add(J(i,Q("Rock051",{repeat:[1,1],tint:13156568,rough:.9,normal:1.4}),s)),o}const Bt=Object.freeze(Object.defineProperty({__proto__:null,SHORE:B,SWASH_GLSL:ke,buildHeadlands:ft,buildShore:ct,sandY:$,shoreX:I,vegX:K},Symbol.toStringTag,{value:"Module"})),ze=.752,H={x:.62,y:ze+.002,z:.8},U=[{x:1,z:1.05,candles:!0,state:"mains",hero:!0,foods:["tart","board"]},{x:3.65,z:1.3,candles:!0,state:"reserved"},{x:6.9,z:1.25,candles:!1,state:"soup"},{x:9.8,z:1.2,candles:!1,state:"mains",foods:["meat","fish"]},{x:12.6,z:1.2,candles:!1,state:"dessert"},{x:-1.9,z:1.2,candles:!1,state:"cleared"},{x:2.2,z:4.6,candles:!1,state:"soup"},{x:5.4,z:4.8,candles:!0,state:"mains",foods:["fish","meat"]},{x:8.6,z:4.8,candles:!1,state:"dessert"},{x:11.8,z:4.6,candles:!1,state:"reserved"},{x:-2.1,z:5.2,candles:!0,state:"cleared"}],dt=U.map(({x:e,z:t,candles:o})=>[e,t,o]),Te=U.flatMap((e,t)=>[1,-1].map((o,a)=>{const r=e.state,s=r==="mains"?e.foods[a]:r==="soup"?"soup":r==="dessert"?"pie":null,u=r==="dessert"||r==="cleared"&&o===-1,i=s==="board",l=(r==="reserved"||r==="mains")&&!i;return{tableIndex:t,side:o,state:r,food:s,cup:u,plate:l,hero:!!e.hero,setting:r!=="cleared",fork:r!=="cleared"&&r!=="soup"&&!i,knife:l,glass:r==="reserved"||r==="mains"||r==="soup",x:i?H.x:e.x,z:i?H.z:e.z+o*.38,contact:l||s==="soup"||s==="pie"||u}}));function pt(e){const{x:t,z:o,side:a,state:r,tableIndex:s}=e,u=((s*7+(a+1)*3)%5-2)*.012,i=a;return r==="mains"?{fork:[t-.1+u,o+i*.035,90-i*32],knife:[t+.1,o-i*.03+u,90+i*24],glass:[t+.14+u,o+i*.25]}:r==="dessert"?{fork:[t+.04+u,o+i*.1,90+i*55],glass:[t+.2,o+i*.2]}:{fork:[t-.19,o,90],knife:[t+.19,o,90],glass:[t+.2,o+i*.2]}}const vt=U.filter(e=>e.state==="cleared").map((e,t)=>({x:e.x,z:e.z,seed:11+t*7})),mt=U.filter(e=>e.state==="reserved").map(e=>({x:e.x+.16,z:e.z+.04})),ht=[...Te.filter(e=>e.contact).map(e=>({x:e.x,z:e.z,size:e.food==="soup"?.25:e.cup&&!e.plate?.2:.32})),...U.filter(e=>e.candles).map(e=>({x:e.x-.1,z:e.z-.15,size:.22})),{...H,size:.3}],Mt=Object.freeze(Object.defineProperty({__proto__:null,CLEARED:vt,CONTACTS:ht,COVERS:Te,HERO_BOARD:H,RESERVED:mt,T:ze,TABLES:dt,TABLE_STATES:U,servicePose:pt},Symbol.toStringTag,{value:"Module"}));export{I as A,ae as B,ht as C,bt as D,Te as E,pt as F,vt as G,H,U as I,St as J,Ct as K,kt as L,ye as M,zt as N,Tt as O,At as P,_t as Q,mt as R,oe as S,dt as T,Bt as U,Mt as V,Ue as W,je as a,ct as b,ft as c,$ as d,$e as e,qe as f,Dt as g,B as h,ke as i,st as j,rt as k,it as l,ce as m,tt as n,m as o,et as p,ut as q,at as r,Ee as s,be as t,Se as u,K as v,se as w,ze as x,we as y,ge as z};
