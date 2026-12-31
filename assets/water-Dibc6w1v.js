import{K as x,w as o,au as b,V as f,$ as y,av as F,O as W}from"./index-B_hssQgy.js";import{n as z}from"./kit-Ccdp4Xf3.js";import{S as G,B as C,W as k,h as p,i as E}from"./tablePlan-CntqvbXO.js";import{W as A,a as T,S as _}from"./WorldCanvas-CwpRuNoz.js";import{COVE_WAVES as R}from"./coveWaves-BEmPoHqM.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./texlocal-BlSjU3XT.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const L=`
  varying vec3 vWorld;
  void main(){
    vec4 w = modelMatrix * vec4(position, 1.0);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }`,d=`
  uniform float uWT, uFogNear, uFogFar, uSpec, uGain, uFres, uWaveAmp, uFoamGain;
  uniform vec3 uSunCol, uFog, uShallow, uNear, uFar, uShoreGlow, uFoamTint;
  ${G}
  ${C}
  #ifdef COAST_SKY
  uniform float uDepthColour, uGlints, uPlankton;
  #endif
  uniform float uSZ[11]; uniform float uSX[11];
  varying vec3 vWorld;
  float shoreX(float z){
    float x = uSX[10];
    for (int i = 0; i < 10; i++) { float z0 = uSZ[i], z1 = uSZ[i+1]; if (z <= z0 && z >= z1) x = mix(uSX[i], uSX[i+1], (z0 - z) / (z0 - z1)); }
    return z > uSZ[0] ? uSX[0] : x;
  }
  float h21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
    return mix(mix(h21(i), h21(i+vec2(1,0)), f.x), mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), f.x), f.y); }
  ${k}
  #ifdef BEACH_SURF
  uniform sampler2D uReflection;
  uniform mat4 uReflectionMatrix;
  uniform float uLookCaustics, uLookFocus, uStudyTide;
  ${A}
  ${R}
  ${T}
  ${_}
  #endif
  /* long, slow swell with crests running across the view: the sun glitter then breaks into a few stacked horizontal
     bars in a narrow column (as the plate paints it) instead of sparkle.  Wavelengths 6..25 m. */
  vec2 ripple(vec2 p, float t){
    float a = vn(vec2(p.x*0.12, p.y*0.34) + vec2(t*0.04, -t*0.05)), b = vn(vec2(p.x*0.12, p.y*0.34) + vec2(5.2, 1.3) - vec2(t*0.03, t*0.09));
    float c = vn(vec2(p.x*0.3, p.y*0.8) + vec2(-t*0.05, t*0.08)), d = vn(vec2(p.x*0.3, p.y*0.8) + vec2(9.1, 4.7) + vec2(t*0.04, t*0.10));
    vec2 s = vec2(0.85 * (a - b), 0.9 * (a - b) + 0.5 * (c - d));
    vec2 q = p * 0.42;
    s += 0.7 * cos(dot(q, vec2(0.16, 0.99)) * 2.1 - t * 0.5) * vec2(0.16, 0.99);
    s += 0.5 * cos(dot(q, vec2(-0.22, 0.98)) * 3.3 - t * 0.6) * vec2(-0.22, 0.98);
    s += 0.2 * cos(dot(q, vec2(0.35, 0.94)) * 5.1 - t * 0.7) * vec2(0.35, 0.94);
    return s;
  }
  /* lacy foam net: thin ridged lines of two noise scales leave small holes, like real sea foam */
  float lacy(vec2 p){
    vec2 w = vec2(vn(p * 0.8 + 3.1), vn(p * 0.8 + 8.7)) - 0.5;
    vec2 q = (p + w * 0.8) * vec2(1.7, 0.8);                      /* a little longer along the shore (z) */
    float blot = vn(q * 1.9) * 0.5 + vn(q * 4.3 + 4.1) * 0.3 + vn(q * 10.0 + 7.7) * 0.2;
    float net = 1.0 - abs(2.0 * (vn(q * 3.1 + 1.3) * 0.6 + vn(q * 7.3 + 6.1) * 0.4) - 1.0);
    return clamp(smoothstep(0.44, 0.64, blot) * 0.75 + smoothstep(0.88, 0.985, net) * 0.45, 0.0, 1.0);
  }
  float band(float d, float c, float w){ return 1.0 - smoothstep(w * 0.4, w, abs(d - c)); }
  void main(){
    vec3 toEye = cameraPosition - vWorld;
    float dist = length(toEye);
    vec3 V = toEye / dist;
    float d = vWorld.x - shoreX(vWorld.z);
    vec2 wind = windSlope(vWorld.xz, uWT);
    float near = 1.0 - smoothstep(30.0, 260.0, dist);
    vec2 r = ripple(vWorld.xz, uWT * 0.35); /* slow swell: fast ripples made the sun glints twinkle */
    /* near-field wave sets running parallel to the waterline: peaked crests that travel toward the shore, steepening
       as they near it (phase gets a slow along-shore wobble so the lines are not ruler straight) */
    float wph = d * 0.58 + uWT * 1.7 + 2.4 * vn(vec2(vWorld.z * 0.06, d * 0.04));
    float wv = 0.5 + 0.5 * sin(wph);
    float wcrest = pow(wv, 4.0);
    float wzone = smoothstep(0.3, 2.0, d) * (1.0 - smoothstep(16.0, 46.0, d)) * (1.0 - smoothstep(25.0, 90.0, dist));
    float wslope = cos(wph) * pow(wv, 3.0) * 2.0;
    vec3 n = normalize(vec3(r.x * 0.13 * (0.35 + near) + r.y * 0.07 - wslope * 0.34 * wzone * uWaveAmp, 1.0, r.y * 0.13 * (0.35 + near) + r.x * 0.04));
    #ifdef BEACH_NIGHT
    float chop = 0.135;
    #else
    float chop = 0.11 + 0.06 * uWaveAmp;
    #endif
    n = normalize(n + vec3(wind.x, 0.0, wind.y) * chop * smoothstep(0.0, 2.6, d));
    #ifdef BEACH_SURF
    vec3 swell=swellAt(vWorld.xz,d,uTime);
    float surfEnergy=clamp(uSurf.x,0.,1.);
    if(uLookEnabled>.5) {
      surfEnergy*=min(1.,uLookStrength)*uLookWaves;
      vec3 spectrum=waveSpectrum(vWorld.xz,vec2(-.96,.28),uTime*uSurf.y,1.53,max(.08,d*.07));
      n.xz=.48*n.xz+.15*spectrum.xy;
      wcrest*=min(1.,uLookStrength)*uLookWaves;
    }
    float shallows = smoothstep(.0, 3.4, d);
    float rippleGain=.62*sqrt(surfEnergy)*mix(.22,1.,shallows);
    n=normalize(vec3(n.x*rippleGain-swell.y, 1., n.z*rippleGain-swell.z));
    #ifdef COVE_WAVES
    if(uLookEnabled>.5 && uCove_WATER_NORMALS>.5 && (uCove_GERSTNER_WAVE_ITERATIONS+uCove_NOISE_WAVE_ITERATIONS)>.5){
      vec2 detail=coveSlope(vWorld.xz,V,uCoveClock*uSurf.y);
      n=normalize(n-vec3(detail.x,0.,detail.y)*smoothstep(.05,2.3,d)*sqrt(uSurf.x));
    }
    #endif
    #endif
    vec3 R = reflect(-V, n);
    #ifdef BEACH_SURF
    // Project the mean plane, then bend it with the actual wave normal.
    // Off-axis mirror coordinates use the camera basis, including roll.
    vec4 mirror=uReflectionMatrix*vec4(vWorld.x,0.,vWorld.z,1.);
    vec2 uv=mirror.xy/max(.001,mirror.w);
    vec2 slope=(mat3(viewMatrix)*vec3(n.x,0.,n.z)).xz;
    uv+=slope*vec2(.062,.13)*smoothstep(.1,1.4,d);
    vec2 edge=min(uv,1.-uv);
    vec4 land=texture2D(uReflection,clamp(uv,.001,.999));
    float coverage=land.a*smoothstep(.0,.032,min(edge.x,edge.y))*step(.001,mirror.w);
    #endif
    float cosv = clamp(dot(V, n), 0.0, 1.0);
    float F = 0.03 + 0.97 * pow(1.0 - cosv, 5.0);
    vec3 sky = skyColor(normalize(vec3(R.x, max(R.y, 0.015), R.z))); /* the real sky: clouds, sun glow, gradient */
    /* depth colour: teal shallows fading into the deep colour with distance from the waterline */
    vec3 deep = mix(uNear, uFar, smoothstep(20.0, 110.0, length(vWorld.xz)));
    vec3 base = mix(uShallow, deep, smoothstep(0.0, 5.0, d));
    #if defined(BEACH_SURF) && defined(CLEAR_SHOAL)
    base=shoalLight(V,n,base,d,dist);
    #elif defined(BEACH_SURF)
    if(uLookEnabled>.5) base=shoalLight(V,n,base,d,dist);
    #endif
    #ifdef BEACH_SURF
    if(uLookEnabled>.5){
      vec3 bed=seaBed(vWorld,refract(-V,n,.7502));
      base=waterTransfer(base,uShallow,bed.z);
    }
    #endif
    #ifdef COAST_SKY
    // Long sandbars, with a clear patch over their crests. Deeper water
    // absorbs red first. Keep the premultiplied shoreline's body subtraction.
    float shoal=vn(vWorld.xz*vec2(.26,.13)+.47*vn(vWorld.xz*.64));
    float bank=smoothstep(.37,.78,shoal)*smoothstep(.7,3.,d)*(1.-smoothstep(6.,20.,d));
    base=mix(base,uShallow*1.19,bank*.35*uDepthColour);
    base*=exp(-vec3(.62,.26,.12)*smoothstep(5.,37.,d)*uDepthColour);
    #endif
    /* Photon-like: dark body colour, the sky takes over toward the horizon (fresnel), a little at normal incidence */
    vec4 bcl = bcClouds(normalize(vec3(R.x, max(R.y, 0.015), R.z)));
    if (d < -0.05) discard; // after footprint derivatives
    sky = mix(sky, bcl.rgb, bcl.a);                          /* the same cloud deck reflected too */
    #ifdef BEACH_NIGHT
    // The sky light spreads on the unresolved facets either side of a swell.
    sky *= 1.0 + 1.6 * smoothstep(0.06, 0.31, R.y) * (1.0 - smoothstep(0.58, 0.83, R.y));
    #endif
    #ifdef BEACH_SURF
    sky=mix(sky,land.rgb,.92*coverage);
    // Warm backlight through thin crests on the sunset beach, cooler
    // transmitted light on the open strand. No glow in the troughs.
    float crestLight=smoothstep(.015,.145,swell.x)*smoothstep(.0,3.,d);
    #ifndef BEACH_NIGHT
    float againstSun=pow(max(.0,dot(-V.xz,uSunDir.xz)),4.);
    base+=mix(vec3(.018,.18,.13),vec3(.64,.27,.11),againstSun)*crestLight;
    #endif
    #endif
    vec3 col = mix(base * uGain, sky * 0.9, clamp(F * uFres + 0.02, 0.0, uFres));
    col *= 1.0 - 0.2 * bcShadow(vec3(vWorld.x, 0.0, vWorld.z)) * (1.0 - smoothstep(60.0, 300.0, dist));   /* slow cloud shadow */
    col = mix(col, base * uGain * 1.25 + vec3(0.02, 0.06, 0.06), wcrest * wzone * 0.28);   /* lit translucent wave faces */
    #ifdef BEACH_NIGHT
    float s = max(dot(R, uMoonDir), 0.0);
    #else
    float s = max(dot(R, uSunDir), 0.0);
    #endif
    /* round 9: narrower glint lobes, and no glitter in the shallows (the white blob over the wet sand came from here) */
    float glint = pow(s, 320.0) * 0.9 + pow(s, 90.0) * 0.14 + pow(s, 14.0) * 0.025;
    glint *= smoothstep(1.0, 9.0, d);
    #ifndef BEACH_NIGHT
    // A narrow path on the moving facets, falling away to either side of the sun.
    float path = sunPath(R, uSunDir, 13.0);
    glint = glint * 0.58 + (pow(min(s, 1.0), 1400.0) * 3.8 + path * 0.95) * smoothstep(1.0, 6.0, d);
    #endif
    #ifdef BEACH_SURF
    glint *= 1.-coverage;
    #endif
    #ifdef COAST_SKY
    float spread=.00032+min(.02,fwidth(s)*.4);
    float facetLight=exp(-max(0.,1.-s)/spread)*.00032/spread;
    glint=(glint+facetLight*smoothstep(1.,8.,d)*(1.-coverage))*uGlints;
    #endif
    col += uSunCol * glint * uSpec;
    #ifdef BEACH_NIGHT
    col += uSunCol * 0.014 * (r.x + r.y);
    #else
    col += uSunCol * 0.04 * (r.x + r.y);
    #endif
    /* foam: slow surges that follow the real waterline, lacy, faded with distance; plus the breaking wave lines and
       the trailing foam they leave behind them */
    vec2 fp = vWorld.xz;
    float lace = lacy(fp * 1.6 + vec2(uWT * 0.05, 0.0));
    float lace2 = lacy(fp * vec2(2.4, 1.1) + vec2(3.7, uWT * 0.02));
    float surge = 0.5 + 0.5 * sin(uWT * 0.42 + vWorld.z * 0.05);
    float surge2 = 0.5 + 0.5 * sin(uWT * 0.31 + vWorld.z * 0.07 + 1.7);
    float foam = band(d, 0.12 + 0.55 * surge, 0.34) * (0.35 + 0.65 * lace)
               + band(d, 1.5 + 0.9 * surge2, 0.42) * lace * 0.9
               + band(d, 3.4 + 0.7 * sin(uWT * 0.27 + vWorld.z * 0.09), 0.5) * lace * 0.5
               + (1.0 - smoothstep(0.0, 0.5 + 0.4 * surge, d)) * 0.55;
    float brk = smoothstep(0.55, 0.92, wcrest) * (1.0 - smoothstep(5.0, 17.0, d)) * smoothstep(0.6, 1.6, d);
    float trail = pow(0.5 + 0.5 * sin(wph - 1.15), 5.0) * (1.0 - smoothstep(4.0, 12.0, d)) * smoothstep(0.5, 1.5, d);
    #ifdef BEACH_SURF
    // Swash persists on a quiet beach. Breaking foam follows the raised
    // part of the displaced surface, and its trail outlives the crest.
    foam *= sqrt(surfEnergy);
    #if defined(CLEAR_SHOAL) || defined(BEACH_NIGHT)
    if(uLookEnabled>.5 && uStudyTide>=0.){
      float line=d-(1.2+.44*(10.-uStudyTide))+.18*vn(fp);
      foam+=.84*exp(-line*line*15.)*lace;
    }
    #endif
    brk *= surfEnergy * mix(.38,1.,smoothstep(-.045,.075,swell.x));
    trail *= surfEnergy;
    #endif
    foam += brk * (0.35 + 0.8 * lace2) + trail * lace * 0.65;
    foam *= (1.0 - smoothstep(18.0, 110.0, dist)) * (0.5 + 0.5 * lace);
    foam = clamp(foam, 0.0, 1.0);
    #ifdef BEACH_NIGHT
    vec3 foamCol = uFoamTint * mix(0.78, 1.05, uGain) * uFoamGain * (1.0 - 0.18 * bcShadow(vec3(vWorld.x, 0.0, vWorld.z)));
    #else
    vec3 foamCol = vec3(1.0, 0.97, 1.0) * mix(0.78, 1.05, uGain) * (1.0 - 0.18 * bcShadow(vec3(vWorld.x, 0.0, vWorld.z)));
    #endif
    col = mix(col, foamCol, foam * 0.40);
    #ifdef BEACH_NIGHT
    /* Snowdrop's glow stays in the existing breaking-wave and foam masks: no emissive open sea, dry sand or new noise. */
    float glowMask = clamp(foam * 0.70 + brk * 0.35 + trail * 0.25, 0.0, 1.0)
                   * (1.0 - smoothstep(1.5, 8.0, d)) * (1.0 - smoothstep(18.0, 60.0, dist));
    #ifdef COAST_SKY
    // A cool bioluminescent seam in breaking water only. Filter out
    // unresolved colonies before the receding wave reaches the horizon.
    float colonies=smoothstep(.32,.72,vn(fp*2.9+.48*r+vec2(uWT*.13,0.)));
    float grain=1.-smoothstep(.012,.19,length(fwidth(fp)));
    col+=vec3(.004,.68,.94)*glowMask*colonies*grain*uPlankton;
    glowMask*=uPlankton;
    #endif
    col += uShoreGlow * glowMask;
    #endif
    float f = smoothstep(uFogNear, uFogFar, dist);
    col = mix(col, uFog, f);
    /* shallow water is translucent: the wet sand shows through at the edge */
    float alpha = max(smoothstep(0.0, 2.2, d + (vn(fp * 1.3) - 0.5) * 0.5), foam * 0.7);
    gl_FragColor = vec4(col, alpha);
  }`,i=d.replace("uniform vec3 uSunCol, uFog, uShallow, uNear, uFar, uShoreGlow, uFoamTint;",`uniform vec3 uSunCol, uFog, uShallow, uNear, uFar, uShoreGlow, uFoamTint, uGlK, uGlW, uLampP, uLampC;
  uniform float uGlNear, uLampW;`).replace(`float glint = pow(s, 320.0) * 0.9 + pow(s, 90.0) * 0.14 + pow(s, 14.0) * 0.025;
    glint *= smoothstep(1.0, 9.0, d);`,`
    /* a column under the moon: narrow across (azimuth), long down the sea (elevation), broken by the swell */
    float az = 1.0 - dot(normalize(R.xz + 1e-4), normalize(uMoonDir.xz)), el = R.y - uMoonDir.y;
    float path = exp(-az * uGlK.y - el * el * uGlK.z) * smoothstep(0.15, 0.85, 0.5 + 0.5 * (r.x + r.y));
    float glint = pow(s, uGlK.x) * uGlW.x + path * uGlW.y;
    glint *= smoothstep(1.0, uGlNear, d);`).replace("col += uShoreGlow * glowMask;",`col += uShoreGlow * glowMask;
    /* the lit buoy's streak toward the eye (core/water.js lamp streaks), broken by the swell */
    vec2 vd = normalize(V.xz + 1e-4), off = vWorld.xz - uLampP.xz;
    float along = dot(off, vd), lat = dot(off, vec2(-vd.y, vd.x)), lw = uLampW * (1.0 + 0.15 * r.x);
    float streak = exp(-lat * lat / (lw * lw)) * exp(-max(along, 0.0) * 0.16) * smoothstep(-1.0, 0.5, along);
    col += uLampC * streak * smoothstep(0.25, 0.75, vn(vec2(lat * 3.0, along * 1.8 + uWT * 0.3))) * 1.6 * (1.0 - cosv * 0.6);`);if(i.split("uGlK").length<3||!i.includes("uLampC * streak"))throw new Error("Beach water: night splice did not apply");const t=d.replace("uniform float uWT, uFogNear, uFogFar, uSpec, uGain, uFres, uWaveAmp, uFoamGain;","uniform float uWT, uFogNear, uFogFar, uSpec, uGain, uFres, uWaveAmp, uFoamGain, uFoamScale;").replace("vec2 r = ripple(vWorld.xz, uWT * 0.35);","vec2 r = ripple(vWorld.xz, uWT * 0.35) * uWaveAmp;").replace("float lace = lacy(fp * 1.6 +","float lace = lacy(fp * 1.6 * uFoamScale +").replace("float lace2 = lacy(fp * vec2(2.4, 1.1) +","float lace2 = lacy(fp * vec2(2.4, 1.1) * uFoamScale +").replace("vec3 foamCol = vec3(1.0, 0.97, 1.0) * mix(0.78, 1.05, uGain) *","vec3 foamCol = vec3(1.0, 0.97, 1.0) * mix(0.78, 1.05, uGain) * uFoamGain *").replace("smoothstep(0.44, 0.64, blot) * 0.75","smoothstep(0.52, 0.70, blot) * 0.5");if(t.split("uFoamScale").length<4||!t.includes("* uWaveAmp;")||!t.includes("uGain) * uFoamGain *")||!t.includes("0.70, blot"))throw new Error("Beach water: dusk splice did not apply");const H=(a,e,r)=>{if(a.split(e).length!==2)throw new Error(`Beach water: splice anchor not unique: ${e.slice(0,48)}`);return a.replace(e,r)},h=a=>[["uniform float uSZ[11];",`${E}
  uniform vec2 uClear;
  uniform float uSZ[11];`],["vec3 col = mix(base * uGain, sky * 0.9, clamp(F * uFres + 0.02, 0.0, uFres));",`vec3 col = mix(base * uGain, sky * 0.9, clamp(F * uFres + 0.02, 0.0, uFres));
    float bw = 1.0 - clamp(F * uFres + 0.02, 0.0, uFres);   /* the body colour's share of col */`],["/* slow cloud shadow */",`/* slow cloud shadow */
    bw *= 1.0 - 0.2 * bcShadow(vec3(vWorld.x, 0.0, vWorld.z)) * (1.0 - smoothstep(60.0, 300.0, dist));`],["wcrest * wzone * 0.28);",`wcrest * wzone * 0.28);
    bw = mix(bw, 1.25, wcrest * wzone * 0.28);`],["float foam = band(d, 0.12 + 0.55 * surge, 0.34) * (0.35 + 0.65 * lace)",`vec2 swSh; vec4 sw = swash(-d, vWorld.z, uTime, swSh);
    float foam = (sw.x + sw.y * (1.0 - smoothstep(0.5, 2.5, d))) * (0.35 + 0.65 * lace)`],["+ (1.0 - smoothstep(0.0, 0.5 + 0.4 * surge, d)) * 0.55;",";"],["col = mix(col, foamCol, foam * 0.40);",`col = mix(col, foamCol, foam * 0.40);
    bw *= 1.0 - foam * 0.40;`],["col = mix(col, uFog, f);",`col = mix(col, uFog, f);
    bw *= 1.0 - f;`],[`float alpha = max(smoothstep(0.0, 2.2, d + (vn(fp * 1.3) - 0.5) * 0.5), foam * 0.7);
    gl_FragColor = vec4(col, alpha);`,`
    float tr = (1.0 - smoothstep(uClear.x, uClear.y, d + (vn(fp * 1.3) - 0.5) * 0.5)) * smoothstep(36.0, 32.0, vWorld.z) * smoothstep(-216.0, -212.0, vWorld.z);
    float bt = clamp(bw * tr, 0.0, 1.0);
    float bare = smoothstep(0.02, 0.35, -d - swSh.y);   /* the backwash has drained off this sand */
    #ifdef BEACH_SURF
    // Fade the film into the sand during run-up instead of ending on the mesh seam.
    bare = max(bare, 1.0 - smoothstep(-.05, .42, d));
    #endif
    gl_FragColor = vec4(max(col - base * uGain * bt, 0.0), 1.0 - bt) * (1.0 - bare);`]].reduce((e,[r,u])=>H(e,r,u),a),N=h(i),B=h(t);function te(a,e,r,u,v){const c=new x(1400,1400,2,2);c.rotateX(-Math.PI/2),c.translate(640,0,-500);const w=new o(e.seaShallow),g=new o(e.seaNear),S=new o(e.seaFar),n=!!e.swash,m=new b({vertexShader:L,fragmentShader:e.night?n?N:i:e.foamScale?n?B:t:d,transparent:!0,...n?{premultipliedAlpha:!0}:{},...e.night?{defines:{BEACH_NIGHT:1}}:{},uniforms:{uShallow:{value:w},uNear:{value:g},uFar:{value:S},uSZ:{value:p.map(s=>s[0])},uSX:{value:p.map(s=>s[1])},...u,...v,uWT:{value:0},uFres:{value:e.seaFres??.55},uWaveAmp:{value:e.waveAmp??1},uFogNear:{value:e.fog.near},uFogFar:{value:e.fog.far*.9},uSpec:{value:e.seaSpec??.8},uGain:{value:e.seaGain??.5},uSunCol:{value:new o(e.glitter)},uFog:{value:new o(e.fog.color)},uShoreGlow:{value:new o(e.shoreGlow??0).multiplyScalar(e.shoreGlowGain??1)},uFoamTint:{value:new o(e.foam??16777215)},uFoamGain:{value:e.foamGain??1},...e.foamScale?{uFoamScale:{value:e.foamScale}}:{},...n?{uSwash:{value:new F(...e.swash)},uClear:{value:new y(...e.waterClear)}}:{},...e.night?{uGlK:{value:new f(...e.moonGlint.k)},uGlW:{value:new f(...e.moonGlint.w)},uGlNear:{value:e.moonGlint.near},uLampP:{value:new f(...e.seaLamp.at)},uLampC:{value:new o(e.seaLamp.color).multiplyScalar(e.seaLamp.gain)},uLampW:{value:e.seaLamp.w}}:{}}}),l=z(new W(c,m));return l.name="sea",l.userData.dynamic=!0,l.frustumCulled=!1,a.add(l),{sea:l,update:s=>{m.uniforms.uWT.value=s*.3}}}export{te as buildSea};
