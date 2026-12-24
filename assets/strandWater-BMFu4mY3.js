import{V as L,a5 as B,a8 as G,v as j,w as K,aU as X,aV as Y,R as J,q as Q,a3 as Z}from"./index-CVQZXZsH.js";import{c as $,d as ee,a as te}from"./lagoonWater-DInMYnyg.js";const ae=$+`
float littoralFresnel(float dotEye,bool narrow){
  if(narrow)return coastFresnel(-dotEye);
  return mix(.02,1.,pow(clamp(1.+dotEye,0.,1.),5.));
}
float littoralPhase(float cosine){
  float t=clamp(.5-.5*cosine,0.,1.);
  return 1.5*exp2(-15.*pow(t,.3))+exp2(-6.25*sqrt(t));
}
vec2 littoralStep(float position,float count){
  float s=pow(11.,position/count);
  return vec2(.1*(s-1.),.1*s*log(11.)/count);
}
vec3 littoralEnergy(vec3 loss,float span){
  vec3 through=exp(-span*loss);
  return mix(vec3(span),(1.-through)/max(loss,vec3(.00001)),step(vec3(.00001),loss));
}
`,re=ae+`
uniform float littoralCount;
uniform bool littoralWindow;
vec3 littoralScatter(float distanceInWater,float depth,vec3 medium,vec3 pigment){
  float path=min(12.,distanceInWater);
  vec3 sun=normalize(bcLight());
  vec3 dir=normalize(vWorld-cameraPosition);
  #ifdef LITTORAL_DIVE
    dir=normalize(vWorld);
  #endif
  float endDepth=min(path,max(0.,depth));
  float sunDepth=endDepth/max(.14,sun.y);
  float phase=5.*littoralPhase(dot(sun,dir));
  vec3 direct=uSunCol*uTwilight.w*phase;
  vec3 ambient=vec3(.13+1.3*uTwilight.w)*(.7+.3*dir.y);
  vec3 light=vec3(0.),through=vec3(1.);
  // Stable half-step quadrature avoids sparkling as the surface moves.
  for(int i=0;i<64;i++){
    if(float(i)>=littoralCount)break;
    vec2 band=littoralStep(float(i)+.5,littoralCount);
    float span=band.y*path;
    vec3 beam=direct*exp(-1.1*sunDepth*band.x*medium);
    vec3 sky=ambient*exp(-endDepth*band.x*medium);
    light+=through*(beam+sky)*pigment*littoralEnergy(medium,span);
    through*=exp(-medium*span);
  }
  return light;
}
`;function P(e,t){if(t)return`#define LITTORAL_DIVE
`+e.replace("float transmitted=smoothstep(.02,.21,outgoing.y);","float transmitted=smoothstep(.02,.21,outgoing.y)*(1.-littoralFresnel(dot(ray,inward),littoralWindow));");const a=e.indexOf("vec3 estuary("),n=e.indexOf("vec3 shallowLight(",a);if(a<0||n<0)throw Error("Missing strand volume");return e.slice(0,a)+re+`
vec3 estuary(vec3 c,float distanceInWater,vec2 p){
  float region=smoothstep(4.,34.,p.x-shoreX(p.y));
  vec3 tint=mix(vec3(.55,1.15,.89),vec3(.29,.75,1.28),region);
  vec3 pigment=strandScatter*mix(vec3(1.),tint,strandSand.z);
  vec3 light=littoralScatter(distanceInWater,bedDepth(p),strandLoss,pigment);
  return c*exp(-distanceInWater*strandLoss)+light/(1.+light);
}
`+e.slice(n)}function s(e,t,a){if(e.split(t).length!==2)throw Error("Unexpected surf shader near "+t);return e.replace(t,a)}const ne=`
uniform sampler2D strandNoise;
uniform vec4 strandWind; // strength, seconds times speed, large wave, fine normals
float seaNoise(vec2 p){return textureLod(strandNoise,p,0.).r;}
float rollingHeight(vec2 p){
  float h=1.-seaNoise((p+strandWind.y)/150.);
  return (.5*h*h-.30)*strandWind.x;
}
vec3 roller(vec2 p){
  float h=rollingHeight(p);
  vec2 grad=h-vec2(rollingHeight(p-vec2(.3,0.)),rollingHeight(p-vec2(0.,.3)));
  vec2 offset=p-cameraPosition.xz;
  return vec3(h,grad/.3)*strandWind.z/(1.+dot(offset,offset)/65536.);
}
`;function O(e){return e=s(e,"vec3 swellAt(",ne+`
vec3 swellAt(`),e=s(e,"float t=time*uSurf.y;","vec3 lift=roller(p); float t=time*uSurf.y;"),s(e,"return w*limit*uSurf.x;","if(uLookEnabled>.5&&uLookDisplace<.5)w.x=0.; return (w+lift)*limit*uSurf.x;")}function ie(e){return s(O(e),"if(uLookEnabled<.5 || uLookDisplace>.5) w.y+=","w.y+=")}const oe=`
uniform vec4 strandSand; // active, vanilla texture, biome, projected caustics
uniform vec3 strandLoss,strandScatter;
uniform vec4 strandMirror; // use wind study, reflections, sky, sun
uniform float strandSteps;
uniform highp sampler2D strandDepth;
uniform mat4 strandVP;

vec3 waterBands(vec2 p,out float envelope){
  mat2 turn=mat2(-.737369,-.675491,.675491,-.737369);
  envelope=max(.1,seaNoise(p/600.));
  float shift=.5*envelope+.035*strandWind.y;
  vec2 a=turn*p,b=turn*a,c=turn*b;
  return vec3(seaNoise(a/vec2(48.,12.)+shift),seaNoise(b/vec2(12.,48.)+shift),
              seaNoise(c/32.+shift));
}
float capHeight(vec2 p){
  float amp;
  vec3 bands=waterBands(p,amp);
  return dot(bands,vec3(1./60.))*amp;
}
vec2 capSlope(vec2 p,vec2 sight,float dist){
  if(strandWind.x==0.)return vec2(0.);
  float stepSize=strandWind.w>.5?.025:.15+min(dist/224.,3.);
  p-=33.*capHeight(p)*sight;
  vec2 h=vec2(capHeight(p+vec2(stepSize,0.)),capHeight(p+vec2(0.,stepSize)));
  vec2 gradient=(h-capHeight(p))/stepSize;
  vec3 bump=normalize(vec3(gradient,1.-pow(abs(gradient.x+gradient.y),2.)));
  bump=vec3(0.,0.,1.)+10.*strandWind.x*(bump-vec3(0.,0.,1.));
  return bump.xy/max(.45,bump.z)*(1.-smoothstep(23.,95.,dist));
}
float bedFlecks(vec2 p,float depth){
  vec3 sun=bcLight();
  vec2 q=p+depth*sun.xz/max(.1,sun.y);
  float amp;
  vec3 folds=abs(2.*waterBands(q,amp)-1.)*2.-1.;
  float caustic=exp((1.+5.*sqrt(amp))*(dot(folds,folds)/3.-.5));
  return mix(1.,.25+caustic*strandSand.w,min(depth,1.)*uTwilight.w);
}
vec3 estuary(vec3 c,float distanceInWater,vec2 p){
  vec3 trans=exp(-distanceInWater*strandLoss);
  vec3 integral=(1.-trans)/max(vec3(.00001),strandLoss);
  integral=mix(vec3(distanceInWater),integral,step(vec3(.00001),strandLoss));
  float region=smoothstep(4.,34.,p.x-shoreX(p.y));
  vec3 tint=mix(vec3(.55,1.15,.89),vec3(.29,.75,1.28),region);
  vec3 scatter=strandScatter*integral*mix(vec3(1.),tint,strandSand.z);
  scatter/=1.+scatter;
  return c*trans+scatter*(.13+1.3*uTwilight.w);
}
vec3 shallowLight(vec3 c,vec3 hit){
  if(strandSand.x<.5)return c;
  float depth=bedDepth(hit.xy);
  vec3 surface=c;
  if(strandSand.y>.5){
    vec2 blocks=floor(vWorld.xz*12.)/12.;
    surface*=.73+.53*seaNoise(blocks*.013+strandWind.y*.008);
    surface*=sqrt(max(.0,dot(surface,vec3(.2126,.7152,.0722))));
  }
  float flecks=bedFlecks(hit.xy,depth);
  surface*=mix(1.,flecks,.45*(1.-smoothstep(6.,20.,hit.z)));
  return estuary(surface,hit.z,hit.xy);
}

// March the oblique, mirrored depth buffer. Unlike the mean-plane UV
// lookup this follows the reflected direction even on a steep facet.
vec4 strandTrace(vec3 dir,float fresnel){
  if(dir.y<=0.||strandSteps<1.)return vec4(0.);
  float count=floor(.5+mix(15.,strandSteps,fresnel));
  vec4 origin=strandVP*vec4(vWorld,1.),stepRay=strandVP*vec4(dir,0.);
  for(int k=1;k<=400;k++){
    if(float(k)>count)break;
    float t=float(k)/count;
    vec4 cur=origin+stepRay*(.075+72.*t*t);
    if(cur.w<.001)break;
    vec3 pixel=.5+.5*cur.xyz/cur.w;
    vec2 rim=min(pixel.xy,1.-pixel.xy);
    if(min(rim.x,rim.y)<0.)break;
    float z=textureLod(strandDepth,pixel.xy,0.).r;
    if(z<.99999&&pixel.z>=z&&pixel.z-z<.05){
      vec4 target=textureLod(uReflection,pixel.xy,0.);
      target.a*=smoothstep(0.,.04,min(rim.x,rim.y));
      return target;
    }
  }
  return vec4(0.);
}
`;function se(e){return e=s(O(e),`void main(){
    vec3 toEye`,oe+`
void main(){
    vec3 toEye`),e=s(e,"vec3 R = reflect(-V, n);",`vec2 ripples=capSlope(vWorld.xz,-V.xz,dist)*smoothstep(.06,2.7,d);
    n=normalize(n-vec3(ripples.x,0.,ripples.y));
    vec3 R = reflect(-V, n);`),e=s(e,"base=waterTransfer(base,uShallow,bed.z);","base=shallowLight(waterTransfer(base,uShallow,bed.z),bed);"),e=s(e,"sky=mix(sky,land.rgb,.92*coverage);",`
    if(strandMirror.x>.5){
      sky*=strandMirror.z;
      if(strandMirror.y>.5){
        vec4 traced=strandTrace(R,F);
        land.rgb=mix(land.rgb,traced.rgb,traced.a);
        coverage=max(coverage,traced.a);
      }
    }
    sky=mix(sky,land.rgb,.92*coverage);`),e=s(e,"sky * 0.9, clamp(F * uFres + 0.02, 0.0, uFres)","sky * 0.9, strandMirror.y*clamp(F * uFres + 0.02, 0.0, uFres)"),s(e,"col += uSunCol * glint * uSpec;",`
    if(strandMirror.x>.5){
      vec3 h=normalize(V+uSunDir);
      float a2=max(.035*.035,fwidth(s)*.008);
      float nh=max(0.,dot(n,h));
      float dggx=a2/(3.14159*pow(1.+(a2-1.)*nh*nh,2.));
      glint=.25*glint+.035*dggx*max(0.,dot(n,uSunDir))*smoothstep(.4,4.,d)*(1.-coverage);
    }
    col += uSunCol * glint * uSpec*strandMirror.w*strandMirror.y;`)}function le(e){let t=ee(e);const a=t.indexOf("vec3 marineFog("),n=t.indexOf("vec3 sandLight(",a);return t=t.slice(0,a)+`vec3 marineFog(vec3 c,float reach){
    return estuary(c,reach,cameraPosition.xz+normalize(vWorld).xz*reach);
  }
  `+t.slice(n),t=s(t,"return marineFog(c,t);","return estuary(c*bedFlecks(xz,bedDepth(xz)),t,xz);"),t=s(t,"(uLookDisplace>.5?wave.x:0.)","wave.x"),t=s(t,"vec2 slope=wave.yz;","vec2 slope=wave.yz+capSlope(hit.xz,ray.xz,reach);"),t=s(t,"float alpha=mix(lagoonInk.w,1.,min(1.,reach/abs(lagoonBody.z)));","float alpha=1.-exp(-reach*.17);"),s(t,"wet=marineFog(mix(wet,lagoonInk.rgb,.095*alpha),reach);","wet=marineFog(wet,reach);")}function ce(e){return e=s(e,"vec4 nd(vec2 uv)",`
    uniform sampler2D strandNoise;
    uniform vec2 strandFilm;
    vec2 wetLensCoord(vec2 uv){
      float wet=strandFilm.x;
      bool below=strandFilm.y>.5;
      vec2 scale=below?vec2(.3):vec2(.5,.25+.25*wet*wet);
      scale.x*=uTexel.y/max(.000001,uTexel.x);
      float drops=texture2D(strandNoise,(uv-vec2(0.,below?0.:wet))*scale).r;
      float amount=below?drops*drops:sqrt(clamp((drops-(1.-sqrt(wet))*.7)*(1.+wet),0.,1.));
      return .5+(uv-.5)*(1.-amount*.3*(below?.26:.48*smoothstep(.01,.35,wet)));
    }
    vec4 nd(vec2 uv)`),s(e,"vec3 col = texture2D(tColor, vUv).rgb;","vec3 col = texture2D(tColor, wetLensCoord(vUv)).rgb;")}const de={"sky-window":{position:[32,-1.25,-23],target:[32.14,1.3,-23.17],fov:107},breakers:{position:[14,1.1,-5],target:[-1,.6,-20],fov:65},"under-strand":{position:[32,-.96,-23],target:[38,.95,-29],fov:91}};function ue(){const t=new Uint8Array(16384);let a=45832;for(let i=0;i<t.length;i++)a=Math.imul(a,1664525)+1013904223>>>0,t[i]=a>>>24;const n=new X(t,128,128,Y);return n.wrapS=n.wrapT=J,n.minFilter=n.magFilter=Q,n.needsUpdate=!0,n}function pe(e,t=new L,a=new L){const n=.01+e.Silt_Dirt_Amount;for(let i=0;i<3;i++){const c="RGB"[i];t.setComponent(i,e["Silt_Water_Absorb_"+c]+e["Silt_Dirt_Absorb_"+c]*n),a.setComponent(i,e["Silt_Dirt_Scatter_"+c]*n/3.14)}return{loss:t,scatter:a}}function ve(e,t,a){return a||t==null||e<t?0:Math.max(0,1-(e-t)/5)}function F(e,t,a,n=e.vertexShader){const i=new Z;for(const c of["side","transparent","blending","depthTest","depthWrite","premultipliedAlpha","toneMapped","lights","fog"])i[c]=e[c];return i.defines={...e.defines},i.vertexShader=n,i.fragmentShader=a,i.uniforms={...e.uniforms,...t},i}function he(e,t,a,n,i){var V,I;const c=t.getObjectByName("sea");if(!((I=(V=c==null?void 0:c.material)==null?void 0:V.defines)!=null&&I.BEACH_SURF)||!i)return null;const b=c.material,k=()=>({value:new G}),o={littoralCount:{value:0},littoralWindow:{value:!1},strandWind:k(),strandSand:k(),strandMirror:k(),strandNoise:{value:null},strandDepth:{value:null},strandVP:{value:null},strandSteps:{value:0},strandLoss:{value:new L},strandScatter:{value:new L}},R={strandNoise:o.strandNoise,strandFilm:{value:new B}};let v=!1,d,l,W,N,_,h,g=!1,E=!1,z;function U(p){const m=a(),x=!m.whitecapsActive||m.Whitecaps_WATER_REFLECTIONS,w=!!(m.enabled&&x&&!p.userData.strandDive&&(m.littoralActive?m.Littoral_SCREENSPACE_REFLECTIONS:m.whitecapsActive));_=i.depth(w)}function C(){c.material===d&&(c.material=b),W&&(W.layers.mask=N,W=null),l==null||l.removeFromParent(),g=!1}function D(){var p;C(),d==null||d.dispose(),l==null||l.material.dispose(),l==null||l.geometry.dispose(),h==null||h.dispose(),(p=o.strandNoise.value)==null||p.dispose(),o.strandNoise.value=o.strandDepth.value=null,d=l=h=z=null,E=!1}function H(p,m,x,w){const r=a(),u=r.whitecapsActive,f=r.siltActive;if(v!==r.littoralActive&&(D(),v=r.littoralActive),!r.enabled||!(u||f||v)){d&&D();return}if(!d){o.strandNoise.value=ue();const y=se(b.fragmentShader);d=F(b,o,v?P(y,!1):y,ie(b.vertexShader))}const S=!!(p.userData.strandDive&&(f||v));o.littoralCount.value=r.Littoral_rayMarchSampleCount,o.littoralWindow.value=r.Littoral_SNELLS_WINDOW;const q=!u||r.Whitecaps_WATER_REFLECTIONS;if(o.strandMirror.value.set(+(u||v),+q,+(!u||r.Whitecaps_WATER_BACKGROUND_SPECULAR),+(!u||r.Whitecaps_WATER_SUN_SPECULAR)),o.strandWind.value.set(u?r.Whitecaps_WATER_WAVE_STRENGTH:0,x*(u?r.Whitecaps_WATER_WAVE_SPEED:1),+(u&&r.Whitecaps_LARGE_WAVE_DISPLACEMENT),+(u&&r.Whitecaps_HYPER_DETAILED_WAVES)),o.strandSand.value.set(+(f||v),+(f&&r.Silt_Vanilla_like_water),+(f&&r.Silt_BIOME_TINT_WATER),f?r.Silt_WATER_CAUSTICS_BRIGHTNESS:1),f?pe(r,o.strandLoss.value,o.strandScatter.value):(o.strandLoss.value.set(.3604,.184,.16761),o.strandScatter.value.setScalar(.105/3.14)),o.strandSteps.value=_.texture?u?r.Whitecaps_SSR_STEPS:30:0,o.strandDepth.value=_.texture,o.strandVP.value=_.projection,c.material=d,S){if(!l){const y=le(d.fragmentShader),A=F(d,{},v?P(y,!0):y,te);A.depthTest=A.depthWrite=!1,l=new j(new K(2,2),A),l.name="Strand dive",l.frustumCulled=!1,l.layers.set(2)}W=p,N=p.layers.mask,p.layers.set(2),e.add(l)}const T=f&&r.Silt_WATER_ON_CAMERA_EFFECT;!T||S||w?z=null:E&&(z=x),E=S&&T&&!w;const M=S&&T?1:ve(x,z,w);g=M>.01,g&&(h??(h=F(n,R,ce(n.fragmentShader))),R.strandFilm.value.set(M,+S))}return{prepare:U,begin:H,end:C,dispose:D,shots:de,get draining(){return g&&!E},get composite(){return g?h:null}}}export{ve as lensWater,pe as sediment,de as strandShots,he as strandWater};
