import{V as A,a8 as z,a6 as k,a9 as w,a2 as X,a3 as Z,a4 as V,aF as D,a_ as W,L as J}from"./index-wv5RTnng.js";import{l as K}from"./sceneHours-BmMCDglZ.js";const Y=`
uniform sampler2D shot,reading;
uniform float sequence;
uniform bool fresh;
void main(){
  vec2 prior=texelFetch(reading,ivec2(0),0).rg;
  #ifdef RESPONSE_BL
    vec2 logs=vec2(0.);
    for(int i=0;i<50;i++){
      vec2 r=fract(vec2(.754877666,.569840296)*(sequence*50.+float(i)+1.)+.5);
      vec3 c=max(textureLod(shot,.15+.7*r,4.).rgb,vec3(0.));
      logs+=log(max(vec2(1.e-8),vec2(dot(c,vec3(.299,.587,.114)),min(.08,dot(c,vec3(.07,.22,.71))))));
    }
    vec2 measured=exp(logs*.02);
    vec2 smoothed=fresh?measured:mix(measured,prior,vec2(.95,.985));
    gl_FragColor=vec4(clamp(smoothed,.00003051757,65000.),0.,1.);
  #else
    float level=log2(.4*float(textureSize(shot,0).x));
    float power=sqrt(clamp(length(textureLod(shot,vec2(.5),level).rgb),.0001,10.));
    gl_FragColor=vec4(fresh?power:mix(prior.x,power,.016),0.,0.,1.);
  #endif
}`,Q=`
uniform sampler2D shot,reading,sceneDepth;
uniform mat4 previousClip;
uniform vec4 lens;
uniform vec2 planes;
uniform vec4 tint;
uniform vec4 air; // sun elevation, daylight, sky at eye, rain
uniform vec4 response; // rods, threshold, exposure, fixed gain
uniform vec2 divisions;
uniform float gain,clockSec;
uniform bool moving,adapt,taa,low,colourLoss;
float maxChannel(vec3 c){return max(c.x,max(c.y,c.z));}
float distanceZ(vec2 uv){
  return min(planes.y,1./max(1.e-6,texture(sceneDepth,uv).a));
}
bool foreground(float z){
  return planes.y*(z-planes.x)<.56*z*(planes.y-planes.x);
}
float ordered(int levels){
  ivec2 p=ivec2(gl_FragCoord.xy);
  float w=.25,sum=0.;
  for(int i=0;i<levels;i++){
    sum+=w*float((2*(p.x&1)+3*(p.y&1))&3);
    w*=.25;
    p=p/2;
  }
  return sum;
}
vec3 slope(vec2 uv){return vec3((uv*2.-1.+lens.zw)/lens.xy,-1.);}
float bloomHaze(vec2 uv,float z){
  float f=1.-exp(-.02*z*length(slope(uv))*8.);
  float dusk=(8.*air.w*air.w+3.*(1.-air.y))*air.z;
  return 1.+dusk*f*f*f*f;
}
vec3 panSample(vec2 uv,float z,vec3 original){
  if(!moving||gain==0.||foreground(z))return original;
  vec4 back=previousClip*vec4(slope(uv)*z,1.);
  if(back.w<=.00001)return original;
  vec2 velocity=uv-(back.xy/back.w*.5+.5);
  vec2 size=vec2(textureSize(shot,0));
  if(length(velocity*size)<.001)return original;
  vec2 inset=2./size;
  vec3 sum=vec3(0.);
  float weight=0.;
  #if defined(RESPONSE_PH)
    // Photon integrates forward from the current texel, no tap jitter.
    for(int i=0;i<20;i++){
      vec2 tap=uv+float(i)*velocity*(gain/40.);
      if(any(lessThan(tap,vec2(0.)))||any(greaterThanEqual(tap,vec2(1.)))||foreground(distanceZ(tap)))continue;
      sum+=texelFetch(shot,ivec2(tap*size),0).rgb;
      weight++;
    }
  #else
    int count=5;
    float stepSize=.02,phase=1.5;
    float noise=ordered(6);
    #ifdef RESPONSE_BL
      count=4;
      stepSize=.05;
      phase=1.;
      noise=fract(52.9829189*fract(dot(vec2(.06711056,.00583715),gl_FragCoord.xy)));
    #else
      velocity*=2.;
      #if defined(RESPONSE_CU) || defined(RESPONSE_CR)
        count=low?3:9;
        stepSize=low?.06:.02;
        phase=.5*float(count)-1.;
      #elif defined(RESPONSE_SOL)
        noise=ordered(3);
        if(taa)noise=fract(noise*clockSec*16.);
        stepSize=.025;
      #elif defined(RESPONSE_BSL)
        noise=ordered(3);
      #endif
    #endif
    vec2 stride=velocity*(stepSize*gain/(1.+length(velocity)));
    for(int i=0;i<count;i++){
      vec2 tap=clamp(uv+stride*(float(i)-phase-noise),inset,1.-inset);
      float sampleZ=distanceZ(tap);
      #if defined(RESPONSE_BSL) || defined(RESPONSE_SOL) || defined(RESPONSE_LUX)
        if(foreground(sampleZ))continue;
      #endif
      vec3 c=textureLod(shot,tap,0.).rgb;
      #if defined(RESPONSE_CU) || defined(RESPONSE_CR)
        if(!low)c*=bloomHaze(uv,z)/bloomHaze(tap,sampleZ);
      #endif
      sum+=c;
      weight++;
    }
  #endif
  return weight>0.?sum/weight:original;
}
float guide(float p){
  float theta=6.283185307*p*divisions.x;
  float mainEdge=.9995*(1.-.00005*divisions.x);
  float minorEdge=.9998*(1.-.00075*divisions.y);
  return .3*smoothstep(mainEdge,1.,cos(theta))+.1*smoothstep(minorEdge,1.,cos(theta*divisions.y));
}
vec3 photonRods(vec3 c,float sky,float lamps){
  float a=.05*response.x*(1.-sky*smoothstep(-.12,-.06,air.x))*(1.-lamps);
  a*=.3+.7*pow(max(sky,air.z),3.);
  if(a<1.e-7)return c;
  // Linear Rec.709 scene to XYZ and wide-gamut rod response. The final
  // tint is already in the working space of the host.
  mat3 xyzFrom709=mat3(.412391,.212639,.019331,.357584,.715169,.119195,.180481,.072192,.950532);
  mat3 wideFrom709=mat3(.627404,.069097,.016391,.329283,.91954,.088013,.043313,.011362,.895595);
  vec3 xyz=xyzFrom709*c;
  float scale=1.33*(1.+(xyz.y+xyz.z)/max(xyz.x,1.e-7))-1.68;
  float rod=max(0.,dot(wideFrom709*vec3(.0000715,.481,.328),wideFrom709*c)*scale);
  return mix(c,rod*vec3(.5,.7,1.),exp2(-rod/a));
}
vec3 darkResponse(vec3 c,vec2 uv,float z){
  #if defined(RESPONSE_PH) || defined(RESPONSE_LUX)
    float lamps=smoothstep(.035,.65,maxChannel(c));
    float sky=z>=planes.y?1.:air.z;
  #endif
  #if defined(RESPONSE_PH)
    c=photonRods(c,sky,lamps);
  #elif defined(RESPONSE_ITT)
    float lum=dot(c,vec3(.2126,.7152,.0722));
    float amount=clamp((1.-lum/(1024.*response.y))*response.x,0.,1.);
    c=mix(c,lum*vec3(.7777,1.0004,1.619),amount);
  #elif defined(RESPONSE_LUX)
    if(colourLoss&&z<planes.y){
      float day=clamp(7.2*air.x,0.,1.);
      float amount=sqrt(sky)*day*(2.-day)*(1.-.4*air.w)+smoothstep(0.,1.,lamps);
      float keep=clamp(amount,.35*response.x,1.);
      vec3 moon=vec3(88.,220.,255.)*(.3/255.);
      vec3 rain=vec3(176.,224.,255.)*(.5/255.);
      vec3 dye=mix(rain*rain,moon*moon,(1.-air.y)*(1.-air.w));
      dye=10.*mix(vec3(.1),dye,sqrt(sky))*(1.-keep);
      c=mix(dot(c,vec3(.2125,.7154,.0721))*dye,c,keep);
    }
    if(adapt)c/=2.2*clamp(texelFetch(reading,ivec2(0),0).r,.2,10.)+.125;
  #elif defined(RESPONSE_BL)
    float exposure=response.w;
    float rod=clamp(log(1.+2.*exposure)-.1,0.,2.);
    if(adapt){
      vec2 meter=texelFetch(reading,ivec2(0),0).rg;
      exposure=.1116*response.z/log2(meter.x*2.5+1.045);
      rod=max(0.,.012/log2(meter.y+1.002)-.1)*1.2;
    }
    float weight=clamp(rod/(1.+rod)*response.x,0.,1.);
    if(adapt)weight*=min(1.,exposure*exposure);
    c*=exposure;
    float lum=dot(c,vec3(.15,.3,.55));
    float strength=200.*dot(c,vec3(.85,.7,.45));
    c=mix(c,tint.rgb*tint.a*lum,weight*2.5/(2.5+strength));
  #endif
  return c;
}
void main(){
  ivec2 pixel=ivec2(gl_FragCoord.xy);
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(shot,0));
  vec4 src=texelFetch(shot,pixel,0);
  #ifdef RESPONSE_EP
    src.rgb+=max(guide(uv.x),guide(uv.y));
  #else
    float z=distanceZ(uv);
    src.rgb=darkResponse(max(vec3(0.),panSample(uv,z,src.rgb)),uv,z);
    #ifdef RESPONSE_BL
      if(divisions.x>0.){
        vec2 diff=min(abs(uv-.33),abs(uv-.66))*vec2(textureSize(shot,0));
        if(min(diff.x,diff.y)<.001*float(textureSize(shot,0).y))src.rgb=vec3(1.);
      }
    #endif
  #endif
  gl_FragColor=src;
}`;function $(i,e,r,f,s){if(!e.enabled||!e.shutterActive)return null;const u=e.Shutter_GRID_CONDITION,c=i==="BL"?+(!r&&e.Shutter_CAMERA_GRIDLINES):i==="EP"&&!r&&e.Shutter_MAIN_GRID_INTERVAL>1&&(u===0||u===1&&f||u===2&&s)?e.Shutter_MAIN_GRID_INTERVAL:0,d=e.Shutter_MOTION_BLUR_EFFECT===1?e.Shutter_MOTION_BLURRING_STRENGTH:e.Shutter_MOTION_BLUR?e.Shutter_MOTION_BLUR_STRENGTH??e.Shutter_MOTION_BLUR_INTENSITY:0,l=i==="BL"?e.Shutter_Purkinje_strength:i==="LUX"&&e.Shutter_DESATURATION?e.Shutter_DESATURATION_FACTOR:e.Shutter_PURKINJE_SHIFT?e.Shutter_PURKINJE_SHIFT_INTENSITY:e.Shutter_PURKINJE_EFFECT?e.Shutter_PURKINJE_EFFECT_STRENGTH:0,p=!!e.Shutter_AUTO_EXPOSURE;return!c&&!d&&!p&&!l&&i!=="BL"&&!e.Shutter_DESATURATION?null:{grid:c,blur:d,rods:l,auto:p}}function ee(i,e){const r=()=>new X(1,1,{type:Z,depthBuffer:!1}),f=r(),s=new A,u=new A,c=new D,d=new D,l=new z,p=new z,_=Object.fromEntries(Object.entries({shot:null,reading:null,sceneDepth:i.rtND.texture,previousClip:new z,lens:new w,planes:new k,tint:new w,air:new w,response:new w,divisions:new k,clockSec:0,gain:0,moving:!1,adapt:!1,taa:!1,low:!1,colourLoss:!1,sequence:0,fresh:!0}).map(([a,o])=>[a,{value:o}])),S=a=>new V({defines:{["RESPONSE_"+e]:1},uniforms:_,fragmentShader:a,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",depthWrite:!1,depthTest:!1,toneMapped:!1}),T=S(Q),t=_;let x,h,m,E,O,P=!1,R=0,L,I,N,g;function F(){if(x){for(const a of[x,m,E,...h])a.dispose();x=h=m=E=t.reading.value=null,R=0}}function B(a,o,n,v){x||(x=S(Y),h=[r(),r()],m=r(),m.texture.generateMipmaps=!0,m.texture.minFilter=J,E=S("uniform sampler2D shot;void main(){gl_FragColor=texelFetch(shot,ivec2(gl_FragCoord.xy),0);}")),m.setSize(o,n),v.call(i,E,m),t.shot.value=m.texture,t.fresh.value=N||g||R===0,t.sequence.value=g?0:R%2e3,t.reading.value=h[0].texture,v.call(i,x,h[1]),h.reverse(),t.reading.value=h[0].texture,t.shot.value=a,R++}function H(a,o,n,v,C,G){n.updateMatrixWorld();const M=n.projectionMatrix,y=M.elements;p.multiplyMatrices(M,n.matrixWorldInverse),s.setFromMatrixPosition(n.matrixWorld),c.setFromRotationMatrix(n.matrixWorld),g=C;const b=i.w+"x"+i.h;N=!P||I!==g||L!==b||O!==n.fov||s.distanceToSquared(u)>4||Math.abs(c.dot(d))<.94,t.moving.value=!N&&!g&&!p.equals(l),t.previousClip.value.multiplyMatrices(l,n.matrixWorld),l.copy(p),d.copy(c),u.copy(s),O=n.fov,L=b,I=g,P=!0,t.lens.value.set(y[0],y[5],y[8],y[9]),t.planes.value.set(n.near,n.far),t.divisions.value.set(a.grid,o.Shutter_SUB_GRID_INTERVAL??1),t.gain.value=a.blur,t.adapt.value=a.auto,t.colourLoss.value=!!o.Shutter_DESATURATION,t.response.value.set(a.rods,o.Shutter_PURKINJE_EFFECT_THRESHOLD??1,o.Shutter_EXPOSURE_MULTIPLIER??1,o.Shutter_Manual_exposure_value??1),e==="BL"&&t.tint.value.set(o.Shutter_Purkinje_R,o.Shutter_Purkinje_G,o.Shutter_Purkinje_B,o.Shutter_Purkinje_Multiplier);const j=K(v.profile,v.current.minute),U=Math.sin(j.elevation*Math.PI/180),q={CU:.52,CR:.68,PH:.48,LUX:.32}[e]??1;t.air.value.set(U,Math.min(1,Math.max(0,.5+10*U)),q,o.Shutter_rain??0),t.low.value=o.Shutter_short===!0||W(o,e)===0,t.clockSec.value=C?1.25:G,t.taa.value=!!(o.resolveActive&&o.Resolve_TAA),a.auto||F()}return{update:H,apply(a,o){const{width:n,height:v}=a.image;return t.shot.value=a,t.adapt.value&&B(a,n,v,o),f.setSize(n,v),o.call(i,T,f),f.texture},dispose(){F(),T.dispose(),f.dispose()}}}function re(i,e){let r;function f(){r==null||r.dispose(),r=null}return{get active(){return!!r},get needsDepth(){return!!r&&e!=="EP"&&e!=="ITT"},prepare(s,u,c,d,l,p,_){const S=i.params.enabled&&$(e,s,d,l,u.userData.scope);if(!S){f();return}r??(r=ee(i,e)),r.update(S,s,u,c,p,_)},finish(s,u,c,d){const l=s.tComp.value;try{return s.tComp.value=r.apply(l,c),d()}finally{s.tComp.value=l}},dispose:f}}export{re as cameraResponse,$ as shutterState};
