import{$ as w,av as L,H as E,as as F,at as D,au as S}from"./index-B_hssQgy.js";import{l as T}from"./sceneHours-BmMCDglZ.js";import{f as y}from"./recessShader-L98RuaNu.js";import{q as N}from"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const O=`
vec3 traceRed(vec3 base,vec3 displaced,float rim,vec4 state){
  vec3 weights=vec3(.21,.72,.07);
  vec3 scarlet=vec3(dot(weights,displaced),0.,0.);
  if(state.x==0.)return .35*scarlet;
  vec3 faded=mix(vec3(dot(base,weights)),scarlet.r*vec3(1.,.3,.3),rim);
  vec3 c=mix(base,faded,state.x<=1.?1.:state.x<=3.?rim:0.);
  return mix(mix(c,scarlet,rim*sqrt(min(state.y,1.))),scarlet,sqrt(state.z));
}
float traceScale(float rim,float noise,float t,vec4 state){
  float beat=.5+.5*sin(15.*t);
  float weak=state.x<=3.?noise*(.1+.2*beat*beat):0.;
  return rim*(state.x==0.?.7+.3*noise:mix(weak,.5+noise,state.z)*state.w);
}
`,M=O+`
uniform sampler2D previous;
uniform float trail,feedback;
void main(){
  vec2 uv=gl_FragCoord.xy/pixels;
  vec4 src=texture2D(frameLit,uv);
  float rim=min(1.,length(uv-.5)*sqrt(2.));
  float pinch=traceScale(rim,grainAO(gl_FragCoord.xy),phase,settings);
  vec2 q=mix(uv,vec2(.5),pinch);
  vec3 c=traceRed(src.rgb,texture2D(frameLit,q).rgb,rim,settings);
  if(trail>0.)c=mix(c,traceRed(texture2D(previous,uv).rgb,texture2D(previous,q).rgb,rim,settings),trail);
  gl_FragColor=vec4(mix(src.rgb,c,feedback),src.a);
}
`,I=`
vec3 coldLight(vec3 c){
  return .5*(c+vec3(.7771,1.0038,1.619)*dot(c,vec3(.2125,.7154,.0721)));
}
float visionGain(float light,float sight,float dark){
  float curve=.4+.6*clamp(2.-light,0.,1.);
  return pow(light,-.25*sight*curve)*(1.-min(.9,dark*2.));
}
float shutterFog(float d,float reach,float dark,float blind){
  float a=dark*smoothstep(5.,mix(reach,15.,dark),d);
  float b=blind*smoothstep(1.5,mix(reach,4.5,blind),d);
  return (1.-a)*(1.-b);
}
`,k=`
uniform sampler2D frameLit;
void main(){
  float logSum=0.;
  for(int i=0;i<64;i++){
    vec2 uv=(vec2(i%8,i/8)+.5)/8.;
    vec3 c=texture2D(frameLit,uv).rgb;
    logSum+=log(max(.005,dot(c,vec3(.2125,.7154,.0721))));
  }
  gl_FragColor=vec4(exp(logSum/64.),0.,0.,1.);
}
`,C=N+I+`
uniform sampler2D meter;
uniform float blind,shadow;
uniform bool cold;
void main(){
  vec2 uv=gl_FragCoord.xy/pixels;
  vec4 src=texture2D(frameLit,uv);
  vec4 g=geometryAO(uv);
  vec3 ray=mat3(worldFromEye)*viewAO(uv,axialAO(uv));
  vec3 eye=worldFromEye[3].xyz;
  vec3 n=mat3(worldFromEye)*(2.*g.xyz-1.);
  float d=length(ray);
  vec3 c=src.rgb;
  vec3 moon=settings.x*vec3(.8886,1.0019,1.3095);
  if(cold)moon=coldLight(moon);
  if(g.a>1./planes.y){
    vec3 p=eye+ray;
    float lit=aperture(p)*satAO(dot(n,normalize(axis)));
    float bounce=.045+.045*max(n.y,0.);
    vec3 paper=sqrt(clamp(c,.018,1.));
    c+=paper*(moon*(lit+bounce)+shadow*vec3(.86,.94,1.19)*(.8+.3*n.y));
  }
  float beam=0.;
  if(settings.x>0.)for(int i=0;i<32;i++){
    beam+=aperture(eye+normalize(ray)*min(d,14.)*(float(i)+.5)/32.);
  }
  c+=moon*beam*min(d,14.)*.001;
  vec2 h=vec2(4.)/pixels;
  vec3 halo=texture2D(frameLit,uv+h).rgb+texture2D(frameLit,uv-h).rgb
           +texture2D(frameLit,uv+vec2(h.x,-h.y)).rgb+texture2D(frameLit,uv+vec2(-h.x,h.y)).rgb;
  c+=max(halo*.25-.25,vec3(0.))*.15*max(0.,1.-settings.z-blind);
  float gain=visionGain(texelFetch(meter,ivec2(0),0).r,settings.y,settings.w);
  gl_FragColor=vec4(c*gain*shutterFog(d,planes.y,settings.z,blind),src.a);
}
`,H=a=>y+(a==="BL"?M:C);function z(a){return a==="BL"?{position:[-.21,1.34,1.03],target:[-.17,1.52,-2.22],fov:61}:{position:[-1.45,1.4,-7.42],target:[-3.75,4.34,-11.5],fov:61}}function G(){let a,c;return(l,o,u)=>{if((l==null?void 0:l.phase)!=="miss"||u)return c=null,0;(c==null||a!==l.attempts||o<c)&&(a=l.attempts,c=o);const e=o-c;return e>=1.6?0:Math.sin(Math.PI*e/1.6)**2}}const _=()=>new F(1,1,{type:D,depthBuffer:!1});function B(a,c){let l=_(),o=c?_():null,u=!1;const e=c?null:_(),r={frameLit:{value:null},frameND:{value:a.rtND.texture},previous:{value:null},meter:{value:e==null?void 0:e.texture},feedback:{value:0},phase:{value:0},trail:{value:0},worldFromEye:{value:new E},lens:{value:new L},settings:{value:new L},planes:{value:new w},pixels:{value:new w},cold:{value:!1},blind:{value:0},shadow:{value:0}},s=t=>new S({uniforms:r,fragmentShader:t,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",toneMapped:!1,depthTest:!1,depthWrite:!1}),v=s(H(c?"BL":"ITT")),m=c?null:s(k);return{set(t,f,i,n,p,g){if(c){const x=i?t.Afterimage_hearts:2,d=t.Afterimage_DAMAGE_TAKEN_EFFECT?i?t.Afterimage_impact:.19*n:0,h=(i?t.Afterimage_critical:(g==null?void 0:g.attempts)>0)?d:0;r.settings.value.set(t.Afterimage_LOW_HEALTH_EFFECT?x:10,d,h,t.Afterimage_MOTION_AMOUNT),r.feedback.value=i?1:n,r.phase.value=i?1.25:p,r.trail.value=i||!u?0:.8*Math.sqrt(h),u=!i&&n>0}else{const x=T(f.profile,f.current.minute).night,d=t.Afterimage_NIGHT_BRIGHTNESS*600*x,b=t.Afterimage_DISABLE_BLINDNESS_DARKNESS,h=t.Afterimage_DISABLE_NIGHTVISION?0:i?t.Afterimage_vision:.7*n,A=b?0:i?t.Afterimage_dark:.3*n;r.settings.value.set(d/(1+d*.5),h,A,A),r.cold.value=t.Afterimage_COLD_MOONLIGHT,r.shadow.value=t.Afterimage_NOLIGHT_BRIGHTNESS*520,r.blind.value=b?0:i?t.Afterimage_blind:.92*n}},select(t,f,i){const n=f.projectionMatrix.elements;return r.lens.value.set(n[0],n[5],n[8],n[9]),r.worldFromEye.value.copy(f.matrixWorld),r.planes.value.set(f.near,f.far),r.pixels.value.set(a.w,a.h),o&&((o.width!==a.w||o.height!==a.h)&&(r.trail.value=0),r.previous.value=o.texture),l.setSize(a.w,a.h),i.call(a,t,l),r.frameLit.value=l.texture,o&&([l,o]=[o,l]),m&&i.call(a,m,e),v},dispose(){l.dispose(),o==null||o.dispose(),e==null||e.dispose(),v.dispose(),m==null||m.dispose()}}}function oe(a,c){const l=c==="BL",o=G(),u=typeof matchMedia=="function"&&matchMedia("(prefers-reduced-motion: reduce)");let e;function r(){e==null||e.dispose(),e=null}return{shot:z(c),get active(){return!!e},prepare(s,v,m,t,f){const i=m.moonPuzzle,n=s.enabled&&s.afterimageActive&&a.params.enabled,p=o(i,t,!n||f||u.matches),g=m.studying&&!i;if(!n||l&&(!g&&!p||!s.Afterimage_DAMAGE_TAKEN_EFFECT&&!s.Afterimage_LOW_HEALTH_EFFECT))return r();e??(e=B(a,l)),e.set(s,v,g,p,t,i)},select(s,v,m){return(e==null?void 0:e.select(s,v,m))??s},dispose:r}}export{oe as afterimage,z as afterimageView,G as missedSeal};
