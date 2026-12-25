import{aV as fe,R as ie,q as ne,t as se,bX as le,V as R,a$ as he,w as ce,a6 as ue,a9 as de,a4 as pe,v as ye,a2 as X,a3 as ve,aW as me}from"./index-wv5RTnng.js";function $(e){const c=new Float32Array(32768);for(let t=0;t<c.length;t++)e=Math.imul(1664525,e)+1013904223>>>0,c[t]=e/4294967296;const n=(t,l,u,s)=>c[(t&s)+32*((l&s)+32*(u&s))],f=(t,l,u)=>t+(l-t)*u,i=t=>t*t*(3-2*t);return function(l,u,s,p){l*=p,u*=p,s*=p,p--;const d=l|0,a=u|0,h=s|0,m=i(l-d),v=i(u-a);function x(E,M){return f(n(d,E,M,p),n(d+1,E,M,p),m)}return f(f(x(a,h),x(a+1,h),v),f(x(a,h+1),x(a+1,h+1),v),i(s-h))}}function J(e){return e.wrapS=e.wrapT=e.wrapR=ie,e.minFilter=e.magFilter=ne,e.format=se,e.needsUpdate=!0,e}const A=e=>Math.round(Math.min(1,Math.max(0,e))*255);function Q(e,c){const n=new Uint8Array(e**3*4),f=$(c);for(let i=0;i<n.length;i+=4){const t=i/4,l=(t%e+.5)/e,u=((t/e|0)%e+.5)/e,s=((t/(e*e)|0)+.5)/e,p=f(l,u,s,4),d=f(l,u,s,8),a=f(l,u,s,16),h=f(l,u,s,32);n[i]=A(.54+1.55*(.53*p+.27*d+.14*a+.06*h-.5)),n[i+1]=A(.72*d+.28*a),n[i+2]=A(.73*a+.27*h),n[i+3]=A(h)}return J(new le(n,e,e,e))}function xe(){const e=new Uint8Array(16384),c=$(7301);for(let n=0;n<4096;n++)e[4*n+3]=A(c(n%64/64,(n>>6)/64,.125,32));return{base:Q(64,161),detail:Q(32,2019),curl:J(new fe(e,64,64))}}const k=`
uniform highp sampler3D hfBase,hfDetail;
uniform sampler2D hfCurl;
uniform vec3 hfEye,hfSun,hfBeam,hfFill,hfAir;
uniform vec4 hfLayer,hfTexture,hfLighting,hfVeil,hfFlags,hfMap;
uniform float hfStorm,hfTime,hfSteps;
float hfUnit(float x){return clamp(x,0.,1.);}
float hfRoot(float x){return intBitsToFloat((floatBitsToInt(x)>>1)+532487669);}
float hfLift(float x){float a=hfUnit(x);return a*(2.-a);}
float hfRemap(float x,float lo){return hfUnit((x-lo)/max(1.e-7,1.-lo));}
const float hfRadius=6360000.;
// Rationalised positive intersection for an observer below the cloud base.
float hfRange(float elevation,float altitude){
  float b=(hfRadius+hfEye.y)*elevation;
  float c=(altitude-hfEye.y)*(2.*hfRadius+altitude+hfEye.y);
  return c/(sqrt(b*b+c)+b);
}
vec4 hfPoint(vec3 p){
  float r=hfRadius+p.y;
  float q=dot(p.xz,p.xz);
  p.y+=q/(sqrt(q+r*r)+r);
  float h=hfUnit((p.y-hfLayer.x)/hfLayer.y);
  return vec4(p*hfTexture.w+h*vec3(30.,0.,-12.),h);
}
vec2 hfMass(vec4 cell,bool fine){
  vec3 p=cell.xyz;
  float h=cell.w;
  vec3 drift=vec3(1.,.1*hfStorm-.05,-.4)*(.0005*hfTime);
  vec4 n=textureLod(hfBase,p*hfTexture.x+10.*drift,0.);
  float body=hfRemap(n.r,dot(n.gba,vec3(.4,.4,.2))-1.);
  float cap=.5*(1.-h*h+smoothstep(0.,1.,1.15-1.43*h));
  float rim=.8+.2*hfRoot(hfUnit(2.5*h));
  body*=cap*rim*mix(1.,hfLift(3.*h),hfStorm);
  float patchNoise=textureLod(hfBase,p*vec3(.000085,-.00001,.000085)+drift+hfTexture.z,0.).r;
  float mask=hfUnit(((1.-patchNoise)/hfLayer.z-.2)*1.25);
  float height=hfLift(h*1.8)*(1.+2.*smoothstep(.8,1.8,h*1.8));
  float coarse=hfUnit(hfRemap(body,mask)*height);
  if(!fine||coarse<.000001)return vec2(coarse);
  p.xy+=textureLod(hfCurl,p.xy*.0001,0.).a*(100.-100.*h);
  vec3 small=textureLod(hfDetail,p*hfTexture.y+drift*140.,0.).rgb;
  float cut=dot(1.-small,vec3(.625,.25,.125))*hfFlags.w*(.21-.11*hfStorm);
  return vec2(coarse,hfRemap(coarse,cut));
}
`,ee=`
vec4 hfSpline(sampler2D tex,vec2 uv,float size){
  vec2 xy=uv*size-.5;
  vec2 f=fract(xy),t=1.-f;
  vec2 a=t*t*t/6.,d=f*f*f/6.;
  vec2 low=a+(4.-6.*f*f+3.*f*f*f)/6.;
  vec2 p=(floor(xy)+.5-a/low)/size;
  vec2 q=(floor(xy)+1.5+d/(1.-low))/size;
  vec4 x=mix(textureLod(tex,q,0.),textureLod(tex,vec2(p.x,q.y),0.),low.x);
  vec4 y=mix(textureLod(tex,vec2(q.x,p.y),0.),textureLod(tex,p,0.),low.x);
  return mix(x,y,low.y);
}
`,ge=`
float hfPhase(float g,float cosTheta){
  float d=1.+g*g-2.*g*cosTheta;
  return .07957747*(1.-g*g)/(d*sqrt(d));
}
vec3 hfScatter(vec3 p,float h,vec2 mass,float mu){
  float optical=0.,stride=28.;
  for(int j=0;j<5;j++){
    vec3 segment=stride*hfSun;
    optical+=stride*hfMass(hfPoint(p+.5*segment),j<3).y;
    p+=segment;
    stride*=1.5;
  }
  float forward=hfPhase(.7,mu);
  float direct=(forward+.02)*(1.-.8*hfStorm)*exp2(-optical*(.05+.15*h));
  float indirect=(.1+hfPhase(.2,mu))/(1.+.2*optical);
  float escape=mix(hfLighting.z,.005+pow(mass.y,hfLighting.w),smoothstep(0.,1.,3.333*h-.333));
  float key=(direct+indirect)*(1.+2.*forward)*escape*pow(max(h,.05),.75);
  return hfBeam*(36.*hfLighting.x*key)+hfFill*(.35*hfLighting.y*(1.-mass.x)*hfRoot(h));
}
vec4 hfBank(vec3 ray){
  float count=floor(hfSteps*(20.-8.*hfUnit(1.4*hfRoot(ray.y)-.4)));
  float entry=hfRange(ray.y,hfLayer.x);
  float stepM=(hfRange(ray.y,hfLayer.x+hfLayer.y)-entry)/count;
  float extinction=hfLayer.w*hfLayer.y/count;
  float mu=clamp(dot(ray,hfSun),-1.,1.);
  float through=1.,depth=0.,weight=0.;
  vec3 energy=vec3(0.);
  // A fixed sub-step per pixel breaks up terraces on low-angle rays.
  // No clock term here, so a stationary view doesn't sparkle.
  float jitter=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  float offset=mix(jitter,.5,smoothstep(.065,.3,ray.y));
  for(int i=0;i<int(count);i++){
    float dist=entry+(float(i)+offset)*stepM;
    vec3 pos=hfEye+dist*ray;
    vec4 cell=hfPoint(pos);
    vec2 rho=hfMass(cell,true);
    if(rho.y<.000001)continue;
    float next=through*exp2(-rho.y*extinction);
    energy+=(through-next)*hfScatter(pos,cell.w,rho,mu);
    depth+=through*dist;
    weight+=through;
    through=next;
    if(through<.0001)break;
  }
  if(through>=.9999)return vec4(0.);
  depth/=weight;
  float fade=hfFlags.y>.5?exp2(-.00008*depth):1.;
  float opacity=fade*(1.-through);
  return vec4(mix(hfAir*opacity,energy*fade,exp2(-.000055*depth)),opacity);
}
`,Se=`
float hfThin(vec2 p,bool lit){
  vec2 wind=vec2(-2.5,.5)*hfTime;
  p*=hfVeil.y;
  float warp=textureLod(hfCurl,(p-wind)*.00012,0.).a;
  for(float s=4.;s<37.;s*=3.){
    warp+=textureLod(hfCurl,s*.00012*(p-hfRoot(s)*wind),0.).a*pow(s,-1.3);
  }
  p+=50.*warp;
  mat2 turn=2.8*mat2(-.73736888,-.67549029,.67549029,-.73736888);
  mat2 transform=turn;
  float sum=hfSpline(hfCurl,.00012*(p-wind),64.).a,weight=1.;
  for(int i=1;i<=6;i++){
    if(lit&&i>3)break;
    float t=hfRoot(float(i));
    vec2 uv=.00012*(transform*(p-wind*t))*(1.+vec2(-.35,.05)*t);
    float w=pow(2.8,-.85*float(i));
    sum+=w*(lit?textureLod(hfCurl,uv,0.).a:hfSpline(hfCurl,uv,64.).a);
    weight+=w;
    transform*=turn;
  }
  float amount=hfUnit(sum/weight+hfVeil.z-1.)*exp(-warp);
  return amount*amount;
}
float hfMie(float g,float c){return hfPhase(g,c)*1.5*(1.+c*c)/(2.+g*g);}
vec4 hfCirrus(vec3 ray,float through){
  float distanceM=hfRange(ray.y,hfVeil.x);
  vec2 p=hfEye.xz+distanceM*ray.xz;
  float alpha=min(.9,40.*through*hfThin(p,false))*(1.-hfStorm*hfFlags.x);
  if(alpha<=.00001)return vec4(0.);
  float stride=150.*(1.-hfSun.z),extinction=0.;
  p+=.5*stride*hfSun.xy;
  for(int i=0;i<4;i++){
    extinction+=stride*hfThin(p,true);
    p+=stride*hfSun.xy;
    stride*=1.5;
  }
  float c=hfUnit(.5+.5*dot(ray,hfSun));
  float g=.8*exp2(-alpha*(.5+5.*hfSun.y));
  float light=hfMie(g,.5+.5*c)*(1.+.4*hfMie(.9,c))/(1.+extinction);
  vec3 col=6.*light*hfBeam+.2*exp2(-alpha*.15)*hfFill;
  alpha*=exp2(-.00004*(distanceM+2000.));
  return vec4(alpha*mix(hfAir,col,exp2(-.000055*distanceM)),alpha);
}
vec4 hfClouds(vec3 d){
  if(d.y<0.)return vec4(0.);
  vec4 low=hfFlags.x>.5?hfBank(d):vec4(0.);
  vec4 high=hfVeil.w>.5?hfCirrus(d,1.-low.a):vec4(0.);
  return low*(1.-high.a)+high;
}
`,te=k+ee+ge+Se,we=te+`
void main(){
  vec2 pixel=gl_FragCoord.xy/hfMap.x;
  vec2 uv=2.*fract(pixel)-1.;
  float s=pixel.y<1.?1.:-1.;
  vec3 ray=pixel.x<1.?vec3(s,uv):pixel.x<2.?vec3(uv.x,s,uv.y):vec3(uv,s);
  gl_FragColor=hfClouds(normalize(ray));
}
`,Le=k+`
void main(){
  vec2 origin=hfEye.xz+hfMap.z*(gl_FragCoord.xy/hfMap.y-.5);
  vec3 sun=hfSun/max(.001,hfSun.y);
  vec3 quarter=vec3(origin.x,0.,origin.y)+sun*(hfLayer.x+hfLayer.y*.25);
  float a=hfMass(vec4(quarter,.25),false).x;
  float b=hfMass(vec4(quarter+sun*hfLayer.y*.25,.5),false).x;
  gl_FragColor=vec4(exp2(-20.*max(a,b)));
}
`,be=k+ee+`
uniform sampler2D hfAtlas,hfShadow;
vec4 hfClouds(vec3 d){
  if(d.y<0.)return vec4(0.);
  vec3 a=abs(d);
  bool x=a.x>=max(a.y,a.z),y=a.y>=a.z;
  float axis=x?d.x:y?d.y:d.z;
  vec2 face=vec2(x?0.:y?1.:2.,axis<0.?1.:0.);
  vec2 uv=.5+.5*(x?d.yz:y?d.xz:d.xy)/abs(axis);
  float inset=.5/hfMap.x;
  return textureLod(hfAtlas,(face+clamp(uv,inset,1.-inset))/vec2(3.,2.),0.);
}
float hfVisibility(vec3 pos){
  if(hfMap.y<1.)return 1.;
  vec2 uv=.5+(pos.xz-hfEye.xz-hfSun.xz*((pos.y+9.)/max(.001,hfSun.y)))/hfMap.z;
  vec2 fade=clamp(5.9-12.*abs(uv-.5),0.,1.);
  float weight=fade.x*fade.y;
  if(hfFlags.z>.5){
    float dusk=smoothstep(.06,.18,abs(hfSun.y));
    weight*=dusk*dusk;
  }
  float beam=mix(1.-hfStorm,hfSpline(hfShadow,uv,hfMap.y).r,weight);
  return mix(beam,1.,hfStorm*(1.-hfMap.w));
}
`;function Ce(e,c){const n=e.indexOf("vec3 coastSky(vec3 d){"),f=e.indexOf("}",n),t=e.slice(0,n)+(c?be:te)+`
    uniform float hfGround;
    vec3 coastSky(vec3 d){
      vec3 background=skyColor(d);
      float edge=1.-smoothstep(-.05,.115,d.y);
      vec3 bounce=mix(hfFill*.1,hfBeam*.008,.6*hfStorm);
      background+=hfGround*edge*(bounce+hfAir*.08)*exp2(-.05/max(.05,abs(d.y)));
      vec4 front=hfClouds(d);
      return front.rgb+(1.-front.a)*background;
    }
  `+e.slice(f+1);return c?t.replace("max(.012,R.y)","R.y").replace("if(uCloudStudy>.5)body*=1.-.32*deckShadow(vWorld);","float visibility=hfVisibility(vWorld); body*=mix(.47,1.,visibility);").replace("col+=uSunCol*highlight","col+=uSunCol*visibility*highlight"):t}function Te(e,c){const n=xe(),f={},i=(o,S)=>(f["hf"+o]={value:S},S);for(const o of["Time","Storm","Steps","Atlas","Shadow"])i(o,null);const t=i("Eye",new R),l=i("Sun",new R),u=i("Beam",new R),s=i("Fill",new R),p=i("Air",new R),d=o=>i(o,new de),a=d("Layer"),h=d("Texture"),m=d("Lighting"),v=d("Veil"),x=d("Flags"),E=d("Map");i("Base",n.base),i("Detail",n.detail),i("Curl",n.curl);const M=c.map(o=>{const S=!!o.uniforms.uWT,w=o.fragmentShader,D=o.uniforms.uCloudStudy;return o.fragmentShader=Ce(w,S),Object.assign(o.uniforms,f,{hfGround:{value:0},uCloudStudy:{value:1}}),o.needsUpdate=!0,()=>{for(const r of Object.keys(f))delete o.uniforms[r];delete o.uniforms.hfGround,o.uniforms.uCloudStudy=D,o.fragmentShader=w,o.needsUpdate=!0}}),L=c.find(o=>!o.uniforms.uWT).uniforms,G=new he,V=new ce(2,2);function P(o){const S=new pe({uniforms:f,depthTest:!1,depthWrite:!1,fragmentShader:o,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}"}),w=new ye(V,S);return w.frustumCulled=!1,w}const H=P(we),W=P(Le),U=new ue;let b,y,q,j,Y;function ae(o,S,w,D){const r=g=>D["Headland_"+g],F=r("wet"),K=r("VOLUMETRIC_CLOUDS"),oe=r("PLANAR_CLOUDS"),z=S*r("CLOUD_SPEED")+10*r("FTC_OFFSET");e.getDrawingBufferSize(U);const Z=Math.max(1,Math.floor(.45*U.y)),O=Math.min(Z,Math.max(1,Math.floor(U.x/3.3)),r("SKY_IMAGE_RESOLUTION")),C=K&&r("CLOUD_SHADOW")?Math.min(Z,r("CLOUD_SHADOWTEX_SIZE")):0,_=o.position;if(D===q&&z===j&&w===Y&&E.x===O&&E.y===C&&_.x===t.x&&_.z===t.z&&_.y+9===t.y)return;t.set(_.x,_.y+9,_.z);const I=L.uSunDir.value.y>=0;l.copy(I?L.uSunDir.value:L.uMoonDir.value).normalize(),l.y=Math.abs(l.y);const B=(g,N)=>g.set(N.r,N.g,N.b);B(u,I?L.uBcWarm.value:L.uBcLit.value).multiplyScalar(I?.65:.26),B(s,L.uBcShade.value).multiplyScalar(3.25),B(p,L.uHorizon.value);const T=g=>(1-F)*r("CLOUD_CLEAR_"+g)+F*r("CLOUD_RAIN_"+g);f.hfTime.value=z,f.hfStorm.value=F,f.hfSteps.value=r("CLOUD_QUALITY"),a.set(T("ALTITUDE"),T("THICKNESS"),T("COVERY"),T("DENSITY")),h.set(r("CLOUD_BASE_NOISE_SCALE"),r("CLOUD_DETAILED_NOISE_SCALE"),r("CLOUD_COVERAGE_NOISE_OFFSET"),T("SCALE")),m.set(T("SUNLIGHTING"),T("SKYLIGHTING"),r("CLOUD_BOTTOM_BRIGHTNESS"),r("CLOUD_OUTSCATTER_FACTOR")),x.set(+K,+r("CLOUD_FADE"),+r("CLOUD_SHADOW_FADE"),r("CLOUD_DETAILED_NOISE_STRENGTH")),v.set(r("PC_ALTITUDE"),r("PC_NOISE_SCALE"),r("PC_COVERAGE"),+oe),E.set(O,C,r("CLOUD_SHADOW_RANGE"),r("RAIN_SHADOW"));for(const g of c)g.uniforms.hfGround.value=+r(g.uniforms.uWT?"ATMO_REFLECTION_HORIZON":"ATMO_HORIZON");b??(b=new X(3*O,2*O,{type:ve,depthBuffer:!1})),b.setSize(3*O,2*O),C?(y??(y=new X(C,C,{format:me,depthBuffer:!1})),y.setSize(C,C)):y&&(y.dispose(),y=null);const re=e.getRenderTarget();try{e.setRenderTarget(b),e.render(H,G),y&&(e.setRenderTarget(y),e.render(W,G))}finally{e.setRenderTarget(re)}f.hfAtlas.value=b.texture,f.hfShadow.value=(y==null?void 0:y.texture)??null,q=D,j=z,Y=w}return{prepare:ae,dispose(){M.forEach(o=>o()),Object.values(n).forEach(o=>o.dispose()),V.dispose(),H.material.dispose(),W.material.dispose(),b==null||b.dispose(),y==null||y.dispose()}}}function Oe(e,c,n){const f=e.getObjectByName("skyDome"),i=new Set,t=[],l=[];e.traverse(a=>{var h,m,v;(m=(h=a.material)==null?void 0:h.uniforms)!=null&&m.uBcLit&&i.add(a.material),(v=a.material)!=null&&v.transparent&&a.material.alphaMap&&a.position.x===0&&(a.position.z===-52||a.position.z===-120)&&t.push(a)});function u(){for(const a of l)a.visible=!0;l.length=0}let s;function p(){s==null||s.dispose(),s=null}function d(a,h){if(!s||!f)return a.render(h);const m=f.visible;try{f.visible=!1,a.render(h)}finally{f.visible=m}}return{dispose:p,reflect:d,end:u,prepare(a,h,m){if(a.userData.harbourExterior)for(const x of t)x.visible&&(l.push(x),x.visible=!1);const v=n.current;if(!v.enabled||!v.headlandActive)return p();s??(s=Te(c,[...i])),s.prepare(a,h,m,v)}}}export{Oe as headland};
