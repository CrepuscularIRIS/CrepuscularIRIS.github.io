import{a0 as U,B as X,n as B,v as O,w as C,V as G,a5 as V,aU as H,R as q,L as W,q as Y,cv as K}from"./index-CVQZXZsH.js";import{l as Q}from"./sceneHours-BmMCDglZ.js";import{t as J,a as Z}from"./intaglioTread-P5z_KgMG.js";const R=512,k=a=>Math.max(0,Math.min(a,1)),x=a=>Math.round(255*k(a)),D=a=>a-Math.floor(a),y=(a,e)=>Math.abs(D(a*e+.5)-.5)/e,f=(a,e)=>k(.5+(e-Math.abs(a))*R),z=2*Math.PI;function $(a,e){const t=Math.hypot(a,e),r=Math.atan2(e,a)/z,n=y(r,12)*24,s=t+.22*n,p=Math.max(f(t-.46,.004),f(t-.434,.002),f(t-.122,.006),f(t-.103,.002),f(s-.394,.004)),h=t>.409&&t<.452?f(y(r,60),7e-4):0,c=t<.081?1:f(Math.hypot(y(r+1/24,12)*2.25,t-.35),.013),o=s<.39&&t>.124,i=o?D(r*12)>.5?.39:.86:.04,l=Math.max(i,p,h),d=.842+.102*l+.031*Math.cos(n*Math.PI)*Number(o)+.102*c;return[.018+l*.64,.033+l*.324+c*.28,.058+l*.085+c*.38,d,.64+.24*l,.02+.98*l,.15*c,.8*c]}function ee(a,e){const t=Math.floor(4*e);let r=0,n=0,s=0;for(let d=t-2;d<=t;d++){const u=y(a+d*.25,2),m=e-.25*d;if(s=Math.hypot(u,m),s<=.33){n=d,r=u;break}}const p=y(s-.025,18),h=f(p,.0055),c=.55+.45*Math.cos((s-.025)*z*18),o=D(.5*n+.25)<.5,i=Math.max(h,f(s-.326,.005)),l=f(Math.hypot(r,s-.24),.014);return[(o?.27:.015)+.36*i+.19*l,(o?.038:.105)+.21*i+.05*c,(o?.014:.21)+.076*i,.42+.19*c+.12*i+.12*l,.47+.32*c,.04+.88*i,.7*l,.48*i]}function te(a,e){const t=Math.abs(a),r=Math.abs(e),n=t>.329,s=y(e+t*.58,7),p=n?f(y(e,16),.009):f(s,.024),h=n?f(y(e,16),.017):f(s-.027,.004),c=f(t-.33,.009),o=f(t-.358,.005),i=Math.hypot(t-.415,r-.417),l=f(i,.029),d=l*f(t+r-.832,.004),u=o*+(r<.365)+ +(!n&&r<.25&&t<.235)*f(e+t*.58-.16,.019),m=.79-.27*p-.14*c+.08*h+.07*l-.15*d,v=.054+.09*n+.095*h+.26*l-.038*p;return[v*.73,v+.38*u,v*1.18+.63*u,m,.41+.41*l+.1*h,.065+.85*n+.03*h,.32*u,.86*u+.36*d]}function ie(a){const e=R,t=e*e*4,r=new Uint8Array(t),n=new Uint8Array(t),s=new Uint8Array(t),p={LUX:$,BL:ee,ITT:te}[a];let h=1137;for(let o=0;o<e;o++)for(let i=0;i<e;i++){const l=(i+.5)/e-.5,d=(o+.5)/e-.5,u=(o*e+i)*4;h=Math.imul(1664525,h)+1013904223>>>0;const m=h/4294967296-.5,v=.5+.5*Math.sin(z*(92*d+.39*Math.sin(l*31)+.08*Math.sin(d*71))),I=Math.max(Math.abs(l),Math.abs(d)),b=f(I-.5,.006),_=f(I-.479,.005),[w,S,M,P,g,T,A,E]=p(l,d),L=(1+.18*m-.08*v)*(1-.8*b);r[u]=x(L*w+.29*_),r[u+1]=x(L*S+.18*_),r[u+2]=x(L*M+.08*_),r[u+3]=x(A),n[u+3]=x(P*(1-.37*b)+.042*_+.009*m+.006*v),s[u]=x(g+.1*m-.14*v),s[u+1]=x(Math.max(T,.96*_)),s[u+2]=x(.04+.19*(1-P)+.025*m+.03*b),s[u+3]=x(E)}const c=(o,i)=>n[((i+e)%e*e+(o+e)%e)*4+3]/255;for(let o=0;o<e;o++)for(let i=0;i<e;i++){const l=(o*e+i)*4,d=5*(c(i-1,o)-c(i+1,o)),u=5*(c(i,o-1)-c(i,o+1)),m=Math.hypot(d,u,1),v=(c(i-4,o)+c(i+4,o)+c(i,o-4)+c(i,o+4))*.25-c(i,o);n[l]=x(.5+.5*d/m),n[l+1]=x(.5+.5*u/m),n[l+2]=x(.97-3*Math.max(0,v))}return{colour:r,surface:n,finish:s}}const N=`
varying vec2 ilTile;
varying vec3 ilPoint,ilUp;
uniform vec2 ilRepeat;

`,ae=`

uniform vec3 ilDirection,ilLamp;
vec3 ilDecode(vec4 sampleN){
  vec2 xy=sampleN.xy*2.-1.;
  return normalize(vec3(xy,sqrt(max(0.,1.-dot(xy,xy)))));
}
void inlayFinish(inout vec3 colour,inout vec3 normalV,inout float rough,inout float metal,
                 inout vec3 glow,out float shadowAmount,out float litShare){
  vec3 eye=cameraPosition-ilPoint;
  vec2 dx=dFdx(ilTile),dy=dFdy(ilTile);
  vec3 px=dFdx(ilPoint),py=dFdy(ilPoint);
  mat3 basis=ilBasis(px,py,dx,dy);
  vec3 viewTS=normalize(eye)*basis,lightTS=ilDirection*basis;
  vec2 slope=-viewTS.xy/max(.0125,viewTS.z);
  vec2 uv=ilTile;
  float distBlocks=length(eye)*10.;
  vec3 n=vec3(0.,0.,1.);
  float lamp=clamp(.61+.21*(uv.x/ilRepeat.x-.5)+.29*(uv.y/ilRepeat.y-.5),.15,.91);
  shadowAmount=1.;
  litShare=1.;
  float specPower=1.;
  vec3 f0=vec3(.04);
  metal=0.;
  rough=.6;
`,oe=`
  vec3 localN=normalize(basis*n);
  normalV=mat3(viewMatrix)*localN;
  float facing=max(0.,dot(n,lightTS));
  vec3 halfTS=normalize(lightTS+viewTS);
  float glint=pow(max(0.,dot(n,halfTS)),mix(112.,5.,rough));
  vec3 sheen=mix(f0,colour,metal);
  glow+=litShare*ilLamp*lamp*(colour*(.17+.48*facing*shadowAmount)
      +sheen*glint*specPower*shadowAmount);
}
`,le=`
  vec2 grad=256.*vec2(dFdx(lamp),dFdy(lamp));
  if(il_MATERIAL_SUPPORT>.5&&il_PARALLAX>.5&&viewTS.z>0.){
    float nearWeight=1.-saturate((distBlocks-il_PARALLAX_DISTANCE)/32.);
    float q=il_PARALLAX_QUALITY;
    vec4 start=textureGrad(ilSurface,uv,dx,dy);
    if(nearWeight>0.&&start.a<1.-1./q&&start.x+start.y>.0005){
      vec2 stride=slope*(.25*nearWeight*il_PARALLAX_DEPTH/q);
      for(int j=0;j<int(q);j++){
        if(textureGrad(ilSurface,uv,dx,dy).a>=1.-float(j)/q)break;
        uv+=stride;
      }
    }
    float h=textureGrad(ilSurface,uv,dx,dy).a;
    if(nearWeight>0.&&il_SELF_SHADOW>.5&&h<1.-1./q){
      vec3 up=lightTS*1.28/q;
      up.xy*=.2*il_SELF_SHADOW_ANGLE*il_PARALLAX_DEPTH;
      for(int j=1;j<int(q)/4;j++){
        vec3 probe=vec3(uv,h)+float(j)*up;
        float ridge=textureGrad(ilSurface,probe.xy,dx,dy).a;
        shadowAmount*=saturate(1.+40.*(probe.z-ridge));
        if(shadowAmount<.01)break;
      }
      shadowAmount=mix(1.,shadowAmount,nearWeight);
    }
  }
  vec4 ink=textureGrad(ilColour,uv,dx,dy);
  colour=ink.rgb;
  float e=0.;
  if(il_MATERIAL_SUPPORT>.5){
    vec4 surface=textureGrad(ilSurface,uv,dx,dy);
    vec4 finish=textureGrad(ilFinish,uv,dx,dy);
    bool lab=il_MATERIAL_FORMAT==0.;
    n=lab?ilDecode(surface):normalize(surface.rgb*2.-1.);
    metal=lab?step(.9,finish.g):finish.g;
    rough=pow(1.-finish.r,2.);
    e=lab?(finish.a<1.?finish.a:0.):finish.b;
    litShare=lab?surface.b:1.;
    f0=vec3(lab?finish.g:.78*finish.g+.02);
    if(il_DIRECTIONAL_LIGHTMAP>.5&&length(grad)>.001){
      vec3 a=normalize(px),b=normalize(py);
      vec3 toward=normalize(grad.x*a+grad.y*b+.0005*cross(a,b));
      float side=clamp(dot(toward,basis*n),-1.,1.);
      lamp=pow(lamp,1.-sign(side)*pow(abs(side),il_DIRECTIONAL_LIGHTMAP_STRENGTH)*lamp);
    }
  }
  glow+=colour*mix(e,1.,ink.a)*(.5*il_EMISSIVE_BRIGHTNESS);
`,ne=`
  dx*=exp2(il_Texture_MipMap_Bias);
  dy*=exp2(il_Texture_MipMap_Bias);
  float drop=0.;
  float falloff=0.;
  gl_FragDepth=gl_FragCoord.z;
  if(il_POM>.5&&distBlocks<il_MAX_DIST&&viewTS.z>0.){
    float h=textureGrad(ilSurface,uv,dx,dy).a;
    if(h>.00001&&h<.9999){
      float spacing=il_POM_DEPTH/il_MAX_ITERATIONS;
      if(il_Adaptive_Step_length>.5)spacing*=clamp(1.-h*h,.1,1.);
      drop=spacing*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
      for(int j=0;j<int(il_MAX_ITERATIONS);j++){
        float peak=textureGrad(ilSurface,ilTile+slope*drop,dx,dy).a;
        if(drop>=il_POM_DEPTH*(1.-peak)||drop>1.)break;
        drop+=spacing;
      }
      falloff=saturate(10.*(1.-distBlocks/il_MAX_DIST));
      uv+=slope*(falloff*drop);
    }
  }
  // Bound physical displacement to the thickness above the brass bed.
  vec3 hit=ilPoint+basis*vec3(slope,-1.)*min(.0013,.1*drop*falloff);
  vec3 wall=cross(dFdx(hit),dFdy(hit));
  if(drop>0.){
    vec4 clip=projectionMatrix*viewMatrix*vec4(hit,1.);
    gl_FragDepth=.5+.5*clip.z/clip.w;
  }
  vec4 surface=textureGrad(ilSurface,uv,dx,dy);
  vec4 ink=textureGrad(ilColour,uv,dx,dy);
  vec4 finish=textureGrad(ilFinish,uv,dx,dy);
  n=ilDecode(surface);
  if(il_POM>.5&&il_Horrible_slope_normals>.5&&drop>0.&&length(wall)>1.e-10){
    vec3 axis=normalize(wall)*basis;
    n=normalize(clamp(n,2.*axis-1.,2.*axis+1.));
  }
  if(il_MATERIAL_AO>.5)litShare=.5+.5*surface.b;
  metal=step(.9,finish.g);
  float wet=il_water*(1.-metal);
  float pores=il_Porosity>.5?(finish.b*255.>=64.5?0.:finish.b*255./64.*.65):.4;
  colour=ink.rgb*(1.-wet*pores);
  rough=pow(1.-mix(finish.r,1.,wet),2.);
  if(il_EMISSIVE_TYPE>0.){
    float e=il_EMISSIVE_TYPE==1.||(il_EMISSIVE_TYPE==2.&&finish.a==0.)?ink.a:finish.a;
    float power=e<.998?pow(e,il_Emissive_Curve):0.;
    glow+=ink.rgb*power*il_Emissive_Brightness;
    litShare*=1.-power;
  }
`,re=`
mat3 ilBasis(vec3 px,vec3 py,vec2 dx,vec2 dy){
  vec3 up=normalize(ilUp);
  vec3 t=vec3(1.,0.,0.);
  #ifdef IL_TREAD
    if(il_TERRAIN_VS_TBN<.5){
      up=normalize(cross(px,py));
      t=px*dy.y-py*dx.y;
    }
  #endif
  vec3 b=normalize(cross(up,t));
  return mat3(cross(b,up),b,up);
}
`;function se(a,e,t,r){Object.assign(a.uniforms,e);const n=r.map(h=>"uniform float il_"+h+";").join(`
`),s=t==="ITT"?Z:t==="BL"?ne:le,p=t==="ITT"?`#define IL_TREAD
`+J:t==="BL"?"uniform mat4 projectionMatrix;":"";a.vertexShader=N+a.vertexShader.replace("#include <begin_vertex>",`
    #include <begin_vertex>
    ilTile=uv*ilRepeat;
    ilPoint=(modelMatrix*vec4(transformed,1.)).xyz;
    ilUp=mat3(modelMatrix)*objectNormal;`),a.fragmentShader=a.fragmentShader.replace("#include <common>",`#include <common>
`+N+"uniform sampler2D ilColour,ilSurface,ilFinish;"+n+`
`+p+re+ae+s+oe).replace("#include <lights_physical_fragment>",`
      float ilOcclusion,ilShare;
      inlayFinish(diffuseColor.rgb,normal,roughnessFactor,metalnessFactor,
        totalEmissiveRadiance,ilOcclusion,ilShare);
      #include <lights_physical_fragment>`).replace("#include <lights_fragment_end>",`
      #include <lights_fragment_end>
      reflectedLight.directDiffuse*=ilOcclusion*ilShare;
      reflectedLight.directSpecular*=ilOcclusion*ilShare;
      reflectedLight.indirectDiffuse*=ilShare;
      reflectedLight.indirectSpecular*=ilShare;`)}const ce={LUX:{position:[.94,.69,5.64],target:[.65,.015,4.35],fov:49},BL:{position:[.18,.51,8.58],target:[-.24,.028,7.46],fov:50},ITT:{position:[.38,.45,6.84],target:[-.08,0,5.6],fov:53}},ue={LUX:[.65,0,4.35,1.18,1,1,11370566],BL:[-.24,.02,7.46,.44,3,2,12281929],ITT:[0,.001,5.3,.84,2,3,5599872]};function de(a){const e=new H(a,R,R);return e.wrapS=e.wrapT=q,e.generateMipmaps=!0,e.minFilter=W,e.magFilter=Y,e.needsUpdate=!0,e}function fe(a,e){const[t,r,n,s,p,h,c]=ue[e],o=s*p,i=s*h,l=new U;l.name="Entrance inlay",l.position.set(t,r,n);const d=new X(o+.026,.013,i+.026),u=new B({color:c,roughness:.43,metalness:.55}),m=new O(d,u);m.position.y=.007,m.receiveShadow=!0,l.add(m);const v=new C(o,i,p*8,h*8);v.rotateX(-Math.PI/2);const{position:I,uv:b}=v.attributes;for(let g=0;g<I.count;g++){const T=b.getX(g)*p,A=b.getY(g)*h;I.setY(g,.015+.006*(Math.sin(T*Math.PI)*Math.sin(A*Math.PI))**2)}v.computeVertexNormals();const _=new B,w=Object.values(ie(e)).map(de),S=Object.keys(K[e]);e!=="LUX"&&S.push("water");const M={ilRepeat:{value:new V(p,h)},ilDirection:{value:new G},ilLamp:{value:new G},ilColour:{value:w[0]},ilSurface:{value:w[1]},ilFinish:{value:w[2]}};for(const g of S)M["il_"+g]={value:0};_.customProgramCacheKey=()=>"intaglio-"+e,_.onBeforeCompile=g=>se(g,M,e,S);const P=new O(v,_);return P.receiveShadow=!0,l.add(P),a.add(l),{set(g,T){for(const j of S)M["il_"+j].value=Number(g["Intaglio_"+j]);const{night:A,warm:E}=Q(T.profile,T.current.minute),L=e==="ITT";M.ilDirection.value.set(L?-.76:.8,.55+.32*(1-A),-.43-.18*E).normalize();const F=M.ilLamp.value;L?F.set(.46,.8,1):F.set(1,.8-.12*E,.62-.14*E),F.multiplyScalar(.94-.22*A)},dispose(){a.remove(l);for(const g of[v,_,d,u,...w])g.dispose()}}}function ve(a,e){let t=null;function r(){t==null||t.dispose(),t=null}return{shot:ce[e],dispose:r,prepare(n,s){if(!n.enabled||!n.intaglioActive)return r();t??(t=fe(a,e)),t.set(n,s)}}}export{ve as entranceInlay,ce as inlayViews};
