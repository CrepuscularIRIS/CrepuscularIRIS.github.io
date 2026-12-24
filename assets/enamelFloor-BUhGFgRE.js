import{au as q,cs as W,V as k,a5 as B,a8 as A,a6 as j,aU as H,R as K,L as Y,q as Q}from"./index-CVQZXZsH.js";const U=s=>s-Math.floor(s),T=(s,a)=>Math.abs(U(s*a)-.5)/a,L=s=>Math.max(0,Math.min(1,s)),S=s=>Math.round(L(s)*255),I=256,X={Glaze:{base:[.23,.46,.5],edge:[.78,.68,.36],light:[.39,.98,.91]},Tread:{base:[.18,.25,.31],edge:[.54,.62,.68],light:[.11,.83,1]},Inlay:{base:[.74,.66,.58],edge:[.8,.49,.17],light:[1,.7,.32]}};function J(s){const a=I,y=new Uint8Array(a*a*4),m=new Uint8Array(y.length),h=new Uint8Array(y.length),{base:E,edge:D,light:G}=X[s],M=s==="Inlay",v=s==="Tread";for(let n=0;n<a;n++)for(let r=0;r<a;r++){const l=(r+.5)/a,e=(n+.5)/a,t=Math.abs(l-.5),i=Math.abs(e-.5),o=4*(r+a*n),c=U(43758.5453*Math.sin(38*r+91*n))-.5,d=Math.cos(2*Math.PI*(47*e+Math.sin(l*6.283)*.35)),f=t>.368&&t<.45,z=f&&t<.435&&t>.383&&T(e,16)<.013,C=Math.min(.5-i,.5-t,Math.abs(t-.365));let b=f||Math.abs(t-.46)<.009,w=!1,g=.09,R=.92+c*.075+d*.021;if(M){const p=Math.hypot(t,i),x=Math.min(Math.abs(p-.27),Math.abs(p-.29)),_=Math.abs(t+i-.34);b||(b=x<.006||_<.012||t+i<.065),w=x<.005&&Math.min(t,i)<.045,R+=.047*Math.sin(18.85*l+12.566*e+2*Math.sin(12.566*e))-.09*L((p-.24)*28),g+=.065*L(1-Math.min(_,x)*42)}else if(v){const p=T(l+e,4),x=T(l-e,4),_=Math.floor((l+e)*4)+Math.floor((l-e)*4)&1,F=L((1-Math.pow((_?p:x)/.026,2)-Math.pow((_?x:p)/.104,2))*3),V=Math.hypot(t-.31,T(e,2));g+=.022-.059*F+.106*L((.022-V)*125),R+=.45*F+.045*d,b||(b=F>.2||V<.024),w=t>.454&&t<.473&&T(e,4)<.083}else{const p=Math.min(T(l,3),T(e,4)),x=Math.abs(t-Math.abs(U(e*2)-.5)*.55);g+=.11*L((.013-p)*140),R+=.11*Math.cos(6.283*(Math.floor(l*6)+Math.floor(e*4))/3),b||(b=x<.014),w=x<.009&&t<.19}f&&(g=.13);const P=L((.012-C)*140);g+=.12*P,b&&(g-=.021),z&&(g=.43);const N=w?G:b?D:E;for(let p=0;p<3;p++)y[o+p]=S(N[p]*R*(1-.55*P));y[o+3]=z?0:255,m[o+3]=S(1-g+.008*c),h[o]=S(b?.87:M?.78:v?.44:.68),h[o+1]=b&&!w?238:10,h[o+2]=w?156:0,h[o+3]=w?98:255}const u=(n,r)=>m[4*((n+a)%a+a*((r+a)%a))+3]/255;for(let n=0;n<a;n++)for(let r=0;r<a;r++){const l=(u(r-1,n)-u(r+1,n))*6,e=(u(r,n-1)-u(r,n+1))*6,t=Math.hypot(l,e,1),i=4*(r+a*n);m[i]=S(.5+.5*l/t),m[i+1]=S(.5+.5*e/t),m[i+2]=S(.5+.5/t)}return{face:y,normal:m,spec:h}}const Z=`
uniform sampler2D stripFace,stripDepth,stripFinish;
uniform vec4 stripGrain,stripView,stripModel,stripLight;
uniform vec3 stripTint,stripSun;
uniform vec2 stripSpan;
vec4 stripRead(sampler2D tex,vec2 p,vec2 dx,vec2 dy){
  return textureGrad(tex,p,dx,dy);
}
float stripContrast(float centre,vec2 uv,vec2 dx,vec2 dy){
  float delta=centre-length(stripRead(stripFace,uv,dx,dy).rgb);
  return sign(delta)*clamp(abs(delta)-.05,0.,.2);
}
vec2 stripSlope(vec2 uv,vec2 dx,vec2 dy,float centre){
  float resolution=stripGrain.y;
  vec2 stepUV=max(abs(dx)+abs(dy),vec2(1./resolution));
  vec2 sx=vec2(stepUV.x,0.),sy=vec2(0.,stepUV.y);
  vec2 diff=vec2(stripContrast(centre,uv+sx,dx,dy)-stripContrast(centre,uv-sx,dx,dy),
                 stripContrast(centre,uv+sy,dx,dy)-stripContrast(centre,uv-sy,dx,dy));
  return clamp(diff*(.025*stripGrain.x*sqrt(resolution/128.)/resolution)/stepUV,-1.,1.);
}
float stripHash(vec2 q){
  return fract(52.982*fract(dot(q,vec2(.06711,.005837))));
}
void enamelSurface(vec3 world,inout vec3 albedo,inout vec3 viewNormal,inout float rough,inout float metal,inout vec3 glow){
  vec2 tile=world.xz-vec2(stripSpan.x,0.);
  vec2 dx=dFdx(tile),dy=dFdy(tile);
  float span=max(.001,abs(dx.x)+abs(dy.x));
  vec2 uv=tile+vec2(.5,0.);
  vec3 eye=cameraPosition-world;
  float distanceM=length(eye);
  float coverage=1.-smoothstep(.5-span,.5+span,abs(tile.x));
  coverage*=1.-smoothstep(.002,.009,abs(world.y));
  // Tangent to the original floor, toward a local pool of light.
  vec3 bulb=vec3(stripLight.x-world.x,.22,stripLight.y-world.z);
  float lamp=.72/(1.+.09*dot(bulb,bulb));
  #ifndef ATRIUM_LAMP
  vec2 grad=vec2(dFdx(lamp),dFdy(lamp));
  vec3 lightGrad=normalize(vec3(normalize(vec3(dx.x,.000001,dx.y))*grad.x+
                      normalize(vec3(dy.x,.000001,dy.y))*grad.y)+vec3(0.,.000002,0.));
  #endif
  if(coverage<=0.)return;
  int mode=int(stripModel.x);
  vec4 face=stripRead(stripFace,uv,dx,dy);
  vec4 relief=stripRead(stripDepth,uv,dx,dy);
  vec3 slopes=vec3(0.,0.,1.);
  vec2 wall=vec2(0.);
  float contact=1.,edgeMix=0.;
  if(stripView.x>0.&&eye.y>0.&&(face.a>=.5||stripView.w>.5)){
    float reach=1.-min(1.,pow(distanceM/stripView.z,2.)+pow(relief.a,64.));
    if(reach>0.){
      float quality=stripView.y;
      vec2 ray=-eye.xz/max(eye.y,.12*distanceM)*(.25*stripView.x*reach);
      float jitter=.5;
      float travel=0.,lastGap=1.-relief.a;
      for(int i=0;i<512;i++){
        if(float(i)>=quality||travel>=1.-relief.a)break;
        lastGap=1.-relief.a-travel;
        travel=(float(i)+1.)/quality;
        relief=stripRead(stripDepth,uv+ray*travel,dx,dy);
      }
      // Interpolate the final interval instead of moving a screen dither
      // over the panel when walking. The wall test needs the pre-fit gap.
      float crossed=max(0.,travel+relief.a-1.);
      travel-=crossed/(max(.00001,lastGap+crossed)*quality);
      uv+=ray*travel;
      relief=stripRead(stripDepth,uv,dx,dy);
      face=stripRead(stripFace,uv,dx,dy);
      float shade=1.;
      for(int i=0;i<4;i++){
        float s=.025*(float(i)+jitter);
        float h=stripRead(stripDepth,uv+stripSun.xz*(s*stripView.x),dx,dy).a;
        shade*=clamp(1.-4.*(h-relief.a-stripSun.y*s),0.,1.);
      }
      contact=mix(1.,shade,reach);
      if(stripLight.w>.5&&crossed>max(1./quality,1./255.)){
        vec2 px=sign(ray)/stripSpan.y;
        float hx=stripRead(stripDepth,uv-vec2(px.x,0.),dx,dy).a;
        float hz=stripRead(stripDepth,uv-vec2(0.,px.y),dx,dy).a;
        wall=-sign(ray)*((hx<hz)?vec2(1.,0.):vec2(0.,1.));
        edgeMix=.5*smoothstep(.008,.07,crossed)*pow(max(0.,2.*reach-1.),2.);
      }
    }
  }
  vec4 finish=stripRead(stripFinish,uv,dx,dy);
  vec3 c=face.rgb;
  float emission=0.;
  if(mode==1){
    if(stripGrain.x>0.)slopes.xy=stripSlope(uv,dx,dy,length(c));
    if(stripGrain.z>0.){
      float lod=log2(max(1.,max(length(dx),length(dy))*stripSpan.y));
      float coat=stripGrain.z*.0027*max(0.,1.-.3*dot(c,c))*max(0.,1.-.25*lod);
      c*=pow(.6+stripHash(floor((tile+vec2(stripSpan.x,0.))*64.)),coat);
    }
    emission=finish.b>.2?.45:0.;
  }
  if(mode>=2&&stripModel.z>0.){
    vec3 n=pow(max(relief.xyz+vec3(.5,.5,0.),vec3(.001)),vec3(stripModel.z*.007));
    slopes=vec3((n.xy-1.)*2.,n.z*2.-1.);
    if(mode==3)slopes.z=sqrt(max(0.,1.-dot(slopes.xy,slopes.xy)));
    slopes=mix(normalize(slopes),vec3(wall,0.),edgeMix);
  }
  if(stripModel.y>=2.){
    float e=finish.b;
    if(stripModel.y>2.5){
      float nearE=textureLod(stripFinish,uv,0.).a;
      e=min(finish.a,nearE);
      if(nearE>=1.||finish.a>=1.)e=0.;
    }
    if(mode>=2||e>0.)emission=e*.03*stripModel.w;
  }
  float visible=smoothstep(.42,.58,face.a);
  vec3 normalW=normalize(slopes.xzy);
  if(mode!=0){
    float dir=stripLight.z;
    #ifdef ATRIUM_LAMP
    // The lobby fixture has a known world position. Screen gradients
    // skew its direction when the view runs along the brass grooves.
    // Compare mapped and flat irradiance, retaining diffuse fill in shade.
    if(dir>0.){
      vec3 L=normalize(bulb);
      float reliefLight=(.18+max(0.,dot(normalW,L)))/(.18+L.y);
      lamp*=mix(1.,reliefLight,(dir/11.)*max(0.,1.-distanceM*distanceM*.01));
    }
    #else
    if(dir>0.&&length(grad)>.000004){
      float facing=clamp(dot(normalW,lightGrad),-1.,1.);
      float power=sign(facing)*pow(abs(facing),9./dir)*lamp;
      lamp=mix(lamp,pow(lamp,1.-power),max(0.,1.-distanceM*distanceM*.01));
    }
    #endif
    vec3 reflected=reflect(-normalize(eye),normalW);
    float gloss=mode==1?.47+.21*finish.g:finish.r*finish.r;
    float shine=pow(max(0.,dot(reflected,stripSun)),mix(6.,85.,gloss));
    glow+=coverage*visible*(c*c*emission+stripTint*(shine*gloss*.29+lamp*.105*c*contact));
    viewNormal=normalize(mix(viewNormal,mat3(viewMatrix)*normalW,coverage*visible*.94));
    rough=mix(rough,max(.22,1.-gloss),coverage*visible);
    metal=mix(metal,mode==1?step(.72,finish.g)*.32:finish.g*.62,coverage*visible);
  }
  vec3 layer=mix(.12*albedo,c*c*(.72+.28*albedo)*contact,visible);
  albedo=mix(albedo,layer,coverage);
}
`;function $(s){return Z+s.replace("#include <lights_physical_fragment>",`
    enamelSurface(cameraPosition-vViewPosition*mat3(viewMatrix),diffuseColor.rgb,normal,
      roughnessFactor,metalnessFactor,totalEmissiveRadiance);
    #include <lights_physical_fragment>`)}const ee={Glaze:{bounds:[[-2.6,0,.05,7.6,0,5.5],[-2.6,0,-17.5,7.6,0,.05]],x:.36,z:-5.7,bulb:[1,-7.1],tint:12058593},Tread:{bounds:[[1.54,-.18,-20.5,8.94,0,10]],x:3.05,z:1.4,bulb:[2.1,-.3],tint:6671598},Inlay:{bounds:[[-7.5,0,-16,9.5,0,13]],x:1.54,z:6.55,bulb:[-.8,5.2],tint:16761213}};function O(s){const a=new H(s,I,I);return a.wrapS=a.wrapT=K,a.generateMipmaps=!0,a.minFilter=Y,a.magFilter=Q,a.needsUpdate=!0,a}function ae(s,a,y){const{bounds:m,x:h,z:E,bulb:D,tint:G}=ee[a],M=[];let v,u;if(s.traverse(e=>{var o,c;if(e.isDirectionalLight&&(!v||e.intensity>v.intensity)&&(v=e),!e.isMesh||!((o=e.material)!=null&&o.isMeshStandardMaterial)||!e.material.map||e.isInstancedMesh)return;e.updateWorldMatrix(!0,!1);const t=(((c=e.geometry.boundingBox)==null?void 0:c.clone())??new q().setFromBufferAttribute(e.geometry.attributes.position)).applyMatrix4(e.matrixWorld),i=[...t.min.toArray(),...t.max.toArray()];m.some(d=>d.every((f,z)=>Math.abs(f-i[z])<.012))&&M.push({mesh:e,original:e.material})}),M.length!==m.length)return null;function n(){const e=J(a),t={stripFace:{value:O(e.face)},stripDepth:{value:O(e.normal)},stripFinish:{value:O(e.spec)},stripGrain:{value:new A},stripModel:{value:new A},stripView:{value:new A},stripTint:{value:new j(G)},stripLight:{value:new A(...D,0,0)},stripSpan:{value:new B(h,I)},stripSun:{value:new k(-.6,.7,-.48).normalize()}};for(const i of M){const{original:o,mesh:c}=i,d=o.clone();a==="Inlay"&&(d.defines={...d.defines,ATRIUM_LAMP:1}),d.onBeforeCompile=(f,z)=>{o.onBeforeCompile.call(o,f,z),Object.assign(f.uniforms,t),f.fragmentShader=$(f.fragmentShader)},d.customProgramCacheKey=()=>o.customProgramCacheKey()+"-enamel-v1",i.material=c.material=d}return t}function r(){if(u){for(const e of M)e.mesh.material=e.original,e.material.dispose(),e.material=null;for(const e of["stripFace","stripFinish","stripDepth"])u[e].value.dispose();u=null}}function l(){const e=y();if(!e.enabled||!e[W[a][1]])return r();const t=d=>e[a+"_"+d],i=t("RP_MODE"),o=i>=2,c=u??(u=n());v&&c.stripSun.value.subVectors(v.position,v.target.position).normalize(),c.stripModel.value.set(i,i===1?t("IPBR_EMISSIVE_MODE"):i,t("NORMAL_MAP_STRENGTH"),t("CUSTOM_EMISSION_INTENSITY")),c.stripGrain.value.set(t("GENERATED_NORMALS")?t("GENERATED_NORMAL_MULT"):0,t("GENERATED_NORMAL_RES"),t("COATED_TEXTURES")?t("COATED_TEXTURE_MULT"):0,0),c.stripView.value.set(o&&t("POM")?t("POM_DEPTH"):0,t("POM_QUALITY"),t("POM_DISTANCE"),+t("POM_ALLOW_CUTOUT")),c.stripLight.value.z=o?t("DIRECTIONAL_BLOCKLIGHT"):0,c.stripLight.value.w=+(t("POM_QUALITY")>=128&&t("POM_LIGHTING_MODE")===2)}return{prepare:l,dispose:r,view:{position:[h+.47,.73,E+1.18],target:[h,0,E-.34],fov:51}}}export{ae as enamelFloor};
