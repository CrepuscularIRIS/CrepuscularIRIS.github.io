import{aD as X,aE as F,b4 as $,av as Y,V as T,E as R,at as O,K as P,b1 as Z,v as K,aq as Q,ar as J,aX as B,as as ee,D as te}from"./index-CyMtLJRv.js";import{a3 as oe,l as z}from"./WorldCanvas-CCgPv7xZ.js";import{b as re}from"./tick-CCEpLvau.js";import{l as ae}from"./sceneHours-BmMCDglZ.js";import"./react-three-fiber.esm-BLjT5jnK.js";import"./build-59b2wRUi.js";import"./kit-BLOeb5l3.js";import"./RoundedBoxGeometry-CORcowDF.js";import"./texlocal-B8X2F791.js";import"./negative-BZi0380_.js";import"./filmGrade-HmBE5FFY.js";import"./mats-B6Gga2TV.js";import"./surfaces-DIBrRLBk.js";import"./pbr-BaknDyfo.js";import"./decals-CNd-On7d.js";import"./sound-9-9IkfcM.js";const k={EP:[[-38,7,-54],[-50,6,-50],55,3.2,0,.67,770],BSL:[[6.3,4,-3.35],[6.3,2,-23],52,4,-.3,.85,144],PH:[[4,13,-11],[6,11,-26],58,3.1,0,.46,832],BL:[[6.5,11,-5],[5.2,9.4,-18],59,3.3,0,.68,773],ITT:[[1.2,22,-3.8],[-1,21,-14],60,4,11,.91,711]};function V(o){const[i,a,r,e,n]=k[o],l=Math.atan2(i[0]-a[0],i[2]-a[2]);return{position:i,target:a,fov:r,scale:e,sea:n,yaw:l}}const G=o=>Math.max(0,Math.min(1,o));function ie(o){const i=re(o),a=Float32Array.from({length:256*256},()=>i()-.5),r=e=>e*e*(3-2*e);return(e,n)=>{const l=Math.floor(e),f=Math.floor(n),d=r(e-l),v=r(n-f),s=(f&255)<<8,c=(f+1&255)<<8,p=l&255,t=l+1&255;return(a[s+p]*(1-d)+a[s+t]*d)*(1-v)+(a[c+p]*(1-d)+a[c+t]*d)*v}}function se(o){const[,,,,,i,a]=k[o],r=ie(a),e=o==="ITT",n=o==="BL"||o==="PH",{position:l,scale:f,yaw:d}=V(o),v=Math.cos(d)/f,s=Math.sin(d)/f,c=[[-.66,202,.31,69,.22],[-.41,304,.32,82,.31],[.59,285,.37,121,.36],[-.87,549,.42,180,.32],[.81,645,.58,269,.4],[-.28,695,.36,220,.21],[.26,1020,.32,250,.17],[-.74,1424,.51,401,.36],[.74,1730,.71,577,.27],[-.15,2510,.56,721,.23],[.35,2810,.74,654,.23]],p={EP:-.1,BSL:-.51,PH:.39,BL:.34,ITT:.01}[o];for(const t of c)t[0]+=.36*r(t[1],7),o==="BSL"&&(t[0]=-t[0]),(o==="PH"||o==="BL")&&(t[0]-=.11),o==="BL"&&t[0]>0&&(t[0]+=.23),o==="ITT"&&t[1]===202&&(t[4]=.51),o==="EP"&&(t[2]*=1.44,t[1]===285&&(t[4]=.49)),o==="PH"&&(t[0]=-t[0],t[2]*=.8,t[3]*=.7),o==="BL"&&t[1]===285&&(t[3]*=.58,t[0]+=.13);return(t,m)=>{const x=t/m,D=r(t/91,m/91),h=r(t/36,m/36);let b=0;for(const[g,I,L,_,S]of c){const A=Math.hypot((x-g+.086*D)/L,(m-I)/_);b=Math.max(b,S*I*(1-A*.87))}const w=.39*D+.17*h+.09*r(t/14,m/14)+.045*r(t/5,m/5),H=(e?.029:-.024)*m,N=G(Math.abs(x-p+.086*D)*3.1);b*=.44+.56*N*N*(3-2*N);const E=(b*(1+w*.78)+H+Math.min(130,m*.23)*w)*i-8;if(!n)return E;const u=l[0]+v*t-s*m,y=l[2]-s*t-v*m,M=Math.max(u-oe(y)-12,-y-147);return Math.min(E,M*f*.59)}}function j(o,i){const a=se(o),r=i?224:384,e=i?164:132,n=new Float32Array((r+1)*(e+1)*3),l=[];let f=0;for(let c=0;c<=e;c++){const p=i?88*Math.pow(36,c/e):88+300*c/e;for(let t=0;t<=r;t++){const m=(2*t/r-1)*1.92*p;if(n[f++]=m,n[f++]=a(m,p),n[f++]=-p,t&&c){const x=t+c*(r+1),D=x-r-2;l.push(D,D+1,x,D,x,x-1)}}}const d=new X;d.setAttribute("position",new F(n,3)),d.setIndex(l),d.computeVertexNormals();const v=d.attributes.position,s=new Float32Array(v.count);for(let c=0;c<=e;c++)for(let p=0;p<=r;p++){const t=p+c*(r+1),m=v.getY(t);let x=0;for(const D of[2,6])for(const h of[-D,D])for(const b of[p+h>=0&&p+h<=r?t+h:t,c+h>=0&&c+h<=e?t+h*(r+1):t]){const w=Math.hypot(v.getX(b)-v.getX(t),v.getZ(b)-v.getZ(t));x+=G((v.getY(b)-m)/Math.max(.01,w))}s[t]=1-.09*x}return d.setAttribute("openSky",new F(s,1)),d}const ne=`
attribute float openSky;
varying vec3 site,slope;
varying float exposure;
void main(){
  site=position;
  slope=normal;
  exposure=openSky;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`,le=`
float islandBlend(vec3 delta,float threshold,vec4 trim){
  float d=length(delta);
#ifdef ISLAND_EP
  float r=max(length(delta.xz),abs(delta.y))/320.;
  return trim.x>0.?1.-exp(-3.*pow(r,16.)):step(320.,d);
#elif defined(ISLAND_BSL)
  return float(d>320.+16.*(threshold-trim.x-.75));
#elif defined(ISLAND_PH)
  float end=max(0.,320.-trim.x),start=max(0.,end-trim.y);
  return end>start?smoothstep(start,end,d):step(end,d);
#elif defined(ISLAND_BL)
  return trim.x>0.?step(min(288.,trim.y==0.?320.:trim.y),d):1.;
#else
  return trim.x>0.?step(224.,d):1.;
#endif
}`,C=`
uniform vec4 trim,grain,options,flags;
uniform vec3 sun,keyLight,haze,ambient,observer;
uniform float seconds;
float islandHash(vec3 p){
  vec3 h=fract(p*vec3(.1031,.103,.0973));
  h+=dot(h,h.yzx+33.33);
  return fract((h.x+h.y)*h.z);
}
`+le,ce=C+`
varying vec3 site,slope;
void main(){
  vec3 p=site-observer;
  if(site.y<0.||(flags.z>.5&&length(p.xz)<224.&&p.y>-224.))discard;
  float z=gl_FragCoord.z;
  float offset=.5*(abs(dFdx(z))+abs(dFdy(z)));
  if(flags.y>.5){
    if(dot(slope,sun)<=0.)discard;
    z+=min(.002,offset);
  }
  gl_FragDepth=z;
  gl_FragColor=vec4(z,0.,0.,1.);
}`,W=C+`
uniform sampler2D shadeMap;
uniform mat4 lightMatrix;
varying vec3 site,slope;
varying float exposure;
float bayer(vec2 coord){
  vec2 p=mod(floor(coord),2.);
  return p.y+2.*abs(p.x-p.y);
}
float threshold(){
  vec2 p=gl_FragCoord.xy;
#ifdef ISLAND_BSL
  return (bayer(p)*16.+bayer(p/2.)*4.+bayer(p/4.))/64.;
#else
  float g=fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));
  #ifdef ISLAND_EP
    return fract(g*50.);
  #else
    return g;
  #endif
#endif
}
float shadow(){
  if(flags.x<.5)return 1.;
  vec3 p=(lightMatrix*vec4(site,1.)).xyz*.5+.5;
  if(max(abs(p.x-.5),abs(p.y-.5))>.498||p.z>1.||p.z<0.)return 1.;
  float sum=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec4 sampleDepth=texture(shadeMap,p.xy+vec2(i,j)/1024.);
    sum+=sampleDepth.a*step(sampleDepth.x+.00039,p.z);
  }
  return 1.-.78*sum/9.;
}
vec3 grainColor(vec3 c,float d,vec3 n,float leaves){
  if(grain.x==0.)return c;
#ifdef ISLAND_PH
  vec3 tangent=normalize(cross(n,abs(n.z)<.95?vec3(0,0,1):vec3(0,1,0)));
  vec2 uv=vec2(dot(tangent,site),dot(cross(n,tangent),site))*.2;
  return c*(.85+.25*islandHash(vec3(floor(uv),0.)));
#elif defined(ISLAND_BL)
  float cells=floor(mix(grain.y,2.,sqrt(clamp((d-352.)/256.,0.,1.))));
  float l=(c.r+c.g+c.b)/3.;
  float w=grain.z*.04*l*(1.-l)*max(0.,1.-d/grain.w);
  return c+(1.-c)*w*(2.*islandHash(floor(site*cells)/cells)-1.);
#elif defined(ISLAND_ITT)
  float l=dot(c,vec3(.2126,.7152,.0722));
  float w=4.*grain.z*l*(1.-l)*(1.+leaves);
  float random=islandHash(floor((site+.001*n)*grain.y)/grain.y);
  return c*(1.-w*(2.*random-1.));
#else
  return c;
#endif
}
void main(){
  if(site.y<0.)discard;
  vec3 delta=site-observer;
  float d=length(delta),cut=threshold();
  float farWeight=islandBlend(delta,cut,trim);
  bool farPixel=farWeight>cut;
#ifdef LOCAL_GRID
  // A small depth skirt under the overlap fills silhouette cracks where
  // the two meshes cross the threshold at different points on one ray.
  if(d>334.)discard;
  gl_FragDepth=gl_FragCoord.z+(farPixel?16./(d*(d+16.)):0.);
#else
  if(!farPixel)discard;
#endif
  vec3 n=normalize(slope);
  float ridge=site.y/(-site.z);
  float grainValue=islandHash(floor(site*.63));
  float leaves=smoothstep(.51,.84,n.y)*(1.-smoothstep(.158,.22,ridge));
  float snow=0.;
#ifdef ISLAND_ITT
  snow=smoothstep(.22,.32,ridge+.06*(n.y-.5)+.032*(grainValue-.5));
#elif defined(ISLAND_BL)
  snow=smoothstep(.17,.23,ridge+.04*(n.y-.5)+.032*(grainValue-.5));
#endif
  vec3 stone=vec3(.335,.324,.364);
  vec3 pine=vec3(.111,.29,.21);
#ifdef ISLAND_EP
  pine=vec3(.12,.203,.324);
#elif defined(ISLAND_BSL)
  pine=vec3(.26,.26,.157);
#elif defined(ISLAND_PH)
  stone=vec3(.44,.355,.29);
#elif defined(ISLAND_BL)
  stone=vec3(.47,.247,.375);
  pine=vec3(.08,.29,.28);
#elif defined(ISLAND_ITT)
  pine=mix(vec3(.075,.18,.25),vec3(.47,.21,.105),grainValue);
#endif
  vec3 c=mix(stone,pine,leaves);
  c=mix(c,vec3(.94,.92,.96),snow);
  c=mix(vec3(.67,.59,.44),c,smoothstep(0.,5.,site.y));
#ifdef LOCAL_GRID
  c*=.91+.18*grainValue;
#else
  c=clamp(grainColor(c,d,n,leaves),0.,1.);
#endif
  float trans=0.,ao=1.;
#ifndef LOCAL_GRID
  trans=options.y*mix(leaves,.5,snow)*(.18+.66*max(0.,dot(-n,sun)));
  ao=mix(1.,exposure,options.x);
#endif
  float diffuse=max(dot(n,sun),0.);
  vec3 color=c*c*(ambient*ao*(.5+.5*n.y)+keyLight*(diffuse*shadow()+trans));
  float air=1.-exp(-d*.00083);
#ifdef ISLAND_BSL
  air=max(air,.76);
  color+=keyLight*.068;
#endif
#ifdef ISLAND_ITT
  // Integrate stratified fog along the segment below the weather ceiling.
  float stopDist=min(d,flags.w>.5?2048.:3072.*1.4);
  float sum=0.;
  for(int i=0;i<16;i++){
    vec3 p=observer+delta*(stopDist/d)*((float(i)+.5)/16.);
    sum+=exp(-max(0.,p.y)*.003)*(.7+.3*sin(p.x*.016+p.z*.005+seconds*.032));
  }
  air=1.-exp(-d*.00042-.00072*stopDist*sum/16.);
#endif
  color=mix(color,haze,air*.71);
  if(options.w>.5){
    float cloud=0.;
    for(int j=0;j<12;j++){
      vec3 p=observer+delta*(.45+.045*float(j));
      float bank=59.+13.*sin(.031*p.z+.01*p.x)+7.*cos(p.x*.086+seconds*.13);
      cloud+=exp(-abs(p.y-bank)*.146)*smoothstep(130.,240.,-p.z);
    }
    color=mix(color,haze*1.14+keyLight*.135,1.-exp(-cloud*.18));
  }
  gl_FragColor=vec4(color,d);
}`,fe=C+`
uniform sampler2D frameMap,depthMap,islandMap;
uniform mat4 world,screen;
uniform vec4 lens;
uniform float blocks;
#if defined(ISLAND_BL) || defined(ISLAND_PH)
uniform vec4 alignment;
float offshore(vec3 p){
  vec2 pt=alignment.xy+mat2(alignment.z,-alignment.w,alignment.w,alignment.z)*p.xz;
  float shore=${z[0][1].toFixed(4)};
  ${z.slice(1).map(([o,i],a)=>`shore=mix(shore,${i.toFixed(4)},clamp((${z[a][0].toFixed(4)}-pt.y)/${(z[a][0]-o).toFixed(4)},0.,1.));`).join(`
  `)}
  return pt.x-shore;
}
#endif
#if defined(ISLAND_PH) || defined(ISLAND_EP)
// The sky has zero reciprocal depth. Only that space can contribute a
// second depth. Island range is radial, unlike the view-space near layer.
vec3 reflectedShore(vec3 color,vec3 dir,float sea,float front){
  if(dir.y>=-.001||sea<=0.||sea>2000.||front<sea*.97)return color;
  vec3 p=observer+dir*sea;
  float ramp=smoothstep(24.,63.,-p.z)*(1.-smoothstep(.86,1.22,abs(p.x)/max(-p.z,.1)));
#ifdef ISLAND_PH
  ramp*=smoothstep(1.,8.,offshore(p));
  const float push=.075;
#else
  float push=sea*.001+.025;
#endif
  if(ramp==0.)return color;
  vec2 slope=.011*vec2(sin(p.z*1.1+seconds*1.4)+cos(p.x*.53),sin(.23*p.x+.46*p.z-seconds));
  vec3 n=normalize(vec3(slope.x,1.,slope.y));
  vec3 bounce=reflect(dir,n);
  if(bounce.y<=0.)return color;
  vec3 start=p+n*push*blocks;
  float travel=blocks*.75,stepSize=travel;
  float weight=pow(1.+dir.y,5.);
  for(int i=0;i<30;i++){
    vec3 q=start+bounce*travel;
    vec4 pos=screen*vec4(q,1.);
    vec2 uv=pos.xy/pos.w*.5+.5;
    float edge=max(abs(uv.x-.5),abs(uv.y-.5));
    if(pos.w<=0.||edge>=.5)break;
    float inv=textureLod(depthMap,uv,0.).a;
    vec4 farHit=textureLod(islandMap,uv,0.);
    // The near pass already includes local reflections. Stop if the
    // foreground covers the ridge or the water itself.
    if(inv>0.&&blocks/inv<pos.w)break;
    if(trim.z>1.5&&inv<=0.&&farHit.w>0.){
      float gap=length(q-observer)-farHit.w;
      if(gap>=0.&&gap<stepSize*1.36){
        float fade=ramp*(1.-smoothstep(.43,.5,edge));
        return mix(color,farHit.rgb,fade*(.12+.48*weight));
      }
    }
    stepSize*=1.22;
    travel+=stepSize;
  }
  return color;
}
#endif
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 src=texelFetch(frameMap,px,0);
  gl_FragColor=src;
  vec2 ndc=gl_FragCoord.xy*2./vec2(textureSize(frameMap,0))-1.;
  vec3 dir=mat3(world)*vec3((ndc+lens.zw)/lens.xy,-1.);
  float viewDepth=blocks*length(dir)/max(.00001,texelFetch(depthMap,px,0).a);
  // Bridge cables and the lakeside apartment blocks extend well past
  // the overlap. They are always in front of the new horizon.
#if defined(ISLAND_BSL) || defined(ISLAND_EP)
  if(texelFetch(depthMap,px,0).a>0.)return;
#endif
  dir=normalize(dir);
  vec4 land=texelFetch(islandMap,px,0);
#if defined(ISLAND_BL) || defined(ISLAND_PH)
  // The walk can see over 100 metres down the beach. Resolve solid
  // foreground against the real sea datum even past the near mesh.
  if(texelFetch(depthMap,px,0).a>0.){
    vec3 surface=observer+dir*viewDepth;
    if(surface.y>.18*blocks&&viewDepth<154.*blocks)return;
  }
#endif
  bool hit=land.w>0.;
  float sea=dir.y<-.0001?-observer.y/dir.y:1.e6;
#if defined(ISLAND_PH) || defined(ISLAND_EP)
  if(trim.z>1.5&&dir.y<0.){
    src.rgb=reflectedShore(src.rgb,dir,sea,viewDepth);
    gl_FragColor.rgb=src.rgb;
  }
#endif
  float fade=1.;
#if defined(ISLAND_BSL) || defined(ISLAND_EP)
  if(dir.y<0.)return;
#endif
  if(hit&&land.w<sea){
    fade=smoothstep(.0,.21,1.36-abs(land.w*dir.x+observer.x)/max(.1,-land.w*dir.z-observer.z));
    gl_FragColor.rgb=mix(src.rgb,land.rgb,fade*step(min(land.w,blocks*60.),viewDepth));
    return;
  }
#ifdef ISLAND_ITT
  if(dir.y<0.&&dir.z<0.&&viewDepth>blocks*60.){
    float veil=smoothstep(0.,.07,-dir.y)*(1.-smoothstep(.75,1.,abs(dir.x/dir.z)));
    gl_FragColor.rgb=mix(src.rgb,haze*.64+ambient*.2,veil);
  }
  return;
#endif
  if(sea>2300.||sea<=0.)return;
  vec3 p=observer+dir*sea;
  if(p.z>=-100.||abs(p.x)>-p.z)return;
  float ramp=smoothstep(110.,238.,-p.z)*(1.-smoothstep(.8,1.,abs(p.x/p.z)));
#if defined(ISLAND_BL) || defined(ISLAND_PH)
  ramp*=smoothstep(1.,8.,offshore(p));
#endif
  if(ramp==0.||viewDepth<min(sea*.94,blocks*44.))return;
  vec2 wave=.012*vec2(sin(p.z*1.4+seconds*1.4)+cos(p.x*.58),sin(.15*p.x+p.z*.4+seconds));
  vec3 refl=reflect(dir,normalize(vec3(wave.x,1.,wave.y)));
  float fresnel=pow(clamp(1.+dir.y,0.,1.),5.);
  float lod=islandBlend(p-observer,islandHash(gl_FragCoord.xyz),trim);
  vec3 color=src.rgb;
  if(options.z>.5&&lod>0.){
    for(int i=1;i<=38;i++){
      vec3 q=p+refl*(float(i*i)*1.27);
      vec4 clip=screen*vec4(q,1.);
      vec2 uv=clip.xy/clip.w*.5+.5;
      if(clip.w<=0.||any(greaterThan(abs(uv-.5),vec2(.5))))break;
      vec4 rock=texture(islandMap,uv);
      float diff=length(q-observer)-rock.a;
      if(rock.a>0.&&diff>=0.&&diff<24.+float(i)*3.){
        color=mix(color,rock.rgb,.31+.58*fresnel);
        break;
      }
    }
  }
  float shade=.018+.11*lod;
  color=mix(color,haze*vec3(.56,.77,.83),shade);
  gl_FragColor.rgb=mix(src.rgb,color,ramp);
}`;function de(o,i){const a=i.burnishActive&&(o==="EP"||o==="PH"),r=a?1+Number(i.Burnish_REFLECTION_LOD):0;a&&!i.isletsActive&&(i=o==="EP"?{Islets_DH_BLENDING:!0}:{Islets_DH_OVERDRAW_DISTANCE:16,Islets_DH_OVERDRAW_FADE_LENGTH:16,Islets_NOISE_ON_DH_TERRAIN:!0});const e=f=>Number(i["Islets_"+f]??0),n={EP:[e("DH_BLENDING"),0],BSL:[e("DH_OVERDRAW"),0],PH:[e("DH_OVERDRAW_DISTANCE"),e("DH_OVERDRAW_FADE_LENGTH")],BL:[e("DH_OVERDRAW_PREVENTION"),e("OVERDRAW_MAX_DISTANCE")],ITT:[e("DH_TERRAIN_CULLING"),0]}[o],l=o==="BL"?[e("DH_NOISE_TEXTURE"),e("NOISE_RESOLUTION"),e("NOISE_INTENSITY"),e("NOISE_DROPOFF")]:o==="ITT"?[e("DH_TEXTURE_NOISE"),e("DH_TEXTURE_NOISE_STEPS"),e("DH_TEXTURE_NOISE_STRENGTH"),0]:[e("NOISE_ON_DH_TERRAIN"),0,0,0];return{trim:[...n,r,0],grain:l,options:["DH_AMBIENT_OCCLUSION","DH_SUBSURFACE_SCATTERING","DH_SCREENSPACE_REFLECTIONS","CLOUDS_INTERSECT_TERRAIN"].map(e),flags:[e(o==="BL"?"DISTANT_HORIZONS_SHADOWMAP":"DH_SHADOW"),e("DH_SHADOW_FIX"),e("DH_SHADOW_CULLING"),e("DH_LIMIT_VFOG_DIST")]}}const pe=new T(0,1,0);function me(o,i,a){const r=new $,e=new Y,n=(u,y)=>new Q(u,u,{depthBuffer:y,minFilter:B,magFilter:B,type:J}),l=n(1,!0),f=n(1,!1),d=new T(a.position[0],a.sea,a.position[2]),v=new R().makeRotationY(-a.yaw),s={frameMap:{value:null},depthMap:{value:o.rtND.texture},islandMap:{value:l.texture},shadeMap:{value:null},alignment:{value:new O(d.x,d.z,Math.cos(a.yaw)/a.scale,Math.sin(a.yaw)/a.scale)},blocks:{value:a.scale},seconds:{value:0}};for(const u of["world","screen","lightMatrix"])s[u]={value:new R};for(const u of["trim","grain","options","flags","lens"])s[u]={value:new O};for(const u of["sun","ambient","keyLight","haze","observer"])s[u]={value:new T};const c=(u,y={})=>new ee({defines:{["ISLAND_"+i]:1,...y},uniforms:s,vertexShader:ne,fragmentShader:u,side:te,toneMapped:!1}),p=new P(j(i,!1),c(W,{LOCAL_GRID:1})),t=new P(j(i,!0),c(W));r.add(p,t);const m=c(fe);m.vertexShader="void main(){gl_Position=vec4(position.xy,0.,1.);}",m.depthWrite=!1,m.depthTest=!1;const x=new Z(-750,750,750,-750,1,3600),D=new T(0,0,-490);let h,b;function w(){h==null||h.dispose(),b==null||b.dispose(),h=b=null,s.shadeMap.value=null}function H(u,y,M){const g=de(i,u);for(const[U,q]of Object.entries(g))s[U].value.fromArray(q);g.flags[0]?(h??(h=n(1024,!0)),b??(b=c(ce))):h&&w(),s.seconds.value=M;const I=ae(y.profile,y.current.minute),L=Math.max(0,Math.sin(I.elevation*Math.PI/180)),_=Math.min(1,1.72*L),S=I.warm,A=I.cool;s.sun.value.set(.81*Math.sin((I.minute-695)*.005),.16+L,-.6).normalize(),s.keyLight.value.set(.12+1.41*_+1.17*S,.15+1.31*_+.54*S,.32+_+.29*S),s.ambient.value.set(.11+.42*_+.28*S,.17+.58*_+.12*S,.36+.54*_),s.haze.value.set(.035+.4*_+.55*S+.1*A,.062+.54*_+.27*S+.18*A,.18+.65*_+.19*S+.39*A)}const N=new K;function E(u,y,M){const g=o.r,{width:I,height:L}=u.image,_=y.projectionMatrix.elements;s.lens.value.set(_[0],_[5],_[8],_[9]),e.position.setFromMatrixPosition(y.matrixWorld),e.position.sub(d).applyMatrix4(v).multiplyScalar(a.scale),y.getWorldQuaternion(e.quaternion),e.rotateOnWorldAxis(pe,-a.yaw),e.updateMatrixWorld(),e.projectionMatrix.copy(y.projectionMatrix),e.projectionMatrix.elements[10]=-6001/5999,e.projectionMatrix.elements[14]=-12e3/5999,e.projectionMatrixInverse.copy(e.projectionMatrix).invert(),s.world.value.copy(e.matrixWorld),s.screen.value.multiplyMatrices(e.projectionMatrix,e.matrixWorldInverse),s.observer.value.copy(e.position),s.frameMap.value=u,l.setSize(I,L),f.setSize(I,L);const S=g.autoClear,A=g.getClearAlpha();g.getClearColor(N);try{g.autoClear=!1,g.setClearColor(0,0),h&&(x.position.copy(D).addScaledVector(s.sun.value,1800),x.lookAt(D),x.updateMatrixWorld(),s.lightMatrix.value.multiplyMatrices(x.projectionMatrix,x.matrixWorldInverse),r.overrideMaterial=b,p.visible=!1,g.setRenderTarget(h),g.clear(),g.render(r,x),s.shadeMap.value=h.texture,p.visible=!0,r.overrideMaterial=null),g.setRenderTarget(l),g.clear(),g.render(r,e)}finally{r.overrideMaterial=null,p.visible=!0,g.setClearColor(N,A),g.autoClear=S}return M.call(o,m,f),f.texture}return{update:H,paint:E,dispose(){w(),r.clear();for(const u of[l,f,p.geometry,t.geometry,p.material,t.material,m])u.dispose()}}}function Ee(o,i){const a=V(i);let r;function e(){r==null||r.dispose(),r=null}return{shot:a,dispose:e,get active(){return!!r},begin(n,l,...f){const d=n.isletsActive||n.burnishActive&&(i==="EP"||i==="PH");if(!o.params.enabled||!n.enabled||!d||l.userData.strandDive||l.userData.bayDive)return e();r??(r=me(o,i,a)),r.update(n,...f)},finish(n,l,f,d){const v=n.tComp.value;try{return n.tComp.value=r.paint(v,l,f),d()}finally{n.tComp.value=v}}}}export{de as islandConfig,Ee as islands};
