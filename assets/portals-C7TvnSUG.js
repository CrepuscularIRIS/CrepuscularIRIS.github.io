import{V as x,a1 as y,a2 as k,a8 as b,a7 as w,a3 as L,aU as P,R as z,L as _,q as M}from"./index-CVQZXZsH.js";import{b as A}from"./tick-BwS3KRNk.js";const R=`
uniform sampler2D frameMap,depthMap,portalInk;
uniform vec3 origin,face;
uniform float seconds,radius;
uniform vec4 mode,lens;
uniform mat4 eyeWorld;
mat2 spin(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
float portalJitter(vec2 coord){return fract(52.982*fract(dot(coord,vec2(.06711,.00584))));}
vec4 flame(vec2 p,mat2 grad){
  vec3 f=textureGrad(portalInk,p,grad[0],grad[1]).rgb;
  vec3 tint=mix(vec3(.30,.041,.66),vec3(.93,.22,.46),smoothstep(.24,.84,f.b));
#ifdef PORTAL_BSL
  tint=mix(vec3(.15,.12,.68),vec3(.71,.16,.54),f.b);
#elif defined(PORTAL_PH)
  tint=mix(vec3(.31,.07,.41),vec3(.99,.35,.13),f.b);
#endif
  return vec4(tint*(.22+1.24*f.r)+vec3(.17,.18,.55)*f.r*f.r,.5+.46*f.b);
}
float photonWeight(vec3 rgb,float z){
  float y=dot(rgb,vec3(.2126,.7152,.0722));
  return clamp(y/.6,.23,1.)*(1.-z);
}
float contactGain(float gap){
  float x=max(1.-2.*gap,0.);
  return 1.+2.*x*x*x;
}
float hotCore(float red){
  float p=red*red;p*=p;p*=p;
  return 8.*clamp(120.*p,.03,1.2);
}
vec4 nether(vec2 p,mat2 grad,vec2 slope,float j,float gap,float dist){
  vec4 c=flame(p,grad);
#ifdef PORTAL_PH
  if(mode.y>.5){
    c=vec4(0.);
    for(int k=0;k<20;++k){
      float z=(float(k)+j)*.05;
      vec4 f=flame(p+.2*z*slope,grad);
      c+=photonWeight(f.rgb,z)*f;
    }
    c=clamp(.2*c*contactGain(gap),0.,1.);
  }
  c.rgb*=c.rgb*1.7;
#elif defined(PORTAL_BSL)
  if(mode.w>.5){
    for(int k=0;k<4;++k){
      float z=(float(k)+j)*.03125;
      c=max(c,(1.-2.*z)*flame(p+slope*z,grad));
    }
  }
  c.rgb=pow(c.rgb,vec3(2.2))*2.;
#else
  if(mode.y>.5){
    vec4 total=vec4(0.);
    float peak=0.;
    for(int k=0;k<8;++k){
      float f=(float(k)+j)*.125;
      p+=slope*(.05*f);
      vec4 s=flame(p,grad)*pow(1.-f,.1);
      peak=max(peak,s.r);
      total+=s;
    }
    c=total*.125;
    c.rgb*=c.rgb*vec3(1.25,1.,.65)*(.4+hotCore(peak)*.32);
    c.a=.8*sqrt(c.a)*clamp(dist-.2,0.,1.);
  }else c.rgb*=c.rgb;
#endif
  return c;
}
float stars(vec2 p,float lod){return textureLod(portalInk,p,lod).g;}
vec3 firmament(vec2 pos,vec2 drift,vec2 slope,float j,float lod){
  vec3 c=vec3(0.);
#ifdef PORTAL_BSL
  const float depths[6]=float[6](.5,1.5,4.,8.,12.,12.);
  const float angles[6]=float[6](0.,1.4,2.5,-.4,3.14,-2.2);
  const float shifts[6]=float[6](0.,.125,.375,.25,.5,.625);
  const vec3 tints[6]=vec3[6](vec3(.4,1.,.9),vec3(.16,.72,.8),vec3(.175,.125,.25),
    vec3(.12,.15,.3),vec3(.09,.24,.3),vec3(.105,.28,.35));
  vec2 wind=vec2(0.,.0125*seconds);
  for(int k=0;k<6;++k){
    vec2 at=drift+slope*depths[k];
    mat2 rot=spin(angles[k]);
    vec2 p=rot*((pos+at)*.0625+shifts[k])+wind;
    float s=stars(p,lod);
    if(mode.w>.5){
      for(int m=0;m<6;++m){
        float f=(float(m)+j)/6.;
        s=max(s,(1.-f)*stars(p+rot*slope*(f/256.),lod));
      }
    }
    c+=tints[k]*s*max(0.,1.-max(abs(at.x),abs(at.y))/64.);
  }
  float dust=textureLod(portalInk,(pos+drift+32.*slope)/1024.+wind*2.,lod).b;
  c+=dust*vec3(192.,196.,255.)*(.09/255.);
  return c*c*3.;
#else
  if(mode.x<.5)return vec3(.12,.37,.42)*stars(.06*(pos+drift),lod);
  const vec3 hues[8]=vec3[8](vec3(.521,.984,1.108),vec3(.601,.715,1.061),vec3(.422,.814,.903),
    vec3(.349,1.024,1.861),vec3(.754,.824,.680),vec3(.414,.565,.804),vec3(.509,.672,.998),vec3(.536,.448,.801));
  for(int k=0;k<8;++k){
    float n=float(k+1);
    float wind=fract((seconds+984.)*(n+8.)*(16.-n)*(16.-n)/300000.);
    mat2 turn=spin(radians(.21-.0839*n));
    float total=0.;
    for(int m=0;m<8;++m){
      float offset=.5*n+(float(m)+j)/128.;
      vec2 p=turn*(.06*(drift+slope*offset)+.05*pos)+vec2(0.,wind);
      if(mod(n,4.)<1.5)p=p.yx+vec2(-wind,wind);
      float l=pow(stars(p,lod),.85)*.9/(30.+n);
      total+=l*l;
    }
    c+=hues[k]*length(hues[k])*total*375.;
  }
  return (.14*vec3(.421,.7,1.6)+c)*vec3(.081,.0774,.054)*4.;
#endif
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 src=texelFetch(frameMap,px,0);
  gl_FragColor=src;
  vec2 ndc=gl_FragCoord.xy*2./vec2(textureSize(frameMap,0))-1.;
  vec3 ray=mat3(eyeWorld)*vec3((ndc+lens.zw)/lens.xy,-1.);
  vec3 eye=eyeWorld[3].xyz-origin;
  float h=dot(eye,face),z=-dot(ray,face);
  if(h<=.005||z<.002)return;
  float t=h/z,inv=texelFetch(depthMap,px,0).a;
  if(inv*t>1.)return;
  vec3 tangent=vec3(face.z,0.,-face.x);
  vec2 d=vec2(dot(ray,tangent),ray.y);
  vec2 pos=vec2(dot(eye,tangent),eye.y);
  vec2 point=pos+t*d;
  vec2 q=point/radius;
#ifdef PORTAL_PH
  bool dark=true;
#else
  bool dark=q.x>0.;
  q.x-=dark?1.36:-1.36;
#endif
  vec2 shape=q;
#if defined(PORTAL_CR) || defined(PORTAL_PH)
  shape.y*=.87;
  float r=max(max(abs(shape.x),abs(shape.y)),.707107*(abs(shape.x)+abs(shape.y)));
#else
  float r=length(q);
#endif
  vec2 uv=point*(.47/radius)+seconds*vec2(-.021,.068);
  mat2 grad=mat2(dFdx(uv),dFdy(uv));
  float footprint=max(length(grad[0]),length(grad[1]));
  float lod=max(0.,log2(max(.001,footprint*66.*radius)));
  float aa=max(.0001,fwidth(r));
  if(r>1.65)return;
  float a=atan(shape.y,shape.x+.000001);
  vec3 glow=dark?vec3(.62,.092,.52):vec3(.024,.49,.48);
  vec3 bronze=vec3(.63,.327,.103);
#ifdef PORTAL_CR
  bronze=vec3(.083,.181,.274);
#elif defined(PORTAL_PH)
  bronze=vec3(.42,.186,.055);
#elif defined(PORTAL_BSL)
  bronze=vec3(.19,.28,.245);
#endif
  float shine=.5+.5*sin(a+.68);
  float tooth=pow(.5+.5*cos(32.*a),6.);
  float band=abs(r-1.124);
  float facet=1.-smoothstep(.012,.014+aa,abs(r-1.052));
  float pearl=1.-smoothstep(.034,.034+aa,length(vec2(r-1.127,.27*sin(4.*a))));
  vec3 metal=bronze*(.09+.14*shine+.82*facet+.77*tooth*step(.078,r-1.));
  metal+=bronze*(.2+shine)*(1.-smoothstep(0.,.017+aa,abs(band-.048)));
  metal+=glow*(.26*facet+1.83*pearl+.19*tooth);
  vec3 back=src.rgb*(1.-.54*exp(-13.*abs(r-1.22)))+glow*.115*exp(-8.*abs(r-1.19));
  vec3 color=mix(metal,back,smoothstep(1.2-aa,1.2+aa,r));
  if(r<=1.+aa){
    float j=portalJitter(gl_FragCoord.xy);
    vec2 slope=d/z;
    float gap=max(0.,1./max(.00001,inv)-t)*max(abs(ray.x),max(abs(ray.y),abs(ray.z)))*2.;
    vec3 surface;
    if(dark){
      vec4 f=nether(uv,grad,slope,j,gap,2.*length(ray)*t);
      surface=mix(src.rgb,f.rgb,f.a);
    }else{
      surface=firmament(pos*2.,d*t*2.,slope,j,lod);
      vec3 mist=textureLod(portalInk,point*(.23/radius)+slope*.24+seconds*.014,lod).rgb;
      surface+=vec3(.02,.29,.33)*pow(mist.r,2.)+vec3(.067,.047,.17)*mist.b;
    }
    float width=dark?.03125:.041665;
    float edge=mode.z*(dark?mode.y:mode.x)*smoothstep(0.,width,radius*(r-1.)+width);
    vec3 rim=dark?normalize(max(surface,vec3(.001)))*vec3(1.,1.,.8):vec3(.18,.5,.45);
    surface=mix(surface,rim*2.5,edge);
    color=mix(surface,color,smoothstep(1.-aa,1.+aa,r));
  }
  gl_FragColor.rgb=color;
}
`,T={CU:[1.839,1.37,-.145,-1,.222,.96],CR:[-2.29,1.53,4.48,2,.296,-.87],BSL:[-3.66,3.06,6.82,2,.625,1.23],PH:[3.916,1.31,.12,-1,.638,-.79]};function C(s){const[n,c,e,l,a,d]=T[s],i=new x(n,c,e),o=new x(Math.sin(l*Math.PI/2),0,Math.cos(l*Math.PI/2)),f=s==="PH"?4.09:4.64,t=i.clone().addScaledVector(o,a*f);return t.x+=o.z*d*a,t.z-=o.x*d*a,t.y+=a*.51,{center:i,normal:o,r:a,shot:{position:t.toArray(),target:i.toArray(),fov:47}}}function F(s,n,c){if(n==="PH")return s.set(0,+c.Portals_FANCY_NETHER_PORTAL,0,0);if(n==="BSL")return s.set(1,1,0,+c.Portals_PARALLAX_PORTAL);const e=c.Portals_SPECIAL_PORTAL_EFFECT;return s.set(e&1,e>>1,+c.Portals_PORTAL_EDGE_EFFECT,0)}function O(s){const n=s==="CR",c=A({CR:1842,CU:7204,BSL:3209,PH:1248}[s]),e=256,l=new Uint8Array(4*e*e),a=Float32Array.from({length:16384},()=>c()),d=t=>t*t*(3-2*t),i=(t,p,r)=>t+r*(p-t);function o(t,p,r){t*=r,p*=r;const v=Math.floor(t),m=Math.floor(p),g=d(t-v),u=h=>i(a[(v&r-1)+(h&r-1)*128],a[(v+1&r-1)+(h&r-1)*128],g);return i(u(m),u(m+1),d(p-m))}for(let t=0;t<e*e;t++){const p=n?4:1,r=Math.floor(t%e/p)*p/e,v=Math.floor(t/e/p)*p/e,m=r+.22*o(r,v,4),g=v+.23*o(v,r,4),u=.51*o(m,g,4)+.27*o(m,g,8)+.15*o(m,g,16)+.07*o(m,g,32),h=.5+.5*Math.cos(44*u+6.283185*r);l[t*4]=Math.min(255,16+238*u**2+118*h**5*u),l[t*4+1]=Math.round(255*o(r,v,n?32:128)**47),l[t*4+2]=Math.round(255*u),l[t*4+3]=255}const f=new P(l,e,e);return f.wrapS=f.wrapT=z,f.generateMipmaps=!0,f.minFilter=_,n||(f.magFilter=M),f.needsUpdate=!0,f}function S(s,n,c){const e=new y(1,1,{type:k,depthBuffer:!1}),l=O(n),a={frameMap:{value:null},depthMap:{value:s.rtND.texture},portalInk:{value:l},eyeWorld:{value:new w},lens:{value:new b},face:{value:c.normal},origin:{value:c.center},radius:{value:c.r},seconds:{value:0},mode:{value:new b}},d=new L({defines:{["PORTAL_"+n]:1},uniforms:a,fragmentShader:R,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",depthTest:!1,depthWrite:!1,toneMapped:!1});return{update(i,o){a.seconds.value=o,F(a.mode.value,n,i)},paint(i,o,f){const{width:t,height:p}=i.image,r=o.projectionMatrix.elements;return a.frameMap.value=i,a.lens.value.set(r[0],r[5],r[8],r[9]),a.eyeWorld.value.copy(o.matrixWorld),e.setSize(t,p),f.call(s,d,e),e.texture},dispose(){d.dispose(),l.dispose(),e.dispose()}}}function H(s,n){const c=C(n);let e;function l(){e==null||e.dispose(),e=null}return{shot:c.shot,dispose:l,get active(){return!!e},begin(a,d){if(!s.params.enabled||!a.enabled||!a.portalsActive)return l();e??(e=S(s,n,c)),e.update(a,d)},finish(a,d,i,o){const f=a.tComp.value;try{return a.tComp.value=e.paint(f,d,i),o()}finally{a.tComp.value=f}}}}export{O as portalInk,F as portalMode,C as portalMount,H as portalWindows};
