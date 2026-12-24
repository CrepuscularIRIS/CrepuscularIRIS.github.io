import{V as m,a1 as x,a2 as g,aa as A,a8 as y,a7 as b,a3 as M,a9 as k}from"./index-KLsOy6sE.js";import{l as C}from"./sceneHours-BmMCDglZ.js";const q=`
// Output coverage, angular response and the energy multiplier, in that order.
vec3 silver(float level,float alpha,float f,float d){
  float a=pow(alpha,1.-f);
  if(level>90.)return vec3(.99,1.,1.);
  if(level>60.){
    a=mix(a,1.,.7);
    return vec3(a,mix(f,1.,.5),1./a);
  }
  if(level>20.){
    a=mix(a,1.,.35);
    return vec3(a,mix(f,1.,.25),2./(a+1.));
  }
  float close=smoothstep(.5,4.,d);
  return vec3(mix(a*a,a,.5+.5*close),f,smoothstep(.3,1.8,d));
}
float bendScale(float focal,float d,float amount){
  return focal*amount/(1.37373871*max(8.,d));
}`,R=`
uniform sampler2D baseMap,depthMap,glassMap;
uniform mat4 eyeWorld,paneMatrix;
uniform vec4 lens,mode,sheet;
uniform vec3 centre,face;
uniform float clock;
uniform bool available;
`+q+`
float leadGrain(vec2 p){
  vec3 a=fract(p.xyx*vec3(.1031,.107,.091));
  a+=dot(a,a.yxz+31.32);
  return fract(a.z*(a.x+a.y));
}
float line(float d,float width,float aa){
  return 1.-smoothstep(width-aa,width+aa,abs(d));
}
vec3 mood(){
  return mix(vec3(1.,.94,.78)+sheet.z*vec3(.48,.04,-.17),vec3(.52,.72,1.14),sheet.w);
}
vec3 background(vec3 src,vec2 uv,vec2 delta,float planeDepth){
  vec2 hit=uv+delta;
  if(any(greaterThan(abs(hit-.5),vec2(.499))))return src;
  float inv=texture(depthMap,hit).a;
  return inv*planeDepth>1.?src:texture(baseMap,hit).rgb;
}
vec3 paneRay(vec2 uv){
  return mat3(eyeWorld)*vec3((uv*2.-1.+lens.zw)/lens.xy,-1.);
}

#if defined(GLASS_CU)||defined(GLASS_CR)||defined(GLASS_EP)
float tile(vec2 cell,vec2 count){
  if(any(lessThan(cell,vec2(0)))||any(greaterThanEqual(cell,count)))return -1.;
  vec2 edge=min(cell,count-1.-cell);
  if(edge.y<.5||edge.x<.5)return 1.;
#ifdef GLASS_CR
  if(mod(cell.x,5.)==1.&&edge.y<1.5)return 2.;
#elif defined(GLASS_CU)
  if(mod(cell.x,6.)<2.&&edge.y<1.5)return 2.;
#else
  if(mod(cell.x+floor(cell.y*.5),7.)<1.)return 2.;
#endif
  return 0.;
}
float leading(vec2 cell,vec2 count,vec2 q,float kind,float aa){
  vec2 signQ=sign(q),dist=.5-abs(q);
  vec2 seam=1.-smoothstep(vec2(.012-aa),vec2(.012+aa),dist);
  if(mode.z>.5){
    float x=tile(cell+vec2(signQ.x,0.),count);
    float y=tile(cell+vec2(0.,signQ.y),count);
    if(x==kind)seam.x=0.;
    if(y==kind)seam.y=0.;
    if(tile(cell+signQ,count)!=kind&&length(dist)<.023)return 1.;
  }
  return max(seam.x,seam.y);
}
vec3 glazing(vec3 src,vec2 uv,vec3 ray,float t,vec2 local){
  vec2 count=vec2(16,6);
#ifdef GLASS_EP
  count=sheet.y<1.?vec2(24,5):vec2(19,7);
#elif defined(GLASS_CR)
  count=vec2(22,6);
#endif
  vec2 coord=(local/sheet.xy+.5)*count;
  vec2 cell=floor(coord),q=fract(coord)-.5;
  float kind=tile(cell,count);
  float d=t*length(ray)*2.;
  float aa=clamp(.82*d*count.y/(sheet.y*lens.y*float(textureSize(baseMap,0).y)),.002,.11);
  float metal=leading(cell,count,q,kind,aa);
  if(kind==0.&&mode.x==0.&&metal==0.)return src;
  vec3 tandem=vec3(face.z,0.,-face.x);
  vec2 flute=vec2(.037*sin(local.x*135.)+.016*cos(local.y*38.),.032*cos(local.y*75.+local.x*4.));
  if(kind==1.&&mode.y>0.)flute=vec2(0.);
  vec3 micro=normalize(face+tandem*flute.x+vec3(0.,flute.y,0.));
  vec3 delta=(micro-face)*mat3(eyeWorld);
  vec2 offset=delta.xy*vec2(lens.x/lens.y,1.)*bendScale(lens.y,d,mode.w);
  if(dot(delta.xy,delta.xy)>.00001&&metal==0.){
    vec3 other=paneRay(uv+offset);
    float k=-dot(eyeWorld[3].xyz-centre,face)/min(-.00001,dot(other,face));
    vec3 at=eyeWorld[3].xyz+other*k-centre;
    vec2 dest=vec2(dot(at,tandem),at.y);
    if(all(lessThan(abs(dest),sheet.xy*.5)))src=background(src,uv,offset,k);
  }
  vec3 ink=vec3(.75,.8,.85);
  vec3 bronze=vec3(.62,.28,.094);
#ifdef GLASS_CR
  bronze=vec3(.14,.51,.39);
#elif defined(GLASS_CU)
  bronze=vec3(.108,.258,.464);
#endif
  vec3 tint=kind==1.?bronze*.6:kind==2.?bronze:ink;
  float f=pow(1.-clamp(dot(-normalize(ray),micro),0.,1.),2.);
  vec3 style=kind==1.?silver(mode.y,.41,f,d):silver(0.,kind==2.?.38:.25,f,d);
  vec4 projected=paneMatrix*vec4(eyeWorld[3].xyz+ray*t,1.);
  vec2 probe=projected.xy/max(.001,projected.w)*.5+.5;
  vec3 room=available?texture(glassMap,clamp(probe+flute*.09,.001,.999)).rgb:mood()*.08;
  float gleam=.13*pow(max(0.,cos(local.y*6.+local.x*3.)),28.);
  vec3 reflected=room+mood()*(.044+gleam);
  vec3 c=mix(src,src*tint*tint+tint*.085,style.x);
  c=mix(c,reflected,clamp((.045+.955*style.y)*style.z,0.,1.));
  if(kind==2.){
    float diamond=line(abs(q.x)+abs(q.y)-.31,.031,aa);
    c+=bronze*(diamond*.24+line(length(q)-.13,.013,aa)*.57);
  }
  vec3 lead=(.07+.35*max(0.,sin(18.*local.x+14.*local.y)))*mix(bronze,ink,.42);
  return mix(c,lead,metal);
}
#endif

#if defined(GLASS_BL)||defined(GLASS_PH)
// A hanging glass ornament has its own plane in front of the window.
// Its silhouette and the cord rotate about the suspension point together.
vec3 pendant(vec3 base,vec2 uv,vec3 ray,vec3 eye,float inv,float width){
  float phase=clock*1.14;
  float offset=.117;
  vec2 anchor=vec2(.15,.068);
#ifdef GLASS_PH
  offset=.21;
  anchor=vec2(0.);
#endif
  float t=(offset-dot(eye,face))/dot(ray,face);
  if(t<=0.||inv*t>1.)return base;
  vec3 p=eye+t*ray;
  vec2 q=vec2(dot(p,vec3(face.z,0.,-face.x)),p.y)-anchor;
  q.x+=.064*sin(phase)*(sheet.y*.5-anchor.y-q.y);
  float wire=line(q.x,.002,width)*step(.14,q.y)*step(q.y,sheet.y*.5-anchor.y);
  base=mix(base,vec3(.21,.16,.11),wire);
  q/=sheet.x;
  float r=length(q),angle=atan(q.y,q.x+.000001);
#ifdef GLASS_PH
  float radius=.311;
  float turn=angle+phase*.059;
  float spokes=line(sin(turn*8.),.029,.017)*smoothstep(.198,.227,r);
  float ring=line(r-.284,.006,.002)+line(r-.211,.003,.002);
  float route=line(q.y-.043*sin(q.x*15.),.015,.002)*step(r,.226);
  float station=line(length(q-vec2(.105,.043))-.033,.013,.002)+line(length(q+vec2(.105,.043))-.033,.013,.002);
  float mark=clamp(route+station+ring+spokes,0.,1.);
  float alpha=.34+.58*mark;
  if(r>radius||mode.x>.5&&leadGrain(gl_FragCoord.xy+floor(clock*19.))>alpha)return base;
  vec3 glass=mix(vec3(.036,.252,.39),vec3(.99,.76,.28),mark)*(.85+.15*cos(8.*turn));
  return glass*mood();
#else
  float petal=.068+.034*pow(cos(3.*angle+.1*sin(phase)),2.);
  if(r>petal)return base;
  float rim=line(r-petal,.002,.001);
  vec3 ink=mix(vec3(.06,.42,.39),vec3(.98,.43,.123),step(.45,cos(3.*angle)));
  float glint=line(r-.016,.003,.001)+rim;
  vec3 color=ink*(.58+.37*cos(angle*6.+phase*.37))+vec3(.61,.48,.27)*glint;
  if(mode.y<.5)return color;
  float power=.01+.09*pow(clamp(1.-length(t*ray)*2./128.,0.,1.),2.);
  vec2 shift=mode.z*.25*power*q*2.4;
  if(length(q+shift)<petal)base=background(base,uv,shift,t);
  return mix(base,color,.56+.38*clamp(glint,0.,1.));
#endif
}
#endif

#ifdef GLASS_BSL
vec3 tumbler(vec3 src,vec2 uv,vec3 eye,vec3 ray,float inv){
  float radius=sheet.x*.5,height=sheet.y;
  float a=dot(ray.xz,ray.xz),b=dot(ray.xz,eye.xz),c=dot(eye.xz,eye.xz)-radius*radius;
  float disc=b*b-a*c;
  // Contact ellipse on the bar, clipped by intervening objects.
  if(ray.y<-.001&&eye.y>0.){
    float k=-eye.y/ray.y;
    vec2 base=eye.xz+k*ray.xz;
    float r=length(base)/radius;
    if(k*inv<1.012&&r<1.68){
      float caustic=line(length((base-vec2(.017,.008))/radius)-.96,.015,.042);
      src*=1.-.62*(1.-smoothstep(.91,1.22,r));
      src+=mood()*caustic*max(.0,base.x/radius)*.32;
    }
  }
  if(disc<=0.||a<.000001)return src;
  vec2 bounds=(-b+vec2(-1.,1.)*sqrt(disc))/a;
  vec2 caps=(vec2(0.,height)-eye.y)/(abs(ray.y)<.000001?.000001:ray.y);
  float nearHit=max(bounds.x,min(caps.x,caps.y)),farHit=min(bounds.y,max(caps.x,caps.y));
  if(nearHit<=0.||farHit<nearHit||nearHit*inv>1.)return src;
  vec3 p=eye+ray*nearHit;
  float theta=atan(p.z,p.x+.000001);
  float liquid=.129+.0017*sin(74.*p.x+clock*2.);
  bool water=p.y<liquid&&p.y>.013;
  float cut=(1.-smoothstep(.08,.128,p.y))*smoothstep(.012,.025,p.y);
  float u=theta*7.63944,v=p.y*54.;
  float facet=abs(fract(u+v)-.5)+abs(fract(u-v)-.5);
  float etch=cut*line(facet-.52,.021,.024);
  float azimuth=theta+.065*sin(theta*24.)+cut*.18*(facet-.5);
  vec3 n=normalize(vec3(cos(azimuth),.039*sin(180.*p.y),sin(azimuth)));
  bool cap=nearHit>bounds.x;
  float rim=cap?smoothstep(radius-.005,radius-.002,length(p.xz)):line(p.y-height,.002,.0015);
  if(cap)n=vec3(0.,1.,0.);
  float window=(farHit-nearHit)*length(ray);
  // The ray can cross the free surface after entering through clear glass.
  float surface=(liquid-eye.y)/(abs(ray.y)<.00001?.00001:ray.y);
  vec2 wetPoint=eye.xz+surface*ray.xz;
  float wetEdge=length(wetPoint)/radius;
  bool pool=surface>nearHit&&surface<farHit&&wetEdge<.968;
  float f=pow(clamp(1.-abs(dot(n,normalize(ray))),0.,1.),3.);
  float band=line(p.y-liquid,.0014,.0009)+line(p.y-.013,.002,.001);
  vec3 color=water?vec3(.079,.371,.446):vec3(.46,.427,.583);
  vec3 sparkle=mood()*(rim+.46*band+.76*pow(abs(cos(azimuth*3.)),19.));
  float foot=1.-smoothstep(.009,.017,p.y);
  float backRim=line(eye.y+farHit*ray.y-height,.001,.001)*float(!cap);
  sparkle+=vec3(.32,.86,1.)*(.22*etch+.35*foot+.41*backRim);
  if(pool){
    float wave=cos(235.*length(wetPoint)+clock*1.45);
    sparkle+=vec3(.64,.92,1.)*(.19+.51*line(wetEdge-.92,.021,.02)+.071*wave);
    color=mix(color,vec3(.07,.24,.35),.65);
  }
  color+=sparkle;
  float alpha=clamp(.102+f*.56+rim*.43+band*.31+(water?.17:0.)+.21*etch+.29*foot+.28*backRim+.22*float(pool),0.,.94);
  if(mode.x>=2.||((water||pool)&&mode.x==1.)){
    vec2 slope=(n*mat3(eyeWorld)).xy*.51;
    vec2 shift=slope*lens.xy/(1.37*max(8.,length(ray)*nearHit*2.));
    vec3 other=paneRay(uv+shift);
    float u=dot(other.xz,eye.xz);
    float otherA=dot(other.xz,other.xz),disc2=u*u-otherA*c;
    if(disc2>0.&&otherA>.000001&&window>.006){
      float s=(-u-sqrt(disc2))/otherA;
      float y=eye.y+other.y*s;
      if(y>=0.&&y<=height&&(mode.x>=2.||y<=liquid))src=background(src,uv,shift,nearHit);
    }
  }
  float shine=mix(alpha,1.,f);
  float highlight=f*(mode.y==0.?pow(shine,2.2):shine);
  vec3 blend=mode.y==0.?pow(mix(sqrt(max(vec3(0.),src)),sqrt(color),alpha),vec3(2.)):mix(src,color,alpha);
  return blend+sparkle*highlight*.64;
}
#endif

void main(){
  ivec2 pixel=ivec2(gl_FragCoord.xy);
  vec4 src=texelFetch(baseMap,pixel,0);
  gl_FragColor=src;
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(baseMap,0));
  vec3 ray=paneRay(uv),eye=eyeWorld[3].xyz-centre;
  float inv=texelFetch(depthMap,pixel,0).a;
#ifdef GLASS_BSL
  gl_FragColor.rgb=tumbler(src.rgb,uv,eye,ray,inv);
#else
  float z=dot(ray,face);
  if(z>=-.001)return;
  float t=-dot(eye,face)/z;
  if(t<=0.)return;
  vec3 pos=eye+ray*t;
  vec2 local=vec2(dot(pos,vec3(face.z,0.,-face.x)),pos.y);
  bool inside=all(lessThan(abs(local),sheet.xy*.5))&&inv*t<=1.;
  vec3 color=src.rgb;
#if defined(GLASS_BL)||defined(GLASS_PH)
  float width=max(.0004,t/(lens.y*float(textureSize(baseMap,0).y)));
#ifdef GLASS_BL
  if(inside&&mode.x>.5){
    vec2 normal=.029*vec2(sin(79.*local.x),cos(43.*local.y+3.*sin(local.x*16.)));
    float fade=clamp(1.-t*length(ray)/64.,0.,1.);
    vec2 shift=mode.z*normal*mix(.01,.1,fade*fade);
    if(all(lessThan(abs(local)+abs(shift)*t*2.,sheet.xy*.5)))color=background(color,uv,shift,t);
    vec2 dist=sheet.xy*.5-abs(local);
    float ledge=1.-smoothstep(.012-width,.012+width,min(dist.x,dist.y));
    float screw=1.-smoothstep(.012-width,.012+width,length(dist-.038));
    float sheen=pow(max(0.,cos(7.*local.x+4.*local.y)),34.);
    color=mix(color,vec3(.22,.46,.58),.056+.081*sheen);
    color=mix(color,vec3(.06,.094,.116)+.16*mood()*sheen,ledge);
    color=mix(color,vec3(.24,.27,.31)+.31*mood()*sheen,screw);
  }
#endif
  color=pendant(color,uv,ray,eye,inv,width);
#else
  if(inside)color=glazing(color,uv,ray,t,local);
#endif
  gl_FragColor.rgb=color;
#endif
}
`,T={EP:[3.73,1.535,3.79,6.94,.87,-1,-.64,1.61,54],cafeNight:[1.75,1.29,-.05,8.06,1.9,0,1.19,2.6,55],CU:[2.3,1.65,-5.67,6.56,1.37,0,-1.04,2.32,52],CR:[-.08,1.635,3.875,6.5,1.31,1,1.03,2.13,51],BL:[-4.38,1.35,6.4,2.16,1.56,1,.27,1.67,53],PH:[4.92,2.21,1.82,1.8,1.66,-1,-.46,2.26,55],BSL:[1.34,1.1,2,.14,.212,0,-.145,.51,38]};function E(a,l){const[n,t,v,o,u,e,f,h,d]=T[a==="EP"&&l?"cafeNight":a],r=new m(n,t,v),i=new m(e,0,1-Math.abs(e)),c=r.clone().addScaledVector(i,h);c.x+=f*i.z,c.z-=f*i.x;const p=r.clone();return a==="BSL"?(c.y+=.189,p.y+=.105):c.y+=a==="PH"?-.57:.076,{center:r,normal:i,width:o,height:u,shot:{position:c.toArray(),target:p.toArray(),fov:d}}}function G(a,l){switch(a){case"BSL":return[l.Leadlight_REFRACTION,l.Leadlight_ALPHA_BLEND,0,0];case"PH":return[+l.Leadlight_DITHERED_TRANSLUCENCY_FALLBACK,0,0,0];case"BL":return[+l.Leadlight_FORCE_TRANSLUCENT_GLASS,+l.Leadlight_TRANSLUCENT_ENTITIES,+l.Leadlight_Refraction,0];default:return[+l.Leadlight_FANCY_GLASS,l.Leadlight_MIRROR_TINTED_GLASS,+l.Leadlight_CONNECTED_GLASS_EFFECT,a==="EP"?l.Leadlight_BETTER_LABPBR_REFRACTIONS*.01:0]}}function H(a,{center:l,normal:n},t,v){a.updateWorldMatrix(!0,!1),a.getWorldPosition(t.position);const o=t.position.clone().sub(l).dot(n);if(o<.025)return!1;t.position.addScaledVector(n,-2*o);const u=a.getWorldDirection(new m).reflect(n).add(t.position);t.up.set(0,1,0).transformDirection(a.matrixWorld).reflect(n),t.lookAt(u),t.near=a.near,t.far=a.far,t.updateMatrixWorld();const e=t.projectionMatrix.copy(a.projectionMatrix).elements;e[8]*=-1,v.multiplyMatrices(t.projectionMatrix,t.matrixWorldInverse);const f=new k().setFromNormalAndCoplanarPoint(n,l).applyMatrix4(t.matrixWorldInverse),{x:h,y:d,z:r}=f.normal,i=new y(h,d,r,f.constant),p=new y((Math.sign(h)+e[8])/e[0],(Math.sign(d)+e[9])/e[5],-1,(1+e[10])/e[14]).dot(i);return p<=1e-5?!1:(i.multiplyScalar(2/p),e[2]=i.x,e[6]=i.y,e[10]=i.z+1,e[14]=i.w,t.projectionMatrixInverse.copy(t.projectionMatrix).invert(),!0)}function P(a,l,n,t){const v=new x(1,1,{type:g,depthBuffer:!1}),o=["EP","CU","CR"].includes(n)?new x(1,1,{type:g}):null,u=new A,e={baseMap:{value:null},depthMap:{value:a.rtND.texture},glassMap:{value:(o==null?void 0:o.texture)??null},eyeWorld:{value:new b},lens:{value:new y},paneMatrix:{value:new b},centre:{value:t.center},face:{value:t.normal},mode:{value:new y},sheet:{value:new y(t.width,t.height,0,0)},clock:{value:0},available:{value:!1}},f=new M({uniforms:e,defines:{["GLASS_"+n]:1},depthTest:!1,depthWrite:!1,toneMapped:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:R});function h(d,r,i,c){const p=C(i.profile,i.current.minute);if(e.clock.value=c,e.sheet.value.z=p.warm,e.sheet.value.w=p.night,e.mode.value.fromArray(G(n,d)),!o||(e.available.value=H(r,t,u,e.paneMatrix.value),!e.available.value))return;const s=a.r,w=s.getRenderTarget(),S=s.shadowMap.autoUpdate,z=s.xr.enabled,L=r.visible,_=s.autoClear;o.setSize(Math.max(1,Math.ceil(a.w*.5)),Math.max(1,Math.ceil(a.h*.5)));try{s.shadowMap.autoUpdate=!1,s.xr.enabled=!1,s.autoClear=!0,r.visible=!1,s.setRenderTarget(o),s.render(l,u)}finally{s.setRenderTarget(w),r.visible=L,s.autoClear=_,s.xr.enabled=z,s.shadowMap.autoUpdate=S}}return{update:h,paint(d,r,i){v.setSize(d.image.width,d.image.height),e.baseMap.value=d;const c=r.projectionMatrix.elements;return e.lens.value.set(c[0],c[5],c[8],c[9]),e.eyeWorld.value.copy(r.matrixWorld),i.call(a,f,v),v.texture},dispose(){o==null||o.dispose(),v.dispose(),f.dispose()}}}function N(a,l,n,t){const v=E(n,t);let o;function u(){o==null||o.dispose(),o=null}return{shot:v.shot,dispose:u,get active(){return!!o},begin(e,...f){if(!e.enabled||!e.leadlightActive||!a.params.enabled)return u();o??(o=P(a,l,n,v)),o.update(e,...f)},finish(e,f,h,d){const r=e.tComp.value;try{return e.tComp.value=o.paint(r,f,h),d()}finally{e.tComp.value=r}}}}export{N as artGlass,H as glassCamera,E as glassMount,G as glassSettings};
