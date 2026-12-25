import{a4 as R,aI as oe,B as ie,a8 as K,a1 as pe,ag as E,a7 as I,n as Z,ad as V,as as he,a6 as ue,v as Y,ah as me,a$ as ge,V as F,b2 as Q,a2 as xe,aU as J,dl as ye,a9 as C,ev as ke,ew as we,w as re,ex as be,aV as Me,R as ze,L as Se,q as Te}from"./index-wv5RTnng.js";import{l as Le,a as Ae}from"./sceneHours-BmMCDglZ.js";function _e(e,r){let d=7803;const n=()=>(d=Math.imul(d,1664525)+1013904223>>>0)/4294967296,o=[];function l(s,g,m,p,u,x){o.push(new K().makeScale(p,u,x).setPosition(s,g+u*.5,m))}for(const s of[-1,1])for(let g=0;g<(r?1:3);g++){let m=g===0?10:s<0?31:43;for(;m<315;){const p=(g===0?9:13)+n()*(g===0?8:17),u=s*(m+p/2),x=[-130.5,-163,-233][g]-n()*[.8,14,50][g],M=Math.abs(u-6.3-(x+4.3)*.33)<p*.55+.12*-x,t=M?3.5+n()*1.4:g===0?4+n()*6:g===1?8+n()*17:13+n()*29,i=g===0?6:14+n()*13;if(l(u,0,x,p,t,i),l(u,t,x,p+.4,.38,i+.5),!M&&n()>.23&&l(u+.13*p,t+.38,x,p*.41,1.6+g*1.54,i*.47),g===0){l(u,2.9,x+i/2+.46,p*.94,.24,1.28);for(let h=0;h<4;h++)l(u+p*(h/3-.5)*.9,0,x+i/2+.88,.19,2.9,.2)}else{const h=g===1?3:5;for(let k=1;k<h;k++)l(u+p*(k/h-.5),0,x+i/2,p*.026,t,.52);!M&&n()>.55&&l(u+.12*p,t,x,.25,7+g*2,.22)}m+=p+n()*(g===0?3:7)+.72}}const v=new R({uniforms:{uTwilight:e.uTwilight,uHorizon:e.uHorizon,uSunDir:e.uSunDir},vertexShader:`
    varying vec3 quayPosition,quayFace,quaySize;
    varying float quaySeed;
    void main(){
      vec4 w=instanceMatrix*vec4(position,1.);
      quayPosition=w.xyz;
      quayFace=normal;
      quaySize=vec3(instanceMatrix[0].x,instanceMatrix[1].y,instanceMatrix[2].z);
      quaySeed=fract(instanceMatrix[3].x*.713);
      gl_Position=projectionMatrix*viewMatrix*w;
    }`,fragmentShader:`
    varying vec3 quayPosition,quayFace,quaySize;
    varying float quaySeed;
    uniform vec4 uTwilight;
    uniform vec3 uSunDir,uHorizon;
    void main(){
      float day=uTwilight.w,dusk=uTwilight.x;
      float lit=clamp(dot(quayFace,uSunDir),0.,1.);
      float depth=-quayPosition.z;
      vec3 stone=mix(vec3(.078,.105,.136),vec3(.38,.30,.21),quaySeed);
      vec3 col=stone*(.056+day*(.49+.46*lit))+lit*dusk*vec3(.56,.23,.06);
      if(abs(quayFace.y)<.1&&min(quaySize.x,quaySize.y)>2.7){
        bool shop=depth<138.;
        vec2 cell=vec2(abs(quayFace.x)>.5?quayPosition.z:quayPosition.x,quayPosition.y);
        cell/=vec2(1.32+quaySeed,shop?3.1:3.);
        vec2 edge=abs(fract(cell)-.5);
        vec2 width=max(vec2(.01),fwidth(cell)*.5);
        vec2 cover=1.-smoothstep(vec2(.345,.28)-width,vec2(.345,.28)+width,edge);
        vec3 hash=fract(vec3(floor(cell),quaySeed*35.)*vec3(.1031,.103,.0973));
        hash+=dot(hash,hash.yzx+33.33);
        float shade=fract((hash.x+hash.y)*hash.z);
        vec3 glass=mix(vec3(.005,.017,.028),vec3(.15,.27,.34),day*(.3+.6*shade));
        float open=step(shop?.61:.78,shade);
        vec3 lamp=mix(vec3(1.7,.69,.18),vec3(.37,.65,1.12),step(.89,shade));
        glass+=lamp*(.3+.46*quaySeed)*open*clamp(1.-day+.41*dusk+.06,.0,1.);
        col=mix(col,glass,cover.x*cover.y);
      }
      float haze=smoothstep(119.,335.,depth);
      gl_FragColor=vec4(mix(col,uHorizon,.48*haze),1.);
    }`}),a=new oe(new ie,v,o.length);return a.name="Lake promenade",o.forEach((s,g)=>a.setMatrixAt(g,s)),{mesh:a,dispose(){a.removeFromParent(),a.dispose(),a.geometry.dispose(),v.dispose()}}}const Re=`
uniform float lakeShoal;
bool lakeFish(vec3 start,vec3 ray,inout float travel,inout vec3 colour){
  if(lakeShoal<.5)return false;
  float test=clamp(dot(vec3(5.6,-1.92,-9.8)-start,ray),0.,travel);
  if(distance(start+ray*test,vec3(5.6,-1.92,-9.8))>3.9)return false;
  bool hit=false;
  float time=lakeRipple.w;
  for(int i=0;i<10;i++){
    float j=float(i);
    float phase=j*3.8197;
    float size=.72+.36*fract(j*.419);
    float heading=i<7?1.:-1.;
    float beat=sin(time*8.3+phase);
    // Travel around a narrow ellipse. The body turns along the tangent,
    // including the two ends where a fixed heading would swim backwards.
    float theta=.24*time+.18*j;
    vec3 c=vec3(5.6+heading*(1.17*sin(j*4.3)+1.38*sin(theta)),
                -1.96+.22*cos(phase)+.09*sin(phase+time),
                -9.4-.19*j+.38*cos(theta));
    vec2 forward=normalize(vec2(heading*1.38*cos(theta),-.38*sin(theta)));
    mat2 axes=mat2(forward.x,-forward.y,forward.y,forward.x);
    vec3 o=start-c,direction=ray;
    o.xz=axes*o.xz;
    direction.xz=axes*ray.xz;
    float side=abs(direction.z)<.00001?-1.:-o.z/direction.z;
    float tailWave=beat*.022;
    vec2 local=(o.xy+side*direction.xy)/size;
    if(side>0.&&side<travel&&local.x<-.082&&local.x>-.165){
      float s=(-local.x-.082)/.083;
      float r=abs(local.y-s*tailWave);
      if(r<.009+.032*s&&r>.117*(s-.77)){
        travel=side;
        colour=vec3(.24,.144,.064);
        hit=true;
      }
    }
    vec3 scale=vec3(.108,.036,.029)*size;
    vec3 at=o/scale,d=direction/scale;
    float a=dot(d,d),b=dot(at,d);
    float t=-b/a;
    vec3 foot=at+t*d;
    float h=1.-dot(foot,foot);
    if(h<=0.)continue;
    t-=sqrt(h/a);
    if(t<=0.||t>=travel)continue;
    vec3 n=at+t*d;
    vec3 normal=normalize(n/scale);
    normal.xz=normal.xz*axes;
    float shine=pow(max(0.,dot(normal,normalize(lakeKey()-ray))),17.);
    vec3 silver=mix(vec3(.65,.76,.73),vec3(.032,.105,.112),smoothstep(-.4,.74,n.y));
    silver+=vec3(.34,.25,.14)*exp(-110.*n.y*n.y);
    float eye=length(vec2(n.x-.63,(n.y-.16)*.35));
    if(eye<.093)silver=eye<.059?vec3(.007):vec3(.64,.41,.15);
    colour=(silver*(.48+.5*max(0.,dot(lakeKey(),normal)))+shine)*(.11+.89*uTwilight.w);
    travel=t;
    hit=true;
  }
  return hit;
}
`,le=`
uniform vec4 lakePhase,lakeMotion;
float lakeEdge(vec2 p){
  return min(-3.6-p.y,124.5+p.y);
}
vec3 lakeSwell(vec2 p){
  float shoal=smoothstep(0.,8.,lakeEdge(p))*(1.-smoothstep(23.,54.,length(p)));
  vec2 k=vec2(.14,.07),l=vec2(.10,.20);
  vec2 phi=6.2831853*(vec2(dot(p,k),dot(p,l))+lakePhase.xy);
  return shoal*lakeMotion.x*vec3(6.2831853*(k*cos(phi.x)+l*cos(phi.y)),sin(phi.x)+sin(phi.y));
}
`,De=`
${le}
varying vec3 vWorld;
void main(){
  vWorld=(modelMatrix*vec4(position,1.)).xyz;
  vWorld.y+=lakeSwell(vWorld.xz).z;
  gl_Position=projectionMatrix*viewMatrix*vec4(vWorld,1.);
}
`,ne=`
${le}
uniform sampler2D lakeMap;
uniform vec4 lakeRipple,lakeLight,lakeColour,lakeTint;
uniform float lakeDensity;
float lakeHeight(vec2 p,vec2 offset){
  vec2 shift=offset/256.;
  vec4 large=texture2D(lakeMap,p/256.-lakePhase.z+shift);
  vec4 small=texture2D(lakeMap,p/(lakeMotion.y<1.5?48.:96.)+lakePhase.w+shift);
  vec2 pair=lakeMotion.y<1.5?vec2(large.g,small.g):vec2(large.r*large.r,small.r*small.r);
  return mix(pair.x,pair.y,lakeMotion.z);
}
vec2 lakeSlope(vec2 p,vec3 eye,float distanceToEye){
  if(lakeMotion.y<.5)return vec2(0.);
  if(lakeMotion.y>2.5)return (texture2D(lakeMap,p/12.).ba-.5)*.042;
  vec2 q=p;
  if(lakeRipple.z>0.)q=floor(q*lakeRipple.z)/lakeRipple.z;
  if(lakeRipple.y>.5){
    for(int i=0;i<4;i++){
      float h=.25-1.25*lakeHeight(q,vec2(0.))*lakeRipple.x;
      q+=h*eye.xz/max(1.,distanceToEye);
    }
  }
  vec2 d=vec2(lakeMotion.w,0.);
  vec2 dh=vec2(lakeHeight(q,d)-lakeHeight(q,-d),lakeHeight(q,d.yx)-lakeHeight(q,-d.yx));
  float strength=.35*(1.-pow(1.-clamp(abs(eye.y),0.,1.),8.));
  return dh*(.31*strength*lakeRipple.x/d.x);
}
vec2 limitedLakeSlope(vec2 horizontal,vec2 p,vec3 eye,float range,float shelter){
  vec2 slope=horizontal+(lakeSwell(p).xy+lakeSlope(p,eye,range))*shelter;
  return slope*min(1.,uWaveLimits.x*shelter/max(.00001,length(slope)));
}
// The same pair of height bands feeds the caustic footprint at the
// sunward intersection. Geometry relief and optical gain are independent.
float lakeFocus(vec2 p){
  if(lakeLight.y<=0.||lakeMotion.y<.5||lakeMotion.y>2.5)return 0.;
  vec2 d=vec2(lakeMotion.w+.2,0.);
  float centre=lakeHeight(p,vec2(0.));
  vec2 f=vec2(lakeHeight(p,d),lakeHeight(p,d.yx))-centre;
  vec2 b=vec2(lakeHeight(p,-d),lakeHeight(p,-d.yx))-centre;
  float gain=lakeLight.y/d.x;
  float x=max(0.,-dot(f,b))*gain*gain*(lakeMotion.y<1.5?48.:24.);
  // Thin caustic folds at converging ridges retain contrast as ripples overlap.
  float fold=1.-smoothstep(.004,.066,abs(centre-.463));
  x+=fold*fold*lakeLight.y*.84;
  return x*inversesqrt(1.+x*x/9.);
}
vec4 lakePaint(vec2 p){
  vec2 pattern=texture2D(lakeMap,p/15.+vec2(lakePhase.z,-lakePhase.z)).rg;
  vec3 stain=vec3(.19,.59,.62);
  vec3 dye=lakeColour.rgb*lakeColour.w*lakeColour.w;
  vec3 pigment=dye*dye;
  float grain=.39+.47*pattern.r+.24*pattern.g;
  if(lakeTint.x==1.)pigment=pow(stain,vec3(2.2))*grain*lakeTint.y*lakeTint.y;
  if(lakeTint.x==2.)pigment*=grain*3.4641;
  if(lakeTint.x==3.)pigment=stain*stain*lakeTint.y*lakeTint.y;
  float alpha=lakeTint.z<0.?pow(.32+.43*pattern.g,-lakeTint.z):lakeTint.z;
  return vec4(pigment,alpha);
}
float lakeDepth(vec2 p){
  float edge=max(0.,lakeEdge(p));
  return 1.18+.125*min(28.,edge)+.27*vn(p*.6)+.07*vn(p*2.6);
}
vec3 lakeKey(){
  return normalize(mix(uMoonDir,uSunDir,step(0.,uSunDir.y))+vec3(.0001));
}
vec3 lakeFog(vec3 col,vec3 pigment,float path,bool dive){
  if(!dive&&lakeLight.z<.5)return col;
  vec3 tint=pigment;
  if(mod(lakeTint.x,2.)>.5&&dive)tint=.125*vec3(.035,.39,.45);
  if(lakeTint.x==2.){
    vec3 dye=lakeColour.rgb*lakeColour.w*lakeColour.w;
    tint=dye*dye;
  }
  vec3 light=mix(vec3(.072,.14,.27),vec3(1.04,1.,.96),uTwilight.w);
  vec3 source=tint*lakeTint.w*lakeTint.w*sqrt(light*length(light));
  return mix(source,col,exp(-path*lakeDensity/32.));
}
${Re}
// Curved gravel faces and pale sand follow the same bank profile from
// both sides of the waterline. A projected sun sample lights each face.
vec3 lakeBed(vec2 p,float depth,vec4 paint){
  vec3 key=lakeKey();
  vec2 castPos=p+depth*key.xz*.86;
  vec2 rock=texture2D(lakeMap,p/10.).gr;
  float edge=smoothstep(.12,.68,rock.x);
  float silt=vn(p*.71+.6*vn(p*3.4));
  vec3 colour=mix(vec3(.39,.28,.133),vec3(.125,.21,.122),smoothstep(.3,.68,silt));
  colour*=.46+rock.y*.83+.3*vn(p*70.);
  float ridge=sin(27.*p.y+4.*vn(p*1.4)+3.*sin(2.8*p.x));
  colour*=(1.12-.46*edge)*(.94+.12*ridge);
  colour*=vec3(.72,.86,1.19);
  vec3 filterCol=vec3(1.);
  if(lakeLight.x>.5){
    vec3 dye=lakeColour.rgb;
    if(mod(lakeTint.x,2.)>.5)dye=vec3(.19,.59,.62);
    filterCol=mix(filterCol,sqrt(dye),1.-pow(1.-paint.a,1.5))*(1.-pow(paint.a,96.));
  }
  float focus=lakeFocus(castPos);
  float flux=.075+.925*uTwilight.w;
  vec3 direct=mix(vec3(.46,.64,1.),vec3(1.,.95,.79),uTwilight.w);
  return colour*flux*(.26+direct*filterCol*(.68+1.32*focus));
}
// The bed, shoal, silt and the view back into air all stop at the
// first solid bank. Use a vertical stone coordinate there to avoid
// stretching a single row of gravel up the entire wall.
float lakeWallDistance(vec3 start,vec3 ray){
  if(abs(ray.z)<.000001)return 1.e6;
  float bank=ray.z>0.?-3.6:-124.5;
  return max(0.,(bank-start.z)/ray.z);
}
vec3 lakeBottom(vec3 start,vec3 ray,out float travel){
  float depth=lakeDepth(start.xz);
  float wall=lakeWallDistance(start,ray);
  travel=0.;
  for(int i=0;i<4;i++){
    travel=clamp((start.y+1.1+depth)/max(.001,-ray.y),0.,min(wall,82.));
    depth=lakeDepth(start.xz+travel*ray.xz);
  }
  vec2 hit=start.xz+travel*ray.xz;
  hit.y=clamp(hit.y,-124.5,-3.6);
  vec3 bed;
  if(travel>=wall){
    float h=max(0.,-1.1-start.y-ray.y*travel);
    vec2 stone=vec2(hit.x,h)*vec2(1.2,2.8);
    vec2 grit=textureLod(lakeMap,vec2(hit.x,h)*.34,0.).rg;
    stone+=.043*(grit-.5);
    stone.x+=.5*mod(floor(stone.y),2.);
    vec2 joint=smoothstep(vec2(.0),vec2(.038,.082),.5-abs(fract(stone)-.5));
    float shade=.42+.34*joint.x*joint.y+.17*vn(floor(stone));
    float algae=smoothstep(.45,.84,.38*h+.67*grit.x+.42*vn(vec2(hit.x,h)*3.7));
    vec3 face=mix(vec3(.23,.22,.18),vec3(.058,.135,.047),algae)*(.59+.86*grit.y);
    float focus=lakeFocus(hit+h*lakeKey().xz*.86);
    bed=face*shade*(.1+.9*uTwilight.w)*(1.+.75*focus)*exp(-.3*h);
  }else{
    bed=lakeBed(hit,depth,lakePaint(hit));
  }
  lakeFish(start,ray,travel,bed);
  return bed;
}
vec3 lakeThrough(vec3 start,vec3 V,vec3 normal,vec3 body){
  vec4 paint=lakePaint(start.xz);
  float path;
  vec3 bed=lakeBottom(start,refract(-V,normal,.7502),path);
  vec3 trans=waterTransfer(bed,body,path);
  vec3 farWater=body*mix(.46,1.,uTwilight.w);
  trans=mix(trans,farWater,smoothstep(12.,52.,length(start-cameraPosition)));
  vec3 fog=lakeFog(trans,paint.rgb,path,false);
  return mix(fog,paint.rgb*mix(.16,1.55,uTwilight.w),paint.a);
}
`,U=`void main(){
    vec3 diff=cameraPosition-vWorld;`;function j(e,r,d){if(!e.includes(r))throw Error("Lake stage missing: "+r);return e.replace(r,d)}function Pe(e){const r=j(e,U,ne+U),d=j(r,"vec2 slope=waves.xy;","vec2 slope=limitedLakeSlope(waves.xy,vWorld.xz,V,dist,exposure);");return j(d,"body=waterTransfer(body,uBody,depth/sqrt(1.-.5628*(1.-cosV*cosV)));","body=lakeThrough(vWorld,V,n,body);")}const Ce=`
varying vec3 vWorld;
void main(){
  gl_Position=vec4(position.xy,0.,1.);
  vWorld=position;
}
`,Fe=`
uniform mat4 lakeProjection;
vec3 lakeTravel(vec3 rgb,vec3 dye,float t){
  return lakeFog(waterTransfer(rgb,dye,t),dye,t,true);
}
void main(){
  vec2 uv=vWorld.xy*.5+.5;
  if(lakeLight.w>.5){
    vec2 offset=vec2(cos(32.*uv.y+lakeRipple.w*3.),sin(32.*uv.x+lakeRipple.w*1.7))*.0005;
    vec2 edge=min(uv+offset,1.-uv-offset);
    if(min(edge.x,edge.y)>0.)uv+=offset;
  }
  vec3 ray=normalize((lakeProjection*vec4(uv*2.-1.,1.,1.)).xyz*mat3(viewMatrix));
  vec3 eye=cameraPosition;
  vec3 pigment=lakePaint(eye.xz).rgb;
  float reach;
  vec3 floorLight=lakeBottom(eye,ray,reach);
  vec3 col=lakeTravel(floorLight,pigment,reach);
  if(ray.y>.001){
    float lengthToWater=-1.1-eye.y;
    float dist=lengthToWater/ray.y;
    for(int j=0;j<3;j++){
      vec2 q=eye.xz+dist*ray.xz;
      dist=(lengthToWater+lakeSwell(q).z)/ray.y;
    }
    if(dist>0.&&dist<lakeWallDistance(eye,ray)){
      vec3 hit=eye+ray*dist;
      float shelter=mix(.32,1.,smoothstep(0.,8.,lakeEdge(hit.xz)));
      vec2 slope=limitedLakeSlope(windSea(hit.xz,shelter).xy,hit.xz,-ray,dist,shelter);
      vec3 inward=normalize(vec3(slope.x,-1.,slope.y));
      vec3 refracted=refract(ray,inward,1.333);
      vec3 reflected=reflect(ray,inward);
      float returnPath;
      vec3 bounce=lakeBottom(hit,reflected,returnPath);
      vec3 lower=lakeTravel(bounce,pigment,returnPath);
      float window=smoothstep(0.,.18,refracted.y);
      vec3 above=coastSky(normalize(vec3(refracted.x,max(.01,refracted.y),refracted.z)));
      float fresnel=.021+.979*pow(clamp(1.-refracted.y,0.,1.),5.);
      vec3 interfaceLight=mix(lower,above,(1.-fresnel)*window);
      lakeFish(eye,ray,dist,interfaceLight);
      col=mix(col,lakeTravel(interfaceLight,pigment,dist),smoothstep(.001,.045,ray.y));
      reach=dist;
    }
  }
  // Integrate suspended silt in the moving sunbeams, stopping at the
  // interface or the bed. The light field is fixed in world coordinates.
  vec3 key=lakeKey();
  float len=min(14.,reach),shaft=0.;
  for(int i=0;i<28;i++){
    float t=(float(i)+.5)*len/28.;
    vec3 point=eye+ray*t;
    vec2 projected=point.xz+max(0.,-1.1-point.y)*key.xz*.86;
    vec2 uvLight=projected/14.+lakePhase.w;
    float light=texture2D(lakeMap,uvLight).g;
    float stripe=pow(max(0.,1.-light),4.);
    shaft+=stripe*exp(-.32*t);
  }
  col+=vec3(.32,.88,.83)*shaft*len*.0055*(.07+.93*uTwilight.w)*(.62+max(0.,dot(ray,key)));
  gl_FragColor=vec4(col,1.);
}
`;function Ee(e){return j(e,U,ne+`void lakeAbove(){
    vec3 diff=cameraPosition-vWorld;`)+Fe}const $=[8.15,-1.1,-9.7],Oe={position:[8.48,.13,-8.23],target:[8.07,-.458,-9.74],fov:54},G=`
varying vec3 here,localPoint,face;
void main(){
  vec4 world=modelMatrix*vec4(position,1.);
  here=world.xyz;
  localPoint=position;
  face=normalMatrix*normal*mat3(viewMatrix);
  gl_Position=projectionMatrix*viewMatrix*world;
}
`,We=`
varying vec3 localPoint,here,face;
uniform vec3 raftCentre,uHorizon,uSunDir;
uniform vec4 uTwilight;
void main(){
  vec3 p=here-raftCentre;
  vec2 st=localPoint.xz;
  float cut=fract(sin(floor(p.x/.184+.5)*131.)*452.38);
  float line=st.x+.034*sin(st.y*11.+cut*12.)+.009*sin(st.y*32.+st.x*4.);
  float grain=.5+.5*sin(line*126.+sin(line*47.+st.y*8.)*1.7+cut);
  float seam=smoothstep(.47,.5,abs(st.x));
  float wet=smoothstep(.27,.48,abs(st.y));
  vec3 oak=mix(vec3(.102,.036,.013),vec3(.225,.083,.035),cut*.62+.38*grain);
  vec3 key=normalize(uSunDir);
  vec3 col=oak*(.16+.56*uTwilight.w+.21*max(.0,dot(key,normalize(face))));
  vec3 view=normalize(cameraPosition-here);
  for(int i=-1;i<=1;i+=2){
    vec3 to=vec3(float(i)*.77,.87,-.39)-p;
    float lobe=pow(max(.0,dot(view,reflect(-normalize(to),vec3(.0,1.,.0)))),19.);
    col+=(oak*.68+lobe*(.06+.25*wet))*vec3(1.,.59,.32)/(.27+dot(to,to));
  }
  col*=.45+.55*smoothstep(.19,.45,length(p.xz));
  col+=uHorizon*.13*wet*pow(1.-abs(view.y),2.);
  gl_FragColor=vec4(col*(1.-.5*seam),1.);
}
`,Ie=`
varying vec3 here,localPoint,face;
uniform vec3 uHorizon,uSunDir,uSunColor;
uniform vec4 uTwilight;
void main(){
  vec3 view=normalize(cameraPosition-here);
  vec3 n=normalize(face)*(gl_FrontFacing?1.:-1.);
  float h=localPoint.y,a=atan(localPoint.z,localPoint.x);
  float seam=sin(a*24.+.56*sin(h*70.));
  float fleck=sin(a*47.+sin(h*112.))*sin(h*83.);
  n=normalize(n+.032*vec3(fleck,seam,cos(45.*a+fleck)));
  float rim=pow(1.-max(0.,dot(view,n)),3.);
  float patina=smoothstep(-.42,.89,cos(a*6.+3.*sin(h*24.))+.45*fleck);
  vec3 body=mix(vec3(.18,.065,.028),vec3(.022,.096,.087),patina*.84);
  float band=1.-smoothstep(.002,.005,abs(h-.148-.015*sin(14.*a)));
  vec3 gold=vec3(.93,.47,.099);
  body=mix(body,gold,band*.82);
  vec3 r=reflect(-view,n);
  float sun=pow(max(0.,dot(r,uSunDir)),119.)*uTwilight.w;
  vec3 wall=mix(vec3(.86,.34,.073),uHorizon,.5+.5*r.y);
  vec3 col=body*(.46+uTwilight.w*max(0.,dot(n,uSunDir)))+wall*(.049+rim*.44)+sun*uSunColor;
  gl_FragColor=vec4(col,1.);
}
`,Ne=`
varying vec3 here,localPoint,face;
uniform vec3 uHorizon,uZenith;
uniform vec4 uTwilight,lampDye;
uniform vec4 lampMode;
uniform sampler2D lakeMap;
void main(){
  vec2 p=localPoint.xz;
  float r=length(p),t=lampMode.x;
  vec3 paint=vec3(.036,.24,.21)*(.42+.58*uTwilight.w);
  float edge=1.-smoothstep(.003,.011,abs(r-.32));
  vec3 col=paint+vec3(.13,.064,.024)*edge;
  if(lampMode.y>.5){
    vec2 slope=texture2D(lakeMap,p*.225+vec2(t*.026,0.)).ba-.5;
    slope+=.38*normalize(p+vec2(.001))*sin(48.*r-t*2.8);
    vec3 n=normalize(vec3(slope.x*.19,1.,slope.y*.19));
    vec3 eye=normalize(here-cameraPosition),outgoing=reflect(eye,n);
    float f=pow(1.-abs(dot(eye,n)),4.);
    vec3 reflection=mix(uHorizon,uZenith,clamp(outgoing.y,0.,1.));
    for(int i=-1;i<=1;i+=2){
      vec3 source=normalize(vec3(.77*float(i)-p.x,.41,-.39-p.y));
      float lobe=pow(max(0.,dot(source,outgoing)),58.);
      reflection+=vec3(8.,2.81,.55)*lobe;
    }
    vec2 floorUV=p+.065*slope;
    float thread=sin(58.*length(floorUV)+sin(8.*atan(floorUV.x,floorUV.y)));
    vec3 dye=lampDye.w>.5?vec3(1.):lampDye.rgb;
    col=col*dye*(.9+.1*thread)+reflection*(.17+.71*f);
    col+=vec3(.06,.24,.28)*smoothstep(.29,.352,r);
  }
  gl_FragColor=vec4(col,1.);
}
`,qe=`
varying vec3 here,localPoint,face;
uniform vec4 uTwilight;
uniform vec3 shade;
void main(){
  float y=localPoint.y;
  float rib=sin(162.*y);
  float core=exp(-24.*y*y);
  vec3 light=shade*(.55+core*1.8)*(.83+.13*rib+.04*sin(here.x*103.));
  gl_FragColor=vec4(light*(1.22-.54*uTwilight.w),1.);
}
`;function Ge(e){const r=new pe;r.name="Offering lights",r.position.set(...$);const d=(t,i,h)=>new Z({color:t,metalness:i,roughness:h}),n=d(6697770,.06,.57),o=d(12945220,.82,.26),l=d(2372413,.67,.44),v=new ie;function a(t,i,h,k,b){const c=new Y(t,i);return c.position.set(h,k,b),r.add(c),c}function s(t,i,h,k,b,c,f){const y=a(v,t,i,h,k);return y.scale.set(b,c,f),y}function g(t,i,h,k,b,c=o){const f=a(new me(t,i,8,64),c,h,k,b);return f.rotation.x=Math.PI/2,f}const m=new R({vertexShader:G,fragmentShader:We,uniforms:e}),p=new E(.01,.012,.006,8);for(let t=-5;t<=5;t++){s(m,t*.184,.104,0,.179,.106,1.54);for(const i of[-1,1])a(p,o,t*.184,.158,i*.63)}for(const t of[-1,1]){s(l,.77*t,.025,0,.24,.23,1.57),s(o,0,.093,.754*t,2.04,.03,.028),s(l,0,.032,.63*t,2.06,.084,.081);const i=t*.77,h=-.39;s(n,i,.61,h,.064,.94,.064),s(o,i,.216,h,.091,.118,.091),s(l,i,.175,h,.164,.039,.164);for(const f of[.28,.305,.56,.59])s(o,i,f,h,.072,.011,.072);const k=t<0?new I(16750391):new I(16764531),b=new R({vertexShader:G,fragmentShader:qe,uniforms:{uTwilight:e.uTwilight,shade:{value:k}}}),c=a(new E(.152,.141,.42,12),b,i,.87,h);c.userData.lakeFilter=k;for(const f of[.65,1.09])a(new E(.192,.18,.04,12),l,i,f,h),g(.155,.008,i,f+(f<1?.032:-.032),h);for(let f=0;f<6;f++){const y=f*Math.PI/3;s(l,i+.151*Math.cos(y),.867,h+.151*Math.sin(y),.009,.42,.009)}a(new E(.048,.233,.106,8),n,i,1.157,h),a(new E(.022,.038,.097,12),o,i,1.237,h),g(.068,.013,.442*t,.41,0).rotation.x=0}for(let t=-3;t<=3;t++){const i=.202*t,h=new I([15500629,3513010,16173943,7389110][Math.abs(t)]),k=s(new Z({color:h,transparent:!0,opacity:.42,metalness:.15,roughness:.18,side:V,depthWrite:!1}),i,.72,-.67,.194,.84,.017);k.userData.lakeFilter=h}for(let t=-4;t<4;t++)s(l,.202*t+.101,.72,-.67,.012,.89,.03);for(const t of[.278,1.16])s(n,0,t,-.67,1.58,.047,.064);for(const t of[-1,1]){s(n,.765*t,.67,-.67,.048,1.048,.042),s(o,.765*t,1.166,-.67,.063,.078,.08),s(n,.765*t,.279,-.522,.046,.053,.319);for(const i of[.38,1.05])s(o,.765*t,i,-.67,.054,.022,.052)}const u=[[0,0],[.24,0],[.255,.03],[.225,.06],[.31,.105],[.39,.184],[.417,.255],[.423,.29],[.405,.294],[.384,.246],[.352,.19],[.24,.116],[0,.106]],x=new he(u.map(([t,i])=>new ue(t,i)),96);a(x,new R({vertexShader:G,fragmentShader:Ie,uniforms:e,side:V}),0,.164,0);for(const[t,i]of[[.25,.19],[.394,.358],[.42,.439],[.42,.462]])g(t,.008,0,i,0);const M=new R({uniforms:e,vertexShader:G,fragmentShader:Ne});a(new E(.393,.389,.006,96),M,0,.419,0).name="Basin water";for(const t of r.children)t.userData.raftPart=!0;return{group:r,dispose(){r.removeFromParent();for(const t of new Set(r.children.flatMap(i=>[i.geometry,i.material])))t.dispose();r.clear()}}}const je=`
void main(){
  vec4 p=vec4(position,1.);
  #ifdef USE_INSTANCING
    p=instanceMatrix*p;
  #endif
  gl_Position=projectionMatrix*modelViewMatrix*p;
}`,He=`
uniform vec3 stain;
void main(){gl_FragColor=vec4(stain,1.);}
`;function Be(e,r){const o=new ge(-16,16,16,-16,.1,400),l=new F(...$),v=new F,a=new Q,s=new Q,g=new K,m=new Map,p=new I,u=()=>new xe(1024,1024,{depthTexture:new ye(1024,1024),minFilter:J,magFilter:J}),x=u(),M=u();let t,i,h=!1;function k(c){var _,O;const f=c.material,y=c.userData.lakeFilter;if(!c.isMesh||c.isSkinnedMesh||!f||Array.isArray(f)||!f.visible||f.isMeshToonMaterial||f.transparent&&!y||!c.userData.raftPart&&((_=f.uniforms)!=null&&_.uAmp||(O=f.uniforms)!=null&&O.uCloudLit)||!c.userData.raftPart&&!y&&!f.color&&!c.isInstancedMesh)return;const L=(y==null?void 0:y.getHex())??"solid";m.has(L)||m.set(L,new R({vertexShader:je,fragmentShader:He,side:V,uniforms:{stain:{value:y??new I(16777215)}}}));const A=m.get(L),S=c.isInstancedMesh?new oe(c.geometry,A,0):new Y(c.geometry,A);S.matrixAutoUpdate=!1,S.matrix.copy(c.matrixWorld),c.isInstancedMesh&&(S.instanceMatrix=c.instanceMatrix,S.count=c.count,S.frustumCulled=!1),y?s.add(S):a.add(S)}function b(c,f,y){if(h&&t===f&&i===y&&v.distanceToSquared(c)<1e-9)return;if(h=!1,o.position.copy(l).addScaledVector(c,192),o.lookAt(l),o.updateMatrixWorld(),g.multiplyMatrices(o.projectionMatrix,o.matrixWorldInverse),f!==t||y!==i||!a.children.length){a.clear(),s.clear();for(const S of[e,f,y])S&&(S.updateWorldMatrix(!0,!0),S.traverseVisible(k))}const L=r.getRenderTarget(),A=r.getClearAlpha();r.getClearColor(p);try{r.setClearColor(16777215,1);for(const[S,_]of[[a,x],[s,M]])r.setRenderTarget(_),r.clear(),r.render(S,o);v.copy(c),t=f,i=y,h=!0}finally{r.setClearColor(p,A),r.setRenderTarget(L)}}return{draw:b,uniforms:{airProjection:{value:g},airOpaque:{value:x.depthTexture},airGlass:{value:M.depthTexture},airFilter:{value:M.texture}},dispose(){x.dispose(),M.dispose();for(const c of m.values())c.dispose();a.clear(),s.clear(),m.clear()}}}const se=e=>Math.min(1,Math.max(0,e)),ee=(e,r,d)=>se((Math.exp(-d*(e+r)**2)-.05)/.95),ae={Midnight:"MIDNIGHT","First light":"MIDNIGHT",Sunrise:"MORNING",Morning:"MORNING",Noon:"NOON",Afternoon:"NOON","Golden hour":"EVENING",Sunset:"EVENING","Blue hour":"MIDNIGHT",Night:"MIDNIGHT"},X=(e,r,d)=>e[r.toLowerCase()+"Active"]?e[r+"_"+d]:ke[r][d][0];function B(e,r){const d=v=>X(e,"Climate","AIR_FOG_RAYLEIGH_"+v+r),[n,o,l]=["R","G","B"].map(v=>d(v)**2.2);return new F(.627404*n+.329283*o+.043313*l,.069097*n+.91954*o+.011363*l,.016391*n+.088013*o+.895596*l).multiplyScalar(d("DENSITY"))}function Ve(e,r,d){const n=Le(Ae["restaurant-1"],(r%1440+1440)%1440),o=e.climateActive?e.Climate_region:0,l=e.climateActive?e.Climate_storm:0,v=e.climateActive?e.Climate_humidity:.26,a=e.climateActive?e.Climate_heat:.65,s=o===6?1:o===1||o===2?0:l,g=o===2?l:0,m=o===1&&e.Climate_DESERT_SANDSTORM?l:0,p=s===1?B(e,"_RAIN"):B(e,we[o]).multiplyScalar(1+v*a);s>0&&s<1&&p.lerp(B(e,"_RAIN"),s);const u=t=>X(e,"Aerial","AIR_FOG_MIE_DENSITY_"+t);let x=u(ae[n.a.label])*(1-n.t)+u(ae[n.b.label])*n.t;x+=ee(d,.07283,190)*u("BLUE_HOUR"),x+=8*u("NOON")*se(v/.8)**2,x=x*(1-s)+s*u("RAIN"),x=x*(1-g)+.015*g;const M=x*(.9-.4*s)+.1*m;return{molecular:p,scatter:M,extinction:new F(x+.04*m,x+.054*m,x+.09*m),rain:s,evening:1+.75*ee(d,.02,300)}}const Ue=`
uniform vec3 airSun,airRim,airTop,airWarm,airLight,airRay,airExt;
uniform vec4 airWeather,airFall,airSwitch,airTime;
uniform mat4 airProjection;
uniform sampler2D airOpaque,airGlass,airFilter,airNoise;
vec3 lightPath(vec3 p,float coloured){
  vec3 q=(airProjection*vec4(p,1.)).xyz*.5+.5;
  if(any(greaterThan(abs(q-.5),vec3(.5))))return vec3(1.);
  float bias=.00031;
  float visible=step(q.z-bias,textureLod(airOpaque,q.xy,0.).x);
  if(coloured<.5)return vec3(visible);
  float pane=step(textureLod(airGlass,q.xy,0.).x,q.z-.00002);
  vec3 transmission=.07+.93*textureLod(airFilter,q.xy,0.).rgb;
  return visible*mix(vec3(1.),transmission,pane);
}
float airPhase(float mu,float g){
  float a=max(.001,1.+g*g-2.*g*mu);
  return .07957747*(1.-g*g)/(a*sqrt(a));
}
float columnNoise(vec2 world){
  return textureLod(airNoise,world*.001+airTime.x*.0003*vec2(1.,.7),0.).r;
}
// Integral of the clamped exponential. Separate the constant segment to
// handle horizontal rays, a zero half height, and a crossing of the inversion.
vec2 clearAir(float y,float dy,float span){
  vec2 height=max(airFall.zw,vec2(.0001));
  vec2 bottom=vec2(min(y,y+dy*span))-airFall.xy;
  float range=abs(dy*span);
  if(range<.001)return span*exp2(-max(bottom,vec2(0.))/height);
  vec2 v=clamp(-bottom,0.,range);
  vec2 start=max(bottom,vec2(0.));
  vec2 decay=height*1.442695*(exp2(-start/height)-exp2(-(start+range-v)/height));
  return clamp((v+decay)/range,0.,1.)*span;
}
vec3 wideLake(vec3 c){
  return mat3(.627404,.069097,.016391,.329283,.91954,.088013,.043313,.011363,.895596)*c;
}
vec3 displayLake(vec3 c){
  return max(vec3(0.),mat3(1.660491,-.12455,-.018151,-.587641,1.1329,-.100579,-.07285,-.00835,1.11873)*c);
}
vec3 lakeAir(vec3 colour,float inv,vec2 uv){
  vec3 view=vec3((2.*uv-1.+uProj.zw)/uProj.xy,-1.);
  vec3 d=uCamRot*normalize(view);
  float travel=inv>1e-6?length(view)/inv:1e5;
  // Stop at the translucent lake even when the normal pass saw its far bank.
  float shore=(-1.1-uCamPos.y)/min(-.00001,d.y);
  float z=uCamPos.z+d.z*shore;
  if(d.y<0.&&shore>.0&&z<=-3.6&&z>=-124.5)travel=min(travel,shore);
  float span=min(airTime.w,travel);
  vec3 endPoint=uCamPos+span*d;
  vec3 delta=endPoint-uCamPos;
  bool ground=travel<1.e4;
  if(ground&&airSwitch.z>.5&&airTime.z>.0){
    vec3 q=(airProjection*vec4(endPoint,1.)).xyz*.5+.5;
    if(all(lessThan(abs(q-.5),vec3(.498)))){
      vec3 tint=vec3(0.);
      // The receiver is already lit by the game. Only add the coloured
      // transmission, averaged over a footprint to soften the pane edge.
      for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
        vec2 at=q.xy+vec2(float(i),float(j))/1024.;
        float mask=step(textureLod(airGlass,at,0.).x,q.z-.00017)*step(q.z-.00031,textureLod(airOpaque,at,0.).x);
        tint+=mix(vec3(1.),textureLod(airFilter,at,0.).rgb,mask);
      }
      colour*=mix(vec3(1.),tint/9.,.46);
    }
  }
  vec3 sky=mix(airRim,airTop,smoothstep(.0,.55,d.y));
  if(airSwitch.w>.5&&ground){
    float width=pow(pow(abs(delta.x),3.)+pow(abs(delta.z),3.),.333333);
    float border=exp2(-8.*pow(width/airTime.w,8.));
    border=mix(border,1.,.75*smoothstep(.0,.2,d.y));
    float dusk=clamp((exp(-75.*pow(abs(airSun.y+.0496),2.))-.1)/.9,0.,1.);
    float a=max(dusk,max(step(.01,airWeather.z),1.-smoothstep(.05,.15,d.y)));
    colour=mix(mix(sky,airRim,a*a),colour,border);
  }
  if(airWeather.y<=0.)return colour;
  // Baked water y=-1.1 m corresponds to reference altitude 63. Changing the
  // reference shifts only the medium and its cloud projection.
  float height=uCamPos.y+64.1-airWeather.x;
  if(d.y>.0001)span=min(span,max(0.,(320.-64.1-uCamPos.y)/d.y));
  if(d.y<-.0001)span=min(span,max(0.,(-24.-height)/d.y));
  vec3 through=vec3(1.),sunR=vec3(0.),sunM=vec3(0.),skyR=vec3(0.),skyM=vec3(0.);
  bool march=airSwitch.x>.5;
  float steps=march?min(25.,floor(8.+span*.1)):1.;
  float ds=span/steps;
  float jitter=fract(52.9829*fract(dot(gl_FragCoord.xy,vec2(.06711,.005837))));
  vec2 depth=clearAir(height,d.y,span);
  for(int i=0;i<25;i++){
    if(float(i)>=steps)break;
    float t=(float(i)+jitter)*ds;
    float h=height+d.y*t;
    vec3 p=uCamPos+d*t;
    vec3 lit=vec3(1.);
    vec2 path=depth;
    if(march){
      path=exp2(-max(vec2(h)-airFall.xy,vec2(0.))/max(airFall.zw,vec2(.0001)));
      path*=ds*clamp((h+24.)/24.,0.,1.);
      if(airSwitch.y>.5){
        float cloud=columnNoise(p.xz);
        path.y*=4.*cloud*cloud;
      }
      lit=lightPath(p,airTime.y);
      vec2 cloudFoot=p.xz+airLight.xz*(94.-h)/max(.15,airLight.y);
      lit*=1.-.43*smoothstep(.53,.83,columnNoise(cloudFoot*.32));
    }
    path*=.5*airWeather.y;
    vec3 tau=airRay*path.x+airExt*path.y;
    vec3 td=exp(-tau);
    vec3 visible=through*(1.-td)/max(tau,vec3(1e-7));
    vec3 r=visible*path.x*airRay;
    vec3 m=visible*path.y*airWeather.w;
    skyR+=r;
    skyM+=m;
    sunR+=r*lit;
    sunM+=m*lit;
    through*=td;
  }
  vec3 ambient=wideLake(.38*airTop+.62*airRim);
  vec3 scatter=(skyR+skyM)*ambient*.95;
  vec3 beam=wideLake(mix(vec3(.068,.102,.195),airWarm,airTime.z))*(1.-.9*airWeather.z);
  float mu=clamp(dot(d,airLight),-1.,1.);
  float power=1.,g=1.;
  for(int k=0;k<4;k++){
    float phase=.7*airPhase(mu,.5*g)+.3*airPhase(mu,-.2*g);
    scatter+=beam*(power*4.3)*(.07957747*sunR+phase*sunM);
    g*=.7;
    power*=.5;
  }
  return displayLake(wideLake(colour)*through+scatter*airGlow);
}
`;function Ke(e){if(!e.includes("vec4 nd(vec2 uv)")||!e.includes("/* volumetric light:"))throw Error("Missing air composite");return e.replace("vec4 nd(vec2 uv)",`uniform float airGlow;
`+Ue+`
vec4 nd(vec2 uv)`).replace("/* volumetric light:",`col=lakeAir(col,i0,vUv);
      /* volumetric light:`)}function Ye(e,r,d,n,o){const l=m=>({value:m}),v=Be(e,r),a={...d.uniforms,...v.uniforms,airRim:n.uHorizon,airTop:n.uZenith,airWarm:n.uSunColor,airSun:n.uSunDir,airNoise:l(o),airLight:l(new F),airRay:l(new F),airExt:l(new F),airFall:l(new C),airSwitch:l(new C),airTime:l(new C),airWeather:l(new C),airGlow:l(1)},s=new R({uniforms:a,vertexShader:d.vertexShader,fragmentShader:Ke(d.fragmentShader),defines:{...d.defines},depthTest:!1,depthWrite:!1});function g(m,p,u,x,M,t){const i=c=>X(m,"Aerial",c),h=n.uSunDir.value,k=h.y>0,b=Ve(m,p,h.y);a.airRay.value.copy(b.molecular),a.airExt.value.copy(b.extinction),a.airGlow.value=b.evening,a.airLight.value.copy(k?h:n.uMoonDir.value).normalize(),a.airWeather.value.set(i("SEA_LEVEL"),i("OVERWORLD_FOG_INTENSITY"),b.rain,b.scatter),a.airFall.value.set(...["START","HALF_LIFE"].flatMap(c=>["RAYLEIGH","MIE"].map(f=>i("AIR_FOG_"+f+"_FALLOFF_"+c)))),a.airSwitch.value.set(+i("VL"),+i("AIR_FOG_CLOUDY_NOISE"),+i("SHADOW_COLOR"),+i("BORDER_FOG")),a.airTime.value.set(u,+(i("SHADOW_COLOR")&&i("AIR_FOG_COLORED_LIGHT_SHAFTS")),+k,Math.min(205,x.far)),v.draw(a.airLight.value,M,t)}return{draw:g,composite:s,dispose(){v.dispose(),s.dispose()}}}const $e=`
uniform vec4 lampDye,lampMode;
uniform vec3 raftCentre;
vec2 lampOffset(float k,float rotation){
  float theta=3.14159*fract(2.427*k)+rotation;
  return vec2(cos(theta),sin(theta))*k/512.;
}
float lampRipple(vec3 p,vec3 normal){
  if(lampMode.z<=0.)return 1.;
  vec3 side=abs(normal);
  vec2 uv=side.y>max(side.x,side.z)?p.xz:(side.x>side.z?p.yz:p.xy);
  float t=.045*lampMode.x;
  vec2 a=uv*.135+t*vec2(.30,.15);
  vec2 b=uv*.0675-t*vec2(.17,.22);
  float k=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  vec2 gradient=vec2(0.);
  for(int j=0;j<4;j++){
    float phase=k+float(j);
    vec2 da=lampOffset(phase,35.*t),db=lampOffset(phase+.5,35.*t);
    gradient+=textureLod(lakeMap,a+da,0.).rg-textureLod(lakeMap,a-da,0.).rg;
    gradient+=textureLod(lakeMap,b+db,0.).rg-textureLod(lakeMap,b-db,0.).rg;
  }
  float lobe=clamp(dot(gradient,vec2(1.5)),-.15,2.);
  return lampMode.z*(.587+.52*lobe);
}
vec3 lakeLamps(vec3 p,vec3 normal){
  if(lampMode.w<.5||distance(p.xz,raftCentre.xz)>9.)return vec3(0.);
  vec3 col=vec3(0.);
  for(int i=-1;i<=1;i+=2){
    vec3 d=raftCentre+vec3(.77*float(i),.87,-.39)-p;
    float d2=dot(d,d);
    float facing=max(.06,dot(normal,normalize(d)));
    vec3 flux=i<0?vec3(1.,.32,.054):vec3(1.,.64,.18);
    col+=flux*(14.*facing/(.8+d2))*(1.-smoothstep(12.,74.,d2));
  }
  return col*lampRipple(p,normal);
}
`,Xe=`
  vec3 lamps=vec3(0.);
  if(lampMode.w>.5){
    vec2 slope=vec2(lakeDepth(p+vec2(.025,0.)),lakeDepth(p+vec2(0.,.025)))-depth;
    vec3 normal=normalize(vec3(slope.x,.025,slope.y));
    lamps=lakeLamps(vec3(p.x,-1.1-depth,p.y),normal);
  }
`,Ze=`
    // Keep the slatted underside aligned with the reflected raft.
    vec2 slat=hit.xz-raftCentre.xz;
    if(lampMode.w>.5&&abs(slat.x)<1.01&&abs(slat.y)<.77){
      float gap=smoothstep(.46,.5,abs(fract(slat.x/.184+.5)-.5));
      vec3 hull=vec3(.054,.032,.014)*(.42+uTwilight.w);
      hull+=vec3(.3,.104,.018)*exp(-5.*distance(abs(slat),vec2(.77,.39)));
      interfaceLight=mix(hull,interfaceLight,gap);
    }
    // Fresnel for light going from water to air, averaged over s and p.
    if(lampSnell>.5){
      float n=1.333,c=clamp(-dot(ray,inward),0.,1.);
      float ct=sqrt(max(0.,1.-n*n*(1.-c*c)));
      vec2 a=vec2(n*c,c),b=vec2(ct,n*ct);
      vec2 r=(a-b)/max(a+b,vec2(.00001));
      float reflectance=ct<=0.?1.:dot(r,r)*.5;
      interfaceLight=mix(interfaceLight,lower,reflectance);
    }
`;function te(e,r){const d="return colour*flux*(.26+direct*filterCol*(.68+1.32*focus));",n="body=lakeThrough(vWorld,V,n,body);",o="lakeFish(eye,ray,dist,interfaceLight);";if(!e.includes("bool lakeFish(")||!e.includes(`    travel=t;
    hit=true;`)||!e.includes(d)||!e.includes(r?o:n))throw Error("Missing lake surface or window");let l=e.replace("bool lakeFish(",$e+`
uniform float lampSnell;
bool lakeFish(`).replace(`    travel=t;
    hit=true;`,`    colour+=silver*lakeLamps(start+ray*t,normal);
    travel=t;
    hit=true;`).replace(d,`vec3 sunlit=colour*flux*(.26+direct*filterCol*(.68+1.32*focus));
      `+Xe+`
      return sunlit+colour*lamps;`);return r?l.replace(o,Ze+`
`+o):l.replace(n,n+ce)}const ce=`
    if(lampMode.y>.5){
      vec2 uv=vWorld.xz*.15+vec2(.014,-.011)*lampMode.x;
      vec2 ripple=texture2D(lakeMap,uv).ba-.5;
      body*=lampDye.rgb*(1.+.045*(ripple.x+ripple.y));
    }`;function Qe(e){const r="vec3 col=mix(body,sky,min(.95,.045+uFres*F));";if(!e.includes(r))throw Error("Missing native lake colour");return`uniform sampler2D lakeMap; uniform vec4 lampMode,lampDye;
`+e.replace(r,ce+`
`+r)}const Je={basin:Oe,"lake-shore":{position:[6.3,.16,-4.3],target:[5.55,-.94,-9.4],fov:69},"under-lake":{position:[6.3,-1.86,-7.8],target:[6.45,-1.28,-12.4],fov:97}};function ea(){const e=new Uint8Array(262144),r=Math.PI*2,d=[];let n=439;const o=()=>(n=Math.imul(n,1664525)+1013904223>>>0)/4294967296;for(let a=0;a<4096;a++){const s=o()*r;d.push([o(),o(),Math.sin(s),Math.cos(s)])}const l=a=>a*a*a*(a*(a*6-15)+10);for(let a=0;a<256;a++)for(let s=0;s<256;s++){const g=s/4,m=a/4,p=Math.floor(g),u=Math.floor(m),x=g-p,M=m-u,t=l(x),i=l(M);let h=2,k=0;for(let y=-1;y<=1;y++)for(let L=-1;L<=1;L++){const A=d[(u+y&63)*64+(p+L&63)],S=x-L,_=M-y;h=Math.min(h,(A[0]-S)**2+(A[1]-_)**2),L>=0&&y>=0&&(k+=(A[2]*S+A[3]*_)*(L?t:1-t)*(y?i:1-i))}const b=(256*a+s)*4;e[b]=Math.round(255*Math.min(1,Math.max(0,.5+.68*k))),e[b+1]=Math.round(255*Math.min(1,Math.sqrt(h)));const c=s*r/256,f=a*r/256;e[b+2]=128+Math.round(65*Math.cos(7*c+3*f+Math.sin(3*f))+39*Math.cos(13*c-8*f)),e[b+3]=128+Math.round(29*Math.cos(7*c+3*f+Math.sin(3*f))-24*Math.cos(13*c-8*f)+58*Math.sin(17*f+Math.sin(4*c)))}const v=new Me(e,256,256);return v.wrapS=v.wrapT=ze,v.minFilter=Se,v.magFilter=Te,v.generateMipmaps=!0,v.needsUpdate=!0,v}function aa(e){e.computeBoundingBox();const{min:r,max:d}=e.boundingBox,n=new re(2,2,320,168),o=n.attributes.position;for(let l=0;l<o.count;l++){const v=o.getX(l),a=(o.getY(l)+1)/2;o.setXYZ(l,(r.x+d.x)/2+(d.x-r.x)/2*(.05*v+.95*v**9),r.y+(d.y-r.y)*(.055*a+.945*a**10),0)}return n}function ta(e,r,d,n=new C){const o=e.Lakeside_WORLD_TIME_ANIMATION,l=e.Lakeside_ANIMATION_SPEED,v=.5*e.Lakeside_WATER_SPEED*l,a=s=>o?(s===0?0:Math.max(1,Math.round(1200*s)))*r/1440:d*s;return n.set(a(.7*l)%1,a(.5*l)%1,a(v/256)%1,a(v/(e.Lakeside_WATER_NORMALS===1?48:96))%1)}function oa(e,r,d,n){const o=v=>e["Lakeside_WATER_"+v],l=e.Lakeside_WAVING_WATER?e.Lakeside_ANIMATION_STRENGTH:0;ta(e,r,d,n.lakePhase.value),n.lakeMotion.value.set(.0125*l/(1+.75*l),o("NORMALS"),o("DETAIL"),o("SHARPNESS")),n.lakeRipple.value.set(o("BUMP"),+o("PARALLAX"),o("PIXEL"),d),n.lakeLight.value.set(+o("SHADOW_COLOR"),o("CAUSTICS")?o("CAUSTICS_STRENGTH"):0,o("FOG"),+e.Lakeside_UNDERWATER_DISTORTION),n.lakeColour.value.set(o("R")/255,o("G")/255,o("B")/255,o("I")),n.lakeTint.value.set(o("MODE"),o("VI"),o("ALPHA_MODE")?-o("VA"):o("A"),o("F")),n.lakeShoal.value=e.Lakeside_shoal,n.lakeDensity.value=o("FOG_DENSITY")}const fe=Object.fromEntries(Object.entries(be.Lakeside).map(([e,[r]])=>["Lakeside_"+e,r]));fe.Lakeside_shoal=0;function la(e,r,d,n,o,l){let v;if(r.traverse(w=>{var D,z;(z=(D=w.material)==null?void 0:D.defines)!=null&&z.LAKE_BANKS&&(v=w)}),!v)return null;const a=v.material,s=v.geometry;let g,m,p,u,x,M,t,i,h=!1,k,b,c;const f={lampMode:{value:new C},lampDye:{value:new C},lampSnell:{value:0},raftCentre:{value:new F(...$)},lakeMap:{value:null}},y=()=>f.lakeMap.value=k??(k=ea());function L(w,D=0){const z=d();z.enabled&&z.lakeActive&&z.Lakeside_quay&&!w.userData.lakeDive?(u??(u=_e(a.uniforms,n)),e.add(u.mesh)):u&&!(z.enabled&&z.lakeActive&&z.Lakeside_quay)&&(u.dispose(),u=null),z.enabled&&z.basinActive&&!w.userData.lakeDive?(y(),A(z,D,!1),t??(t=Ge({...a.uniforms,...f})),e.add(t.group)):t&&(!z.enabled||!z.basinActive)&&(t.dispose(),t=null)}function A(w,D,z){f.lampSnell.value=+(w.interfaceActive&&w.Interface_SNELLS_WINDOW),f.lampMode.value.set(D,+(w.basinActive&&w.Basin_SHADER_WATER),w.basinActive&&z&&w.Basin_BLOCKLIGHT_CAUSTICS?w.Basin_WATER_CAUSTIC_STRENGTH:0,+w.basinActive),f.lampDye.value.set(w.Basin_WATERCOLOR_R*.01,w.Basin_WATERCOLOR_G*.01,w.Basin_WATERCOLOR_B*.01,+w.Basin_WATER_CAULDRON_COLOR_OVERRIDE)}function S(){x&&(x.layers.mask=M,x=null),u==null||u.mesh.removeFromParent(),t==null||t.group.removeFromParent(),p==null||p.removeFromParent(),(v.material===m||v.material===c)&&(v.material=a,v.geometry=s),h=!1}function _(){m==null||m.dispose(),g==null||g.dispose(),p==null||p.geometry.dispose(),p==null||p.material.dispose(),m=g=p=null}function O(){S(),_(),u==null||u.dispose(),t==null||t.dispose(),i==null||i.dispose(),c==null||c.dispose(),k==null||k.dispose(),f.lakeMap.value=null,u=t=i=k=c=null}function ve(w,D,z){const T=d(),N=!!w.userData.lakeDive,P=T.basinActive||T.interfaceActive,H=T.aerialActive||T.climateActive;if(!T.enabled||!(T.lakeActive||P||H)){(m||i||k||u||t)&&O();return}if(i&&!H&&(i.dispose(),i=null),h=!!(H&&!N&&o&&l),h&&(i??(i=Ye(r,l,o,a.uniforms,y())),i.draw(T,D,z,w,t==null?void 0:t.group,u==null?void 0:u.mesh)),c&&(!T.basinActive||T.lakeActive)&&(c.dispose(),c=null),P&&A(T,z,N),!T.lakeActive&&!(N&&P)){m&&_(),T.basinActive&&T.Basin_SHADER_WATER&&(y(),c??(c=new R({uniforms:{...a.uniforms,...f},defines:{...a.defines},vertexShader:a.vertexShader,fragmentShader:Qe(a.fragmentShader),side:a.side,toneMapped:a.toneMapped,transparent:a.transparent,depthWrite:a.depthWrite})),v.material=c);return}if(m&&b!==P&&_(),!m){b=P;const W=Pe(a.fragmentShader);g=aa(s);const q={...a.uniforms,lakeMap:{value:y()},lakeDensity:{value:1},lakeShoal:{value:0},lakeProjection:{value:new K},...P?f:{}};for(const de of["lakePhase","lakeMotion","lakeRipple","lakeLight","lakeColour","lakeTint"])q[de]={value:new C};m=new R({uniforms:q,vertexShader:De,fragmentShader:P?te(W,!1):W,defines:{...a.defines},side:a.side,toneMapped:a.toneMapped})}if(oa(T.lakeActive?T:fe,D,z,m.uniforms),v.material=m,v.geometry=g,!!N){if(!p){const W=Ee(a.fragmentShader),q=new R({uniforms:m.uniforms,defines:{...m.defines},vertexShader:Ce,fragmentShader:P?te(W,!0):W,depthTest:!1,depthWrite:!1,transparent:!0});p=new Y(new re(2,2),q),p.name="Lake dive",p.renderOrder=1e4,p.layers.set(2),p.frustumCulled=!1}m.uniforms.lakeProjection.value.copy(w.projectionMatrixInverse),x=w,M=w.layers.mask,w.layers.set(2),e.add(p)}}return{shots:Je,prepare:L,begin:ve,end:S,dispose:O,get composite(){return h?i.composite:null}}}export{ea as lakeAtlas,aa as lakeGrid,ta as lakePhase,Je as lakeShots,oa as lakeValues,la as lakeWater};
