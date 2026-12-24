import{a6 as F,am as Q,an as $,aa as ee,b1 as te,a5 as G,a8 as oe,a3 as X,ac as ae,v as re,a1 as ie,a2 as se,as as ne,q as ce}from"./index-KLsOy6sE.js";import{l as le}from"./sceneHours-BmMCDglZ.js";import{b as fe}from"./tick-OhucK7kw.js";function pe(u){const l=[],h=[],g=[],k=[],s=[],f=fe(512+["EP","BSL","LUX","CU","CR"].indexOf(u)),z=new F,w=1,n=2,v=3,b=4,T=5,B=6,_=7;function R(e,t,o,r,i,c=w,d=1,P=1){const U=g.length;z.set(i);for(let I=0;I<=P;I++)for(let L=0;L<=d;L++){const q=L/d,O=I/P;for(let E=0;E<3;E++)l.push((1-O)*(e[E]+q*(t[E]-e[E]))+O*(r[E]+q*(o[E]-r[E])));if(g.push(c),h.push(z.r,z.g,z.b),k.push(q,O),L<d&&I<P){const E=U+I*(d+1)+L;s.push(E,E+1,E+d+2,E,E+d+2,E+d+1)}}}function a(e,t,o,r,i,c,d,P=w,U=0){const I=(N,j,J)=>[e+.5*(Math.cos(U)*r*N-Math.sin(U)*i*j),t+.5*(Math.sin(U)*r*N+Math.cos(U)*i*j),o+.5*J*c],[L,q,O,E,D,H,W,V]=[[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1],[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1]].map(N=>I(...N));R(L,q,O,E,d,P),R(D,H,W,V,d,P),R(L,E,V,D,d,P),R(H,W,O,q,d,P),R(E,O,W,V,d,P),R(D,H,q,L,d,P)}const[m,y,p,S,x]={EP:[5518405,15157546,16760139,6675153,2582629],BSL:[3350059,12791829,16758364,16764083,11155234],LUX:[2564180,9658293,16759431,4775388,1993065],CU:[2430536,16668284,16766068,16099014,5792717],CR:[1252932,2583259,6091263,16732763,4737178]}[u],C=16771266;R([-84,0,5],[84,0,5],[84,0,-75],[-84,0,-75],2518662,n,208,104);for(let e=0;e<96;e++){const t=-12-f()*38,o=(f()-.5)*95;if(Math.abs(o-4)<5&&t>-29)continue;const r=.7+f()*(u==="CR"?11:5);if(a(o,r*.5-1,t,2+f()*4,r,3,m),a(o,r-.95,t,2,.32,3.08,x),u==="CR")for(let i=0;i<3;i++)a(o-.72+i*.65,r-1.8,t+1.51,.28,.31,.05,S,v)}function M(e,t,o,r,i,c,d,P=w){a((o+e)*.5,(t+r)*.5,i,Math.hypot(e-o,t-r),c,c,d,P,Math.atan2(r-t,o-e))}for(let e=0;e<29;e++){const t=e*.77-10.78;if(a(t,.36,-6,.76,.35,1.4,m),e%3===0&&(a(t,.27,-5.46,.28,2,.27,y),a(t,1.45,-5.46,.32,.39,.34,p,v),a(t,1.7,-5.46,.46,.1,.46,m)),e<7||e>21){const o=.7+f()*3;a(t,.65+o*.5,-6.7,.28,o,.29,m);for(let r=0;r<4;r++)a(t+f()-.5,o+f(),-6.5+f(),1+f(),.85,1.5,r%2?x:y)}}for(let e=0;e<14;e++){const t=e*.69-4.5,o=4.5+.043*t*t;M(t-.35,o-.03*t,t+.35,o+.03*t,-4.92,.036,m),R([t-.26,o,-4.91],[t+.26,o,-4.91],[t+.08,o-.54,-4.85],[t-.09,o-.54,-4.85],e%3===0?10274371:e%3===1?y:C,e%3===0?B:_,2,3)}if(u==="EP"){let r=function(i,c){const d=i*2*Math.PI/36;return[-1.8+Math.cos(d)*c,5.4+Math.sin(d)*c]};for(let i=0;i<36;i++){const[c,d]=r(i,4.74);M(c,d,...r(i+1,4.74),-14,.14,p,v),M(...r(i,4.48),...r(i+1,4.48),-14,.09,y),i%2===0&&(M(-1.8,5.4,c,d,-14,.074,m),a(c,d-.28,-13.94,.58,.52,.45,i%4?y:S),a(c,d-.18,-13.7,.35,.17,.03,C,v))}for(const i of[-1,1])M(-1.8,5.4,-1.8+i*2.4,0,-13.58,.4,m);a(-1.8,5.4,-13.1,1.12,1.12,.35,p,v,.785)}else if(u==="LUX")for(const e of[-10,-5,0,5,10]){const t=8-Math.abs(e)*.28;for(const o of[-1,1])a(e+o*2.4,t*.5,-13,.34,t,.42,m);for(let o=0;o<12;o++){const r=Math.PI*o/12,i=r+Math.PI/12;M(e+2.4*Math.cos(r),t+2.4*Math.sin(r),e+2.4*Math.cos(i),t+2.4*Math.sin(i),-13,.24,p,v)}a(e,t,-13,.18,3,.17,m),a(e,t-1.5,-13,.89,.89,.66,S,v,.785)}else if(u==="BSL"){for(const e of[-1,1]){a(e*3.8,4,-10,.7,8,1,y),a(e*3.8,.83,-10,.89,1.7,1.2,m);for(let t=0;t<4;t++)a(e*(4+t*.91),8+t*t*.08,-10,1.02,.53,1.9,m,w,e*t*.15);a(e*2.8,4.9,-10,1,1.52,1,p,v)}a(0,7.5,-10,11,.72,1.2,y),a(0,8,-10,8,.52,1.9,m),a(0,6,-10,11,.38,.8,y),a(0,6.8,-9.2,1.3,1.7,.4,p)}else{for(let e=-12;e<=12;e++){const t=.75+(Math.abs(e)<6?1.2:3.2)*Math.abs(Math.cos(e*.7));a(e*.62,t*.5,-9,.5,t,1,x);for(let o=0;o<t/.55;o++)a(e*.62,o*.55+.73,-8.48,.42,.29,.12,e%2?y:S,v)}if(u==="CU"){for(const e of[-1,1])M(e*1.8,2.7,e*1.8,5.8+e*.4,-6.6,.35,C),a(e*1.8-.52,2.7,-6.6,1.36,.93,.47,p,v,.34);M(-1.8,5.4,1.8,6.2,-6.6,.84,C)}else for(let e=0;e<6;e++)for(let t=0;t<9;t++)["000010000","100111001","110111011","111101111","011111110","011111110"][e][t]==="1"&&a((t-4)*.66,6.55-e*.57,-8,.54,.54,.31,p,v)}if(u==="EP"){a(-3.25,.06,-1,4,.35,1.7,m),a(-3.25,.28,-1,3.9,.13,1.64,p),a(-3.2,2.12,-1,.084,3.62,.084,p,b),a(-3.2,1.64,-1,1.78,.79,.7,C,b,.11),a(-2.48,2.16,-1,.54,1.3,.54,C,b,-.38),a(-2.07,2.7,-1,.92,.48,.55,C,b,-.22),a(-1.65,2.58,-1,.23,.42,.48,y,b,-.22);for(const e of[-1,1]){a(-2.27,3,-1+e*.15,.17,.41,.12,C,b,.2),a(-2.19,2.78,-1+e*.285,.107,.11,.04,m,b);for(const t of[-1,1]){const o=-3.26+e*.61,r=e*.14+t*.23,i=-1+t*.21;M(o,1.53,o+r,1.04,i,.2,C,b),M(o+r,1.04,o+.08,.59,i,.15,C,b),a(o+.11,.55,i,.27,.17,.23,y,b)}}for(let e=0;e<6;e++)a(-2.93+.095*e,1.94+.17*e,-1,.29,.27,.65,e%2?y:p,b,.42),a(-4.04-.1*e,1.74-.13*e,-1,.32,.32,.43,e%2?y:p,b);a(-3.27,1.84,-1,.88,.47,.76,y,b),a(-3.22,1.68,-.59,.34,.34,.04,p,b,.785)}else if(u==="BSL"){for(let e=0;e<14;e++){const t=1-e*.5,o=1.32*Math.sin(e*.23);a(o,.05,t,1.9,.28,.477,e%2?7562355:6578292);for(const r of[-1,1])a(o+r,.11,t,.13,.31,.5,m)}for(const e of[-1,1])for(let t=0;t<3;t++){const o=e*3.7+t*.32,r=1.18,i=-.85-1.72*t;a(o,.51,i,.46,1.45,.46,m),a(o,r,i,.91,.21,.91,y),a(o,r+.5,i,.62,.86,.62,p,v);for(const c of[-1,1])a(o+c*.33,r+.5,i+.29,.075,1,.1,m);for(let c=0;c<4;c++)a(o,r+1+c*.14,i,1.34-.32*c,.16,1.34-.32*c,m);a(o,r+1.63,i,.16,.37,.16,p)}for(let e=0;e<48;e++)a(f()*11-5.5,.09+f()*4,-f()*4,.12,.074,.05,e%2?y:p,_,f()*3.14)}else if(u==="LUX"){for(let e=0;e<15;e++)a(-4.15+f()*3,.2,-1.1+f(),1.54,.41+f()*.73,1.2,x,w,f()-.5);for(const[e,t,o]of[[-4.52,4.7,-1.9],[-2.3,3.72,-1.54]]){M(e+.6,.32,e,t,o,.28,m);for(let r=-3;r<=3;r++)for(let i=0;i<5;i++){const c=i*.128*r;a(e+c,t-.047*i*i+.2*i,o+.13*r,.49,.24,.49,i>3?x:S,w,.27*r-.094*i*r)}}}else for(const e of[-1,1]){const t=e*3.65;if(u==="CU"){a(t,1.56,-1,2.04,3.26,1.42,m);for(const o of[.9,2.36])for(let r=0;r<3;r++){const i=1.16-r*.41;a(t,o,-.25+r*.08,i,i,.13,[y,x,p][r],r===1?w:v,.785)}for(let o=0;o<6;o++)a(t-.84+o*.33,3.33,-1,.18,.19+f()*.72,.36,S,v)}else{a(t,1.25,-1,1.83,2.61,1.3,m),a(t,2.25,-.38,1.72,1.23,.34,x),a(t,2.25,-.18,1.46,.98,.12,y,v),a(t,3,-1,1.89,.38,1.66,p,v),a(t,1.5,-.28,1.84,.21,1.25,S),a(t-.45,1.74,.06,.085,.4,.085,C),a(t-.45,1.98,.06,.25,.25,.25,S,v);for(let o=0;o<2;o++)a(t+.25+o*.32,1.67,.12,.18,.12,.18,p,v)}for(let o=0;o<6;o++)a(e*1.13,.12,-o*.8,.19,.19,.69,e>0?y:p,v)}if(u==="EP"||u==="LUX"){for(let e=-5;e<=5;e++){const t=1.36+e*.32,o=.19+e*e*.011;a(t,o,-.24,.33,.49,.83,y,T),a(t,o+.27,-.24,.34,.076,.91,p,T),a(t+.2,-.015,.39,.27,.05,.11,S,n)}a(1.32,2.04,-.24,.074,3.7,.074,m,T),R([-.08,.78,-.19],[1.23,.78,-.19],[1.23,3.46,-.19],[1.18,3.46,-.19],C,T,5,7),R([1.44,.78,-.21],[2.9,.78,-.21],[1.47,3.46,-.21],[1.44,3.46,-.21],S,T,5,7),a(1.68,3.71,-.24,.73,.31,.07,y,T)}const A=new Q;for(const[e,t,o]of[["position",l,3],["pigment",h,3],["tag",g,1],["uv",k,2]])A.setAttribute(e,new $(t,o));return A.setIndex(s),A}function ue(u){return[Math.abs(Math.sin(.1*u+540))/5e3,Math.abs(Math.sin(.05*u+180))*.5]}const Z=`
vec3 bendPaper(vec3 p,float divisor,bool twist,vec2 phase){
  if(twist){
    float r=dot(p.xz,p.xz)+p.x*p.z;
    float a=phase.y*sin(r*phase.x);
    p.xy=mat2(cos(a),sin(a),-sin(a),cos(a))*p.xy;
  }
  if(divisor!=0.)p.y+=dot(p.xz,p.xz)/divisor;
  return p;
}
float wakeShape(vec2 pos,float phase,float radius,float shape){
  float u=phase*radius;
  vec2 edge=abs(pos)-u;
  float dist=shape<1.5?length(pos)-u:length(max(edge,0.))+min(0.,max(edge.x,edge.y));
  float edgeMask=1.-smoothstep(0.,.2,abs(dist));
  return .05*dist*edgeMask*smoothstep(0.,.2,phase)*(1.-smoothstep(.5,1.,phase));
}`,de=Z+`
attribute float tag;
attribute vec3 pigment;
uniform vec4 bend;
uniform float clock;
uniform vec2 wavePhase;
uniform bool mirrorPass;
varying vec3 pos,base,original;
varying vec2 st;
varying float label;
vec3 canopy(vec3 p,float tick){
  vec3 a=sin(tick*vec3(.0127,.0089,.0114));
  vec3 inputs=vec3(p.x+p.y-p.z,p.x,p.y+p.z-p.x);
  return sin(inputs+a.yzx+a.zxy+vec3(.0224,.0015,.0063)*tick)*(.04+.04*sin(.0027*tick+p.x+p.y));
}
void main(){
  base=pigment;
  label=tag;
  st=uv;
  original=position;
  if(mirrorPass&&tag==2.){
    gl_Position=vec4(2.,2.,2.,1.);
    pos=position;
    return;
  }
  vec3 p=position;
  if(tag==4.)p.y+=.045*sin(1.62*clock);
  if(tag==7.)p.z+=.11*sin(clock*1.6+p.x)*(.95-uv.y);
  if(tag==5.)p.y+=.043*sin(clock+2.);
  if(mirrorPass)p.y=-p.y;
  if(tag==5.)p.y+=1.25*bend.w;
  if(tag==2.)p.y+=.043*sin(1.52*p.x+3.6*p.z+clock)+.024*sin(3.81*p.x-2.5*p.z+1.36*clock);
  vec3 q=bendPaper(p-cameraPosition,bend.x,bend.y>.5,wavePhase);
  if(bend.z>.5){
    vec3 w=q+cameraPosition;
    q+=canopy(w*vec3(.75,.375,.75),170.*clock)*vec3(.4,.3,.8);
    q+=canopy(w*vec3(1.,.5,1.),170.*clock)*vec3(.3,0.,.8);
  }
  pos=q+cameraPosition;
  gl_Position=projectionMatrix*viewMatrix*vec4(pos,1.);
}`,Y=`
uniform vec4 finishInk,style,air,lightKey,printCode;
uniform vec3 skyA,skyB;
uniform float clock;
float folioHash(vec2 p){
  vec3 q=fract(p.xyx*vec3(.091,.112,.157));
  return fract((q.y+q.x)*(q.z+dot(q,q.yzx+22.71)));
}
vec3 paperSky(vec3 ray){
  float t=smoothstep(-.04,.65,ray.y);
  vec3 color=mix(skyB,skyA,t);
  vec3 sun=normalize(lightKey.xyz);
  float d=length(sun-ray);
  color+=vec3(1.,.76,.48)*(1.-smoothstep(.086,.09,d))*2.2;
  color+=vec3(.6,.22,.13)*exp(-d*6.);
  float star=step(.996,folioHash(floor(ray.xy*178.)));
  color+=star*air.x*vec3(1.5,1.7,2.);
  if(air.w>1.5){
    vec2 ring=(ray.xy-sun.xy);
    ring.y=ring.y*4.+ring.x;
    float bold=1.-smoothstep(.002,.022,abs(length(ring)-.181));
    color+=vec3(.9,.55,1.6)*bold*float(d>.09||ring.y<0.);
  }
  return color;
}
vec3 category(float kind,vec3 normalColor){
  if(style.z<.5||style.w>1.5)return normalColor;
  if(style.w>.5)return kind==7.?vec3(3.,0.,3.)*fract(gl_FragCoord.y/20.):vec3(.25);
  if(kind==0.)return vec3(0.,.75,1.5);
  if(kind==2.)return vec3(0.,0.,.75);
  if(kind==3.)return vec3(1.125,1.125,0.);
  if(kind==4.||kind==5.)return vec3(1.125,0.,0.);
  if(kind==7.)return mix(vec3(1.5,0.,0.),vec3(0.,0.,1.5),fract(gl_FragCoord.y/20.));
  return vec3(0.,.75,0.);
}`,ve=Y+Z+`
uniform vec4 pulse;
uniform bool mirrorPass;
uniform sampler2D reflected;
uniform vec2 sheetSize;
varying vec3 pos,base,original;
varying vec2 st;
varying float label;
vec3 texturePaper(vec2 p){
  float grain=folioHash(floor(p*16.));
  vec2 b=abs(fract(p*4.)-.5);
  return base*(.83+.29*grain+.09*step(.42,max(b.x,b.y)));
}
void main(){
  vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
  if(mirrorPass)n.y=-n.y;
  vec3 eye=normalize(cameraPosition-pos);
  vec3 dir=reflect(-eye,n);
  float f=pow(1.-clamp(dot(n,eye),0.,1.),5.);
  float id=floor(label+.5);
  bool figure=id==4.||id==5.;
  vec2 tex=id==2.?original.xz*.55:st;
  vec3 paint=texturePaper(tex*finishInk.z);
  if(id==2.){
    paint=mix(vec3(.014,.17,.26),skyB,.29);
    float crest=sin(original.z*9.+clock+sin(original.x*4.));
    paint+=max(0.,crest-.9)*vec3(.45,1.2,1.6);
  }
  float line=0.;
  if(pulse.x>.5&&!figure){
    for(int i=0;i<2;i++){
      float u=i==0?pulse.y:pulse.z;
      if(u<=0.||u>=1.)continue;
      vec2 dist=original.xz-(i==0?vec2(1.36,-.24):vec2(-2.7,1.5));
      float radius=i==0?5.:4.;
      float fringe=.05*sin(u*3.14159265);
      float a=wakeShape(dist,u+fringe,radius,pulse.x);
      float b=wakeShape(dist,u,radius,pulse.x);
      float c=wakeShape(dist,u-fringe,radius,pulse.x);
      vec2 offset=dist/max(.001,length(dist));
      float envelope=id==2.?1.:1.-max(abs(st.x-.5),abs(st.y-.5))*2.;
      offset*=envelope;
      paint+=vec3(texturePaper(tex+a*offset).r,texturePaper(tex+b*offset).g,texturePaper(tex+c*offset).b)-texturePaper(tex);
      line+=b*22.5;
    }
  }
  if(finishInk.x>=0.)paint=vec3(finishInk.x);
  float exposure=.28+.72*air.y;
  float ambient=(.3+.36*max(n.y,0.))*exposure*finishInk.y;
  vec3 key=normalize(lightKey.xyz);
  float direct=max(dot(n,key),0.)*lightKey.w;
  vec3 color=paint*(ambient*vec3(.89,.96,1.16)+direct*vec3(1.42,1.04,.81));
  if(id==3.)color+=paint*(1.53+air.x*1.44);
  if(id==2.){
    float shine=pow(max(dot(dir,key),0.),36.);
    vec2 ripple=vec2(.004*sin(original.z*8.+clock),.014*n.x+.009*sin(original.z*9.+clock+sin(original.x*4.)));
    vec4 twin=texture(reflected,gl_FragCoord.xy/sheetSize+ripple);
    vec3 waterSky=mix(paperSky(dir),twin.rgb,smoothstep(.05,.4,twin.a));
    color=mix(color,waterSky,.26+.51*f)+shine*vec3(1.47,.64,.19);
  }
  if(id==4.&&finishInk.w>.5){
    float r=clamp(max(base.r,max(base.g,base.b)),.02,.99);
    vec3 env=paperSky(dir);
    if(dir.y<0.)env*=vec3(.17,.27,.41);
    color=mix(color,env,r*(.42+.54*f));
  }
  color=mix(color,skyB,smoothstep(10.,57.,length(pos-cameraPosition))*.74);
  color=category(id,color+line);
  if(id==6.&&style.y>.5)color=vec3(0.,1.,0.);
  gl_FragColor=vec4(max(color,0.),figure?1.:.5);
}`,xe=Y+`
uniform sampler2D picture,sceneMap,inkMap;
uniform vec4 card;
uniform vec4 modes;
uniform float paperTime;
float grid(vec2 uv,float rate){
  vec2 q=(uv+clock*vec2(rate,-rate))*vec2(textureSize(picture,0))*.01;
  vec2 d=abs(fract(q)-.5);
  return smoothstep(.482,.496,max(d.x,d.y));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 src=texelFetch(sceneMap,px,0);
  gl_FragColor=src;
  vec2 p=(gl_FragCoord.xy-card.xy)/card.zw;
  float margin=min(min(p.x,1.-p.x)*1.75,min(p.y,1.-p.y));
  if(margin<-.027)return;
  if(margin<0.){
    vec3 rim=margin<-.022||margin>-.005?vec3(.048,.032,.039):vec3(.96,.72,.38);
    gl_FragColor.rgb=rim;
    return;
  }
  vec4 model=texture(picture,p);
  bool sky=model.a<.25;
  bool actor=model.a>.75;
  vec3 ray=normalize(vec3((p-.5)*vec2(1.55,.88),-1.));
  ray.y-=.128;
  vec3 c=sky?category(0.,paperSky(normalize(ray))):model.rgb;
  if(modes.x>.5){
    float trail=texture(inkMap,vec2(p.x,(1.-p.y)*.76)).a;
    c=mix(c,vec3(0.),trail);
  }
  if(modes.y>.5&&abs(p.y-.5)>.384&&!(actor&&modes.z>.5))c=vec3(0.);
  if(printCode.x>.5)c=vec3(float(actor));
  if((printCode.y==1.&&sky)||(printCode.y==2.&&!actor)){
    c=vec3(1.,0.,1.)*(grid(p,.05)+.5*grid(p,-.025));
  }
  if(printCode.z>.5){
    vec2 q=(p-vec2(.04,.054))/printCode.w;
    if(q.x>0.&&q.y>0.&&q.x<.19&&q.y<.096){
      vec4 art=texture(inkMap,vec2(q.x/.19,q.y/.096)*vec2(1.,-.22)+vec2(0.,1.));
      vec3 mark=printCode.z==4.?vec3(dot(art.rgb,vec3(.299,.587,.114))):art.rgb;
      c=mix(c,mark,art.a);
    }
  }
  if(modes.w>.5){
    vec3 q=fract(c*vec3(.103,.117,.097)*(2.+paperTime));
    q+=dot(q,q.zxy+22.3);
    c=fract((q.xxy+q.yzz)*q.zyx);
  }
  gl_FragColor.rgb=c;
}`,me=["OVERWORLD_CURVATURE_SIZE","NETHER_CURVATURE_SIZE","END_CURVATURE_SIZE"];function he(u,l,h,g,k){const s=_=>Number(l["Folio_"+_]??0),f=s("realm"),z=u==="EP",w=z?s(me[f]):-s("WORLD_CURVATURE_SIZE"),n=s("WATERMARK"),v=n===1||n===4||g&&(n===2||n===3&&s("tokens")>0),b=s("WHITE_WORLD")?u==="BSL"?.35:.5:-1,T=s("SILHOUETTE_BRIGHTNESS"),B=s("ATLAS_ROTATION")?1+Math.abs(Math.sin(k*.731+1.29)):1;return{bend:[s("WORLD_CURVATURE")?w:0,s("MIRROR_DIMENSION"),s("WAVE_EVERYTHING"),s("EMIN_BOAT")],finishInk:[z?[-1,1,0,.5][s("MONOTONE_WORLD")]:b,[1,T+(1-T)*h,T][s("SILHOUETTE")],B,s("REFLECTIVE_HORSES")],style:[0,s("GREEN_SCREEN_LIME"),s("COLOR_CODED_PROGRAMS"),s("tokens")],printCode:[s("BAD_APPLE"),s("DELTARUNE_BATTLE_BACKGROUND"),v?n:0,s("WATERMARK_SIZE")],modes:[s("RENKO_CUT"),s("bars"),s("EXCLUDE_ENTITIES"),s("LET_THERE_BE_COLORS")],wave:[s("SHOCKWAVE"),s("SHOCKWAVE_CROUCHING")],realm:f}}const K=[[0,0],[8,0],[8,16],[12,16],[12,10],[17,10],[17,22],[22,28],[27,22],[27,13],[31,13],[31,33],[36,27],[41,33],[41,13],[46,13],[46,22],[51,28],[56,22],[56,10],[61,10],[61,16],[65,16],[65,0],[73,0]];function ye(){const u=document.createElement("canvas");u.width=1024,u.height=768;const l=u.getContext("2d"),h=new ne(u);h.flipY=!1,h.minFilter=ce,h.generateMipmaps=!1,l.save(),l.translate(512,684);const g=l.createLinearGradient(-420,0,420,0);g.addColorStop(0,"#ffa991"),g.addColorStop(.48,"#ffeab0"),g.addColorStop(1,"#a6ffe2"),l.fillStyle=g,l.textAlign="center",l.textBaseline="middle",l.font="bold 127px serif",l.fillText("C I T A D E L",0,0,978),l.restore();let k=-1;return{map:h,trace(s){const f=s%42/42;if(k===f)return;k=f,l.clearRect(0,0,1024,588);const z=Math.min(1,f/.89)*(K.length-1);l.beginPath(),l.lineCap="round",l.lineJoin="round",l.lineWidth=6*Math.max(.01,1-Math.max(0,f-.89)/.11),l.globalAlpha=Math.min(1,(1-f)*11);for(let w=0;w<=Math.ceil(z);w++){const n=K[Math.max(0,w-1)],v=K[w],b=Math.min(1,z+1-w);l.lineTo(147+10*(n[0]+(v[0]-n[0])*b),461-9*(n[1]+(v[1]-n[1])*b))}l.stroke(),l.globalAlpha=1,h.needsUpdate=!0}}}function ge(u,l){const h=p=>new ie(1,1,{depthBuffer:p,type:se}),g=h(!0),k=h(!0),s=h(!1),f=ye(),z=new ee(47,1.75,.1,124),w=new te,n={mirrorPass:{value:!1},sheetSize:{value:new G},reflected:{value:null},wavePhase:{value:new G},clock:{value:0},paperTime:{value:0},inkMap:{value:f.map},sceneMap:{value:null},picture:{value:g.texture},skyA:{value:new F},skyB:{value:new F}};for(const p of["card","bend","finishInk","style","air","lightKey","printCode","modes","pulse"])n[p]={value:new oe};const v=pe(l),b=new X({uniforms:n,toneMapped:!1,side:ae,vertexShader:de,fragmentShader:ve}),T=new re(v,b);T.frustumCulled=!1,w.add(T);const B=new X({uniforms:n,toneMapped:!1,depthTest:!1,depthWrite:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:xe});let _=!1,R=null;const a=new F,m=new F;function y(p,S,x,C,M,A,e,t){const o=le(x.profile,x.current.minute),r=Math.min(1,Math.max(0,.5+Math.sin(o.elevation*Math.PI/180)*8)),i=S.position.x*.7+S.position.z*.27+S.matrixWorld.elements[8],c=he(l,p,r,e,i);for(const I of["bend","finishInk","style","printCode","modes"])n[I].value.fromArray(c[I]);_=!!t;const d=M?1.25:C;z.position.set(.47*Math.sin(i*.55),3.6,8),z.lookAt(0,1.92,-5),n.clock.value=d,n.wavePhase.value.fromArray(ue(d)),n.paperTime.value=M?1.25:1.25+.55*Math.sin(.21*d),c.modes[0]&&f.trace(M?24:C),!A||!c.wave[1]||!c.wave[0]?R=null:R??(R=C);const P=c.wave[1]?M?.56:R===null?0:Math.min(1,(C-R)/5):0;n.pulse.value.set(c.wave[0],(d%3.4/3.4)**(1/1.2),P**(1/1.2),0);const U=c.realm===2?1:o.night;n.air.value.set(U,r,o.warm,c.realm),n.skyA.value.set(o.a.top).lerp(a.set(o.b.top),o.t),n.skyB.value.set(o.a.horizon).lerp(a.set(o.b.horizon),o.t),c.realm===1&&(n.skyA.value.set(5771058),n.skyB.value.set(16735256)),c.realm===2&&(n.skyA.value.set(1510979),n.skyB.value.set(11959519)),l==="LUX"&&(n.skyB.value.lerp(a.set(16732859),.44),n.skyA.value.lerp(a.set(2106290),.48)),l==="CU"&&n.skyB.value.lerp(a.set(16663690),.71),l==="CR"&&n.skyA.value.lerp(a.set(409314),.67),n.lightKey.value.set(l==="LUX"?-.35:.35,.13+r*.08,-1,.42+.88*r)}return{update:y,paint(p,S){const x=u.r,{width:C,height:M}=p.image,A=Math.min(M*(_?l==="CU"?.62:.87:.235),C*(_?.92:.33)/1.75),e=A*1.75;n.card.value.set(_?(C-e)/2:C*.966-e,_?(M-A)/2:M*.12,e,A),n.sceneMap.value=p,g.setSize(Math.max(1,Math.round(e)),Math.max(1,Math.round(A))),s.setSize(C,M);const t=x.autoClear,o=x.getClearAlpha(),r=x.getRenderTarget();x.getClearColor(m);try{x.autoClear=!1,x.setClearColor(0,0),k.setSize(Math.ceil(g.width/2),Math.ceil(g.height/2)),n.sheetSize.value.set(g.width,g.height),n.mirrorPass.value=!0,n.reflected.value=null,x.setRenderTarget(k),x.clear(),x.render(w,z),n.mirrorPass.value=!1,n.reflected.value=k.texture,x.setRenderTarget(g),x.clear(),x.render(w,z)}finally{x.setClearColor(m,o),x.autoClear=t,x.setRenderTarget(r)}return S.call(u,B,s),s.texture},dispose(){w.clear();for(const p of[v,g,k,s,b,B,f.map])p.dispose()}}}function ke(u,l){let h;function g(){h==null||h.dispose(),h=null}return{dispose:g,get active(){return!!h},begin(k,...s){if(!k.enabled||!k.folioActive||!u.params.enabled)return g();h??(h=ge(u,l)),h.update(k,...s)},finish(k,s,f){const z=k.tComp.value;try{return k.tComp.value=h.paint(z,s),f()}finally{k.tComp.value=z}}}}export{he as foldSettings,ke as postcard};
