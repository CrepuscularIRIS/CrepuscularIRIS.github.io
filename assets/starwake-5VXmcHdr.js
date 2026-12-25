import{aV as L,R as z,q as U,L as B,a1 as H,B as q,ag as C,au as G,a7 as O,ah as Y,ay as W,V as I,aH as K,n as F,v as X,a9 as j,dM as V,a_ as Z}from"./index-uakagQcP.js";const k=t=>Math.max(0,Math.min(1,t));function b(t,i){const n=Math.imul(t,73856093)^Math.imul(i,19349663),o=Math.imul(n^n>>>16,2146121005);return((o^o>>>15)>>>0)/4294967296}function M(t,i){const n=Math.floor(t),o=Math.floor(i),e=t-n,r=i-o,p=e*e*(3-2*e),v=r*r*(3-2*r);return(1-v)*((1-p)*b(n,o)+p*b(n+1,o))+v*((1-p)*b(n,o+1)+p*b(n+1,o+1))}function J(t=1024){const i=t/2,n=new Uint8Array(t*i*4),o=[],e=[];for(let r=0;r<t;r++){const p=((r+.5)/t-.5)*2*Math.PI;o.push(Math.sin(p)),e.push(Math.cos(p))}for(let r=0;r<i;r++){const p=((r+.5)/i-.5)*Math.PI,v=Math.sin(p),g=Math.cos(p);for(let y=0;y<t;y++){const a=o[y]*g,d=e[y]*g,f=a-.31*d,u=v+.58*d,s=M(4*f+75,4*u+22),c=M(12*f+s,12*u-12),w=M(35*f+c,35*u+2*s),m=M(120*f+w,120*u+c),l=b(y+91,r),h=.39*s+.28*c+.19*w+.1*m+.04*l,x=.79*v-.48*d-.37*a+(h-.5)*.29,T=Math.exp(-1250*(x+.048*(c-.5))**2),S=Math.exp(-4*((a+.21)**2+(v-.43)**2+(d-.86)**2)),D=Math.exp(-60*x*x),N=Math.exp(-9*x*x),R=(.24*N+.76*D)*(.55+.59*S)*(.4+.79*h)*(1-.8*T),_=(l**28+m**16)*N*.25,E=D*S*Math.max(0,w-.32)*.74,A=4*(y+t*r);n[A]=255*k(.77*R+E+_),n[A+1]=255*k(.81*R+.57*E+_),n[A+2]=255*k(R+.065*N+.15*E+_);const P=k((h-.38)*3)*Math.exp(-14*(v-.42-.2*a)**2);n[A+3]=255*k(.12*N+.42*P+.68*l**110)}}return n}function Q(){const t=new L(J(),1024,512);return t.wrapS=z,t.magFilter=U,t.minFilter=B,t.generateMipmaps=!0,t.needsUpdate=!0,t}function $(t){const i=new H;i.name="Observation deck";const n=new Set,o=s=>(n.add(s),s),e=(s,c,w,m)=>o(new F({color:s,metalness:c,roughness:w,emissive:m})),r=e(12618306,.65,.34,6174235),p=e(1587019,.56,.31,861492),v=e(7111058,.76,.26,1450801),g=e(8676680,.1,.74,2168078),y=[6501152,7616800,6959134].map(s=>e(s,.03,.56,4006164)),a=o(new q),d=o(new C(1,1,1,24));function f(s,c,w,m,l,h=1,x=1,T=1){const S=new X(s,c);return S.position.set(w,m,l),S.scale.set(h,x,T),i.add(S),S}function u(s,c,w,m,l,h){return f(d,s,c,w,m,l,h,l)}f(a,p,0,-.12,0,4.08,.18,4.4);for(let s=-10;s<=10;s++)f(a,y[(s+12)%3],s*.19,-.024,0,.186,.056,4.36);for(const s of[-1,1]){const c=s*1.79;for(let l=-1;l<=1;l++){const h=l*1.89;u(p,c,.5,h,.058,1);for(const x of[.06,.39,.72,.97])u(r,c,x,h,x===.06?.124:.069,.057);for(const x of[-1,1])u(v,c+x*.09,.096,h,.018,.025)}f(a,y[0],c,1.024,0,.154,.098,3.95),f(a,r,c,.976,0,.163,.024,3.96);for(const l of[.39,.72])u(v,c,l,0,.022,3.79).rotation.x=Math.PI/2;const w=o(new G({color:s===1?new O(4,.36,.07):new O(.1,2.6,1.76)})),m=1.89;for(const l of[1.14,1.54])u(p,c,l,m,.16,.092);for(const l of[1.18,1.49])u(r,c,l,m,.154,.029);u(w,c,1.34,m,.117,.3);for(let l=0;l<6;l++){const h=l*Math.PI/3;u(r,c+.127*Math.cos(h),1.34,m+.127*Math.sin(h),.009,.33)}for(let l=1;l<=5;l++)u(p,c,1.18+l*.052,m,.119,.007);u(r,c,1.61,m,.073,.073),f(o(new Y(.047,.009,8,24)),r,c,1.682,m),u(p,s*.68,.31,1.91,.044,.62),u(r,s*.68,.625,1.91,.077,.035)}for(const s of[.3,.56]){const c=[-1.79,-.68,.68,1.79];for(let w=1;w<c.length;w++){const m=c[w-1],l=c[w],h=new W([new I(m,s,1.91),new I((m+l)/2,s-.14,1.91),new I(l,s,1.91)]);f(o(new K(h,20,.017,6,!1)),g,0,0,0)}}return t.add(i),{show(s){i.visible=!!s,s&&(i.rotation.y=s==="deck"?0:Math.PI,i.position.set(.5,-5.28,s==="deck"?48:-18),i.updateMatrixWorld(!0))},dispose(){i.removeFromParent();for(const s of n)s.dispose()}}}const ee=`
float swDust(vec2 p,float cut){
  float w=.5,s=0.;
  for(int i=0;i<8;i++){
    if(i==5&&swTide.z>.5)break;
    s+=w*skyNoise(p);
    p=mat2(1.6,1.2,-1.2,1.6)*p+vec2(14.73,25.22);
    w*=.5;
  }
  return (smoothstep(cut,1.,s)-cut)/(1.-cut);
}
vec3 swTidalDust(vec3 d,float night){
  float h=d.y*min(1.,night*2.);
  if(swTide.y<=0.||h<.01)return vec3(0.);
  float t=uUpperTime*.003+15.;
  vec2 uv=d.xz/(d.y+.75*length(d.xz))+vec2(uUpperTime*.006,0.);
  vec2 wind=vec2(sin(.35*t),cos(.3*t))*5.*t;
  vec2 p=uv*3.5+vec2(11.5,8.9);
  float tide=sin(t)*.05;
  float a=swDust(p+wind*vec2(.027,.025),.24+tide);
  float b=smoothstep(0.,1.,swDust(.9*(p+.03*wind),.33-tide));
  float c=smoothstep(0.,1.,swDust(.9*(p+.021*5.*t*vec2(sin(.35*t),cos(.35*t))),.25+.06*cos(.3*t)));
  vec3 light=mix(a*vec3(.41,.64,.97)+b*vec3(.81,.55,.21),vec3(.51,.81,.98),c);
  float opacity=max(0.,mix(.5+.2*sin(.23*t+uv.x-uv.y)+.4*a+.2*b,1.,c));
  vec2 cell=floor(uv*256.);
  float stars=max(0.,skyHash2(cell)*skyHash2(cell+13.7)-.6);
  float halo=1.-pow(min(1.,abs(dot(d,uSunDir))),8.);
  return max(vec3(0.),light)*swTide.y*halo*h*h*opacity*min(1.,pow(opacity,4.))*(.42+2.8*stars*stars);
}
vec3 swPolar(vec3 d,float night,bool bsl){
  float strength=bsl?swLow.w*night:clamp(sqrt(clamp(d.y*1.5-.225,0.,1.))+night-1.,0.,1.)*(1.-.9*d.y);
  if(strength<=0.||(!bsl&&swTide.x<.5))return vec3(0.);
  #ifdef SEA_MIRROR
    int count=bsl?12:10;
  #else
    int count=bsl?24:25;
  #endif
  vec2 axis=d.xz/d.y;
  vec3 light=vec3(0.);
  float t=uUpperTime;
  for(int i=0;i<25;i++){
    if(i>=count)break;
    float f=(float(i)+.5)/float(count);
    if(bsl){
      vec2 q=axis*(.032+.028*f);
      float grazing=sqrt(max(0.,1.-3.75*length(q)));
      q+=cameraPosition.xz*.00004;
      q+=vec2(q.y,-q.x)*.3;
      vec2 wind=vec2(t*.000125,sin(t*.05)*.00025);
      float a=skyNoise(1024.*(q*.0625+wind*.25)+vec2(8.13,3.17));
      float b=skyNoise(1024.*(q*.03125+wind*.15)+vec2(3.12,-1.78));
      float mask=max(0.,1.-6.*(d.y+1.)*abs(a+b-1.));
      mask*=skyNoise(128.*q+256.*wind)*(.75+.5*skyNoise(1024.*(q+wind*16.)));
      light+=mix(swLow.rgb,swHigh.rgb,pow(f,.4))*(mask*mask*3.*grazing*exp2(-6.*f));
    }else{
      float depth=pow((float(i)+5.5)/(float(count)+(count==10?10.:5.)),2.);
      vec2 p=axis*(.8+depth)*11.+cameraPosition.xz*.0075+vec2(.04*t,0.);
      bool tiles=swTide.x<1.5;
      vec2 uv=(tiles?floor(p):p)*.0007;
      float fold=skyNoise(uv*192.+vec2(4.37,7.13));
      float sheet=pow(1.-abs(fold*2.-1.),16.);
      float shimmer=tiles?pow(skyNoise(uv*25600.+t*.256),1.5):
        skyNoise(uv*768.+t*.256)*skyNoise(uv*1280.-t*.256);
      float edge=1.-depth;
      light+=mix(vec3(7.,2.2,12.),vec3(6.,16.,12.),pow(edge,4.))*edge*sheet*shimmer*(tiles?1.3:1.8);
    }
  }
  return light*strength/float(count);
}
vec3 swSolas(vec3 d,vec3 moon,float night,float dry,float occlusion){
  float space=swSky.z;
  float height=sqrt(d.y);
  float visibility=mix(pow(night,4.)*dry,1.,space)*mix(height,d.y*.5+.5,space)*swSky.x;
  if(visibility<=.1)return vec3(0.);
  vec2 disk=d.xz/(1.+d.y);
  vec2 drift=disk+uUpperTime*.001+cameraPosition.xz*.00001;
  float floorNoise=(1.-height)*.25;
  float coarse=max(0.,skyNoise(drift*4.+vec2(1.83,5.6))-.2);
  float medium=max(floorNoise,skyNoise(drift*8.+11.93)-.175);
  float fine=max(floorNoise,skyNoise(drift*32.+2.87)-.075);
  float mu=max(0.,dot(d,moon));
  float cloud=6.*(.25+.75*coarse)*medium*(.25+.75*fine)*d.y*pow(max(0.,1.-d.y),1.5-.5*mu);
  vec3 blue=vec3(.3,.5+3.*medium*medium*medium,1.);
  vec3 mist=blue*(cloud+9.*cloud*cloud*cloud)*height*(.5+.5*mu)*swSky.y*night*(1.-swClimate.z)*(1.-pow(space,.25));
  vec2 uv=vec2(.5,.5)+(disk.yx+uUpperTime*.0001)*vec2(.75,.375);
  vec3 swirl=textureLod(swAtlas,uv,0.).rgb;
  float opacity=clamp(length(swirl)*1.55,0.,1.);
  vec3 way=swirl*length(swirl)*pow(opacity,6.-3.*space)*mix(vec3(.12,.19,.29),vec3(.25),.5+.25*space);
  #ifdef SEA_MIRROR
    way*=3.;
  #endif
  return (way+mist*.35)*visibility*(1.-occlusion);
}
`,se=`
vec2 swLocal(vec3 d,vec3 centre){
  vec3 axis=normalize(cross(vec3(.00001,1.,0.),centre));
  return vec2(dot(d,axis),dot(d,cross(centre,axis)));
}
float swMoonMap(vec2 p){
  vec2 q=p*.104+vec2(1.55,3.89);
  float rock=.22+.97*skyFbm(q*19.);
  for(int i=0;i<3;i++){
    float k=float(i)+1.;
    vec2 uv=q*(51.*k);
    vec2 id=floor(uv);
    float radius=.09+.2*skyHash2(id+23.);
    float r=length(fract(uv)-.5+.24*(skyHash2(id)-.5));
    rock+=.19*exp(-1300.*(r-radius)*(r-radius))-.28*(1.-smoothstep(.0,radius,r));
  }
  return max(.16,rock);
}
float swLunarSample(vec2 p,bool linear){
  vec2 grid=p*16.-.5;
  if(!linear)return swMoonMap((floor(grid+.5)+.5)/16.);
  vec2 cell=(floor(grid)+.5)/16.,f=fract(grid);
  vec2 du=vec2(1./16.,0.);
  return mix(mix(swMoonMap(cell),swMoonMap(cell+du),f.x),mix(swMoonMap(cell+du.yx),swMoonMap(cell+du.xx),f.x),f.y);
}
vec3 swBody(vec3 d,vec3 axis,bool moon,int pack,float dry){
  float alignment=clamp(dot(d,axis),0.,1.);
  if(alignment<.86)return vec3(0.);
  float night=uTwilight.z;
  float visible=moon?night:uTwilight.w;
  if(visible<=.0001)return vec3(0.);
  vec3 pigment=moon?vec3(.68,.8,1.):uSunColor;
  vec2 uv=swLocal(d,axis);
  float angle=acos(alignment);
  float radius=moon?.039:.034;
  bool pixel=false;
  float gain=moon?1.4:4.2;
  float haze=(moon?.16:.24)*pow(alignment,180.);
  float strength=1.;
  if(pack==0){
    pixel=moon?swDisc.y>.5:swDisc.x>.5;
    if(!pixel)radius=radians(moon?swDisc.w:swDisc.z);
    if(!pixel&&!moon){
      float limb=sqrt(max(0.,1.-pow(clamp(angle/radius,0.,1.),2.)));
      pigment*=pow(vec3(limb),vec3(.429,.522,.614));
      gain*=.00061/max(.000001,1.-cos(radius));
    }
  }else if(pack==1){
    pixel=swDisc.x<.5;
    visible*=mix(sqrt(max(0.,d.y)),1.,swSky.z)*(1.-swClimate.z);
    radius=.0423;
    gain=moon?2.:9.6;
  }else if(pack==4){
    pixel=swDisc.x<.5;
    float k=moon?swSky.w:swSky.z;
    gain=k*k*(moon?.66:3.);
    haze=k*k*pow(alignment,moon?256.:192.)*(moon?.022:.07);
    if(swDisc.y>.5){
      float h=max(0.,d.y*.98+.02);
      strength=smoothstep(0.,1.,1.-pow(max(0.,1.-h),8.));
      haze*=smoothstep(0.,1.,1.-pow(max(0.,.93-.93*d.y),8.));
    }
    if(!pixel)radius=swDisc.z<.5?sqrt((moon?.006:.014)*swDisc.w):(moon?.05:.08)*swDisc.w;
  }else if(pack==5&&moon){
    if(swDisc.x>.5)gain=1.9*swSky.y;
    radius=.05;
  }
  vec2 p=uv/radius;
  float r=angle/radius;
  float disc=1.-smoothstep(.96,1.01,r);
  if(pixel){
    vec2 cell=floor(abs(p)*8.);
    disc=step(max(cell.x,cell.y),7.);
    gain*=1.-.31*step(5.,max(cell.x,cell.y))-.15*step(6.,min(cell.x,cell.y));
  }else if(pack==4){
    float sdf=length(max(abs(p)*1.667-1.,vec2(0.)));
    disc=pow(swDisc.z<.5?1.-smoothstep(0.,1.,r*r):1.-smoothstep(0.,.667,sdf),3.);
  }else if(pack==1&&!moon){
    disc=max(0.,pow(alignment,1024.)-.4)/.6;
  }
  if(moon&&disc>0.){
    float phase=swPhase.x;
    float terminator=p.x*sin(phase)+sqrt(max(0.,1.-dot(p,p)))*cos(phase);
    float illuminated=phase==0.?1.:smoothstep(-.055,.055,terminator);
    float rock=pack==5?(swDisc.x>.5?swLunarSample(p,swDisc.y>.5):1.):pixel?swLunarSample(p,false):swMoonMap(p);
    disc*=mix(.055,1.,illuminated)*rock;
    if(pack==0&&!pixel){
      disc*=rock*(1.+1.4*pow(clamp(r,0.,1.),8.));
      gain=.98;
    }
  }
  return pigment*visible*dry*(strength*disc*gain+haze);
}
vec3 swSpectrum(float p){
  // Violet to red. Soft overlapping emission bands in linear display space.
  vec3 delta=(p-vec3(.81,.54,.23))*vec3(5.6,6.7,6.);
  return exp(-delta*delta)+vec3(.28,.01,.45)*exp(-210.*(p-.075)*(p-.075));
}
vec3 swBow(vec3 d,int pack,float dry){
  float sun=uSunDir.y;
  if(sun<=.0||swRings.x<=0.||d.y<=.0||dry<=0.)return vec3(0.);
  float wet=swClimate.z;
  float mu=clamp(-dot(d,uSunDir),0.,1.);
  vec3 bow=vec3(0.);
  if(pack==0){
    float deg=degrees(acos(mu));
    float a=(deg-40.)*.25,b=(48.5-deg)/3.;
    if(a>0.&&a<1.)bow+=3.*swSpectrum(a)*sin(3.14159*a);
    if(b>0.&&b<1.)bow+=.5*swSpectrum(b)*sin(3.14159*b);
    vec3 air=mix(vec3(1.,.75,.5),vec3(1.),1.-pow(1.-d.y,2.));
    bow*=air*air*uSunColor*.25*wet;
  }else if(pack==1){
    float solar=clamp(sun,0.,1.);
    float interp=solar*solar;
    float time=fract(swPhase.w-.25);
    vec2 pos=vec2(mix(d.x,d.z,interp),d.y)/(d.y+.65*length(d.xz));
    pos.x+=interp+2.5-5.*time;
    float radius=clamp(1.-length(pos)/1.75,0.,1.)/.05;
    vec3 f=vec3(radius)-vec3(0.,.5,1.);
    bow=(smoothstep(vec3(0.),vec3(1.),f)-smoothstep(vec3(1.),vec3(2.),f))*.65;
    bow*=swRings.x*wet*d.y*pow(uTwilight.w,3.);
  }else if(pack==2||pack==3){
    float hour=clamp((sun-.1)/.15-8.*pow(sun,8.),0.,.85);
    if(swRings.x<2.)hour*=sqrt(max(0.,wet-.333)*1.5);
    if(swRings.y<2.&&mu>.01){
      vec2 grid=floor(45.*swLocal(d,-uSunDir)/mu)/45.;
      mu=inversesqrt(1.+dot(grid,grid));
    }
    float p=clamp(1.-(.75-mu)*16.,0.,1.);
    float c=pow(p,1.4+max(p-.5,0.)*1.6);
    c=smoothstep(0.,1.,c)*.85;
    bow=(swSpectrum(c)+swSpectrum(c-.1)+swSpectrum(c+.1))/3.;
    bow.r+=26.*pow(max(p-.5,0.),2.)*(1.-p);
    bow*=vec3(.75,.225,.75)*hour*pow(3.7*p*(1.-p),4.);
  }
  return bow*dry*smoothstep(0.,.05,d.y);
}
`,te=`
uniform sampler2D swAtlas;
uniform vec4 swClimate,swPhase,swSky,swDisc,swTide,swLow,swHigh,swRings;
vec2 swSurvey(vec3 d){
  // Rotate the survey about a tilted celestial pole. Sin and cos cross
  // midnight continuously and all lookups wrap at the longitude seam.
  vec3 axis=normalize(vec3(.29,.79,.51));
  vec3 q=d*swPhase.z+cross(axis,d)*swPhase.y+axis*dot(axis,d)*(1.-swPhase.z);
  return vec2(atan(q.x,q.z)*.15915494,asin(clamp(q.y,-1.,1.))*.31830989)+.5;
}
vec3 swGalaxy(vec3 d,vec3 base,float night){
  vec2 uv=swSurvey(d);
  vec4 texel=textureLod(swAtlas,uv,0.);
  vec3 linear=mix(texel.rgb/12.92,pow((texel.rgb+.055)/1.055,vec3(2.4)),step(.04045,texel.rgb));
  mat3 wide=mat3(.627404,.069097,.016391,.329283,.91954,.088013,.043313,.011363,.895596);
  vec3 tint=vec3(.75,.66,1.)*swSky.x;
  vec3 spiral=wide*linear*tint*(.05+clamp((.1-uSunDir.y)/.35,0.,1.));
  float intensity=dot(spiral,vec3(.2126,.7152,.0722));
  vec3 colour=max(vec3(0.),2.*spiral-intensity);
  vec3 painted=vec3(.34,.66,.91)*texel.a*texel.a*swSky.y*night;
  float clear=1.-clamp(85.*dot(painted,vec3(1.)),0.,1.);
  return base*(1.+intensity*2.)*clear+painted+colour;
}
float swPinpricks(vec3 d,bool bsl){
  vec2 p=d.xz/(d.y+length(d.xz));
  p+=cameraPosition.xz*.00025+vec2(uUpperTime*.003125,0.);
  vec2 id=floor(p*409.6);
  float point=skyHash2(id)*skyHash2(id+11.12)*skyHash2(id+23.13);
  if(bsl)return max(0.,point-.8125)*5.*sqrt(sqrt(d.y));
  return point>.79?.48:0.;
}
vec3 swBox(vec3 d,bool bsl,float night){
  vec2 uv=swSurvey(d);
  bool smoothPlate=bsl||swSky.w>.5;
  if(!smoothPlate)uv=(floor(uv*vec2(1024.,512.))+.5)/vec2(1024.,512.);
  float stencil=textureLod(swAtlas,uv,0.).a;
  float opacity=bsl?swSky.y:swSky.z;
  float gain=bsl?swSky.x:swSky.y;
  vec3 light=mix(vec3(.3,.47,1.),vec3(1.,.43,.21),stencil);
  return light*stencil*stencil*gain*opacity*night;
}
`,oe=`
vec3 swFirmament(vec3 d,vec3 base){
  int pack=int(swClimate.x);
  float night=uTwilight.z,dry=1.-swClimate.y;
  // The authored moon in the hallway faces inland. In the deck study
  // the moon climbs over the water and reaches its apex at midnight.
  vec3 moon=normalize(vec3(.23+.48*swPhase.y,.14+.33*swPhase.z,1.));
  vec3 bodies=swBody(d,uSunDir,false,pack,dry)+swBody(d,moon,true,pack,dry);
  if(d.y<=.001)return bodies;
  vec3 stars=base;
  if(pack==0){
    stars=swGalaxy(d,base,night);
  }else if(pack==1){
    float swOcclusion=0.;
    stars+=swSolas(d,moon,night,dry,swOcclusion);
  }else if(pack<4){
    stars+=swTidalDust(d,night)+swPolar(d,night,false);
  }else if(pack==4){
    stars=swBox(d,true,night)+swPolar(d,night,true)*dry;
    if(swHigh.w>.5)stars+=night*vec3(.84,.94,1.)*swPinpricks(d,true);
  }else{
    stars=swBox(d,false,night);
    if(swSky.x>1.5)stars+=night*swSky.y*vec3(.77,.9,1.)*swPinpricks(d,false);
    else if(swSky.x>.5){
      vec2 p=swSurvey(d)*vec2(265.,133.);
      float seed=skyHash2(floor(p));
      float core=length(fract(p)-.5);
      stars+=night*step(.943,seed)*exp(-95.*core*core)*mix(vec3(.43,.66,1.),vec3(1.,.78,.44),skyHash2(floor(p)+4.3));
    }
  }
  return bodies+swBow(d,pack,dry)+stars*dry*smoothstep(0.,.13,d.y);
}
`;function ae(t){const i=(n,o)=>{if(!t.includes(n))throw Error("Missing marine sky marker "+n);t=t.replace(n,`
#ifdef STARWAKE
`+o+`
#else
`+n+`
#endif
`)};return i("vec3 customNight(vec3 d);",`vec3 customNight(vec3 d);
vec3 swFirmament(vec3 d,vec3 base);`),i("col += uSunColor * (disc * uSunPower + pow(sd, 900.0) * uSunPower * 0.6);",""),i("if(!legacySky)col+=customNight(d);","col+=swFirmament(d,legacySky?vec3(0.):customNight(d)); legacySky=false;"),i("if (uMoon > 0.0) {","if(false){"),i("if (uRainbow > 0.0 && sunUp > 0.1 && h > 0.0) {","if(false){"),t.includes("vec3 stars=tint*glow*uNightSky.x*uGalaxy;")&&i("vec3 stars=tint*glow*uNightSky.x*uGalaxy;","vec3 stars=vec3(0.);"),t+`
#ifdef STARWAKE
`+te+ee+se+oe+`
#endif
`}function ie(t,i){const n=t.starProfile,o=V[n],e=f=>t["Starwake_"+o+"_"+f],r=t.starPhase,p=!r,v=t.starWeather===3,g=t.starWeather===2?1:0,y=t.starWeather===1?.82:g,a=2*Math.PI*i/1440,d={swClimate:[n,g,y,+v],swPhase:[r*Math.PI/4,Math.sin(a),Math.cos(a),i/1440],swSky:[0,0,0,0],swRings:[0,0,0,0],swDisc:[0,0,0,0],swTide:[0,0,0,0],swLow:[0,0,0,0],swHigh:[0,0,0,0]};if(o==="PH")d.swSky=[e("GALAXY")?e("GALAXY_INTENSITY"):0,e("CUSTOM_SKY")?e("CUSTOM_SKY_BRIGHTNESS"):0,0,0],d.swRings[0]=+e("RAINBOWS"),d.swDisc=[+e("VANILLA_SUN"),+e("VANILLA_MOON"),e("SUN_ANGULAR_RADIUS"),e("MOON_ANGULAR_RADIUS")];else if(o==="SOL")d.swSky=[e("MILKY_WAY")?e("MILKY_WAY_BRIGHTNESS"):0,e("GENERATED_NIGHT_NEBULA")?e("GENERATED_NIGHT_NEBULA_BRIGHTNESS"):0,Math.min(1,t.starHeight/e("KARMAN_LINE")),0],d.swDisc[0]=+e("ROUND_SUN_MOON"),d.swRings[0]=e("RAINBOW")&&!v?e("RAINBOW_BRIGHTNESS"):0;else if(o==="BSL"){const f=s=>["R","G","B"].map(c=>(e("AURORA_"+s+c)*e("AURORA_"+s+"I")/255)**2),u=e("AURORA");d.swLow=[...f("L"),+(u===2||u===1&&v)],d.swHigh=[...f("H"),+e("STARS")],d.swDisc=[+e("SHADER_SUN_MOON"),+e("SUN_MOON_GROUND"),e("SHADER_SUN_MOON_SHAPE"),e("SHADER_SUN_MOON_SIZE")],d.swSky=["SKYBOX_INTENSITY","SKYBOX_OPACITY","SUN_INTENSITY","MOON_INTENSITY"].map(e)}else if(o==="ITT")d.swSky=[e("STAR_TYPE"),e("SKY_TEXTURE_BRIGHTNESS"),+e("SKYBOX_TEXTURE"),+e("BILINEAR_SKYBOX_TEXTURE")],d.swDisc=[+e("MOON_TEXTURE"),+e("BILINEAR_MOON_TEXTURE"),0,0];else{const f=(s,c)=>e(s)===-1?o==="CR"?1:c:e(s),u=[!0,p,v,p&&v,p||v][e("AURORA_CONDITION")];d.swTide=[u?f("AURORA_STYLE_DEFINE",2):0,e("NIGHT_NEBULAE")===1?e("NIGHT_NEBULA_I")/100:0,+(Z(t,o)<3),0],d.swRings=[e("RAINBOWS"),f("RAINBOW_STYLE_DEFINE",4),0,0]}return d}function ne(t){let i;const n=new Set,o={swAtlas:{value:null}};for(const a of["Climate","Phase","Sky","Disc","Tide","Rings","Low","High"])o["sw"+a]={value:new j};let e=!1,r,p;function v(a){a.fragmentShader=ae(a.fragmentShader),a.vertexShader=a.vertexShader.replace("max(uCloudStudy,uCustomSky)>.5","swProject(max(uCloudStudy,uCustomSky))>.5").replace("vDir = uCustomSky>.5","vDir = swProject(uCustomSky)>.5"),a.vertexShader=`#ifdef STARWAKE
#define swProject(x) 1.0
#else
#define swProject(x) x
#endif
`+a.vertexShader,n.add(a),Object.assign(a.uniforms,o),e&&(a.defines.STARWAKE=1)}function g(a,d){var c;if(r===a&&p===d)return;r=a,p=d;const f=!!(a.enabled&&a.starwakeActive);if(f!==e){e=f;for(const w of n)f?w.defines.STARWAKE=1:delete w.defines.STARWAKE,w.needsUpdate=!0}if(f&&[0,1,4,5].includes(a.starProfile)?(c=o.swAtlas).value??(c.value=Q()):o.swAtlas.value&&(o.swAtlas.value.dispose(),o.swAtlas.value=null),!f)return;const s=ie(a,d);for(const[w,m]of Object.entries(s))o[w].value.fromArray(m)}function y(a){a&&(i??(i=$(t))),i==null||i.show(a)}return{bind:v,tick:g,frame:y,dispose(){var a;i==null||i.dispose(),(a=o.swAtlas.value)==null||a.dispose(),o.swAtlas.value=null,n.clear()}}}export{ie as starState,ne as starwake};
