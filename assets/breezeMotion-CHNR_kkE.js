const e=`vec3 monsoon(vec3 p,float time){
  vec3 q=vec3(p.x,p.y*.5,p.z);
  float t=time*170.;
  vec3 drift=sin(t*vec3(.0127,.0089,.0114));
  float a=q.x-q.z;
  vec3 arg=vec3(a+q.y,q.x,q.y-a)+drift.yzx+drift.zxy+vec3(.0224,.0015,.0063)*t;
  return sin(arg)*vec3(.012,0.,.032)*(1.+sin(q.x+q.y+t*.0027));
}
`,a=`
attribute vec3 garden;
uniform vec4 gardenAir; // seconds, rain, daylight, shadow motion
uniform vec4 gardenParts; // pads, stalks, vines, ground foliage
uniform vec4 gardenStyle; // roof test, rain ratio, interaction, upward normals
uniform vec3 gardenWalker;
uniform vec2 gardenWave;
const float gardenTau=6.28318530718;
float gardenHash(vec2 x){
  vec3 q=fract(vec3(x,x.x)*.1031);
  q+=dot(q,q.yzx+33.33);
  return fract(q.z*(q.x+q.y));
}
float gardenNoise(vec2 v){
  vec2 f=fract(v),i=floor(v);
  f=f*f*(3.-2.*f);
  vec2 x=vec2(1.,0.);
  vec2 a=mix(vec2(gardenHash(i),gardenHash(i+x.yx)),vec2(gardenHash(i+x),gardenHash(i+1.)),f.x);
  return mix(a.x,a.y,f.y);
}
${e}vec3 tidalGarden(vec3 p,float t,float sky,float rain){
  float exposed=mix(1.,clamp((sky-.87)*10.,0.,1.),gardenStyle.x);
  if(garden.x==1.){
    vec2 w=sin(vec2(4.2,3.)*t+vec2(.98,.7)*p.x-vec2(1.96,1.4)*p.z);
    return vec3(0.,.0125*exposed*(w.x+w.y),0.);
  }
  float ratio=gardenStyle.y;
  vec3 bend=monsoon(p,t);
  if(ratio>1.)bend=mix(bend,monsoon(p,t*ratio),rain);
  bend*=mix(1.,ratio,rain)*exposed;
  if(garden.x==2.)return .75*bend;
  if(gardenStyle.z>.5){
    vec3 d=p+bend-gardenWalker;
    float span=length(d);
    float near=max(0.,5./max(2.,length(d*vec3(8.,2.,8.)-vec3(0.,2.,0.)))-.625);
    float fade=clamp(2./max(.001,span)-1.,0.,1.);
    bend.xz+=d.xz*near*fade*(garden.x==6.?1.:2.);
  }
  return bend;
}
vec3 shoreGarden(vec3 p,float t,float sky,float rain){
  bool ivy=garden.x==3.;
  #ifdef GARDEN_LUX
    float multiplier=sky*sky*sky*mix(.4+.6*gardenAir.z,1.,rain)*(1.+rain);
    if(garden.x==1.){
      vec2 q=vec2(.7,.5)*t+p.x*vec2(.14,.10)+p.z*vec2(.07,.2);
      vec2 w=sin(q*gardenTau);
      return vec3(0.,.025*multiplier*(w.x+w.y),0.);
    }
    float tempo=ivy?1.25:1.15;
  #else
    float multiplier=1.;
    float tempo=ivy?1.25:1.;
  #endif
  vec3 cell=.35*p+t*tempo;
  vec3 v=vec3(gardenNoise(cell.yz),gardenNoise(cell.xz+.333),gardenNoise(cell.xy+.667))-.5;
  v*=ivy?vec3(.06):vec3(.15,.06,.15);
  #ifdef GARDEN_LUX
    v*=multiplier*.4;
  #else
    if(!ivy){
      vec3 delta=p-gardenWalker+vec3(0.,.62,0.);
      v+=delta*vec3(1.,.25,1.)*max(0.,2./max(1.,length(delta*vec3(4.,2.,4.)))-.35);
    }
  #endif
  return v;
}
vec3 mapleGarden(vec3 p,float t,float sky){
  float w=48.*3.14159265*gardenWave.y*t;
  float a=.065*gardenWave.x*(.72+.5*sin(t+.005*(p.x+p.y+p.z)));
  if(garden.x==5.)return a*sky*vec3(1.,.2,1.)*sin(vec3(.0063,.0224,.0015)*w*1.5-p);
  vec2 d=a*max(.5,sky)*(.1+sin(4.*w*vec2(.0063,.0015)-p.xz+.05*p.y));
  return vec3(d.x,-length(d),d.y);
}
vec3 wildGrain(vec3 p,float t,float sky,float rain){
  float weight=pow(clamp(sky*1.5-.5,0.,1.),4.);
  if(garden.x==2.){
    float tick=t*3.14159265;
    vec2 slow=3.*sin(tick/vec2(12.2,15.2))-1.5;
    float phase=(2.*(p.x+p.z)+slow.x+slow.y)*.1;
    float a=.004+.024*sin(tick/28.+p.x+p.z);
    vec3 d=vec3(1.,0.,1.)*sin(tick/2.8+phase)*a;
    vec2 fast=3.*sin(tick/vec2(4.48,5.68))-1.5;
    float b=(.015+.005*sin(tick/28.+.5*(p.x+p.y)))*(1.+2.*rain);
    vec2 swing=sin(tick/.72+1.6*(fast.x+fast.y+vec2(2.*p.z)));
    d+=b*vec3(swing.x,sin(tick/.44+fast.x+fast.y+2.*(p.x+p.z))/3.,swing.y);
    return weight*d;
  }
  vec2 seed=p.xz/6.;
  float x=p.x+sin(.5*p.z)+5.*gardenNoise(seed);
  float f=gardenNoise(p.xz-vec2(t/3.,0.));
  float gust=gardenNoise((p.xz*vec2(2.,8.)-vec2(t*15.,0.))*.1);
  gust=mix(.85,1.,rain)*mix(mix(gust*gust,gust,rain),.5,.25*rain);
  vec2 mild=sin(t*vec2(5.5,5.9732)-x*vec2(1.1,1.174)+vec2(21.*f,0.))*vec2(5.,1.)+vec2(5.,0.);
  vec2 strong=sin(t*vec2(8.,6.732)-x*vec2(.9,1.274)+vec2(13.,1.)*f)*vec2(15.,6.)+vec2(15.,0.);
  vec2 q=radians(2.*mix(mild*clamp(2.*gust,.2,1.),strong,clamp(2.*gust-1.,0.,1.)));
  return .5*weight*vec3(sin(q.x),cos(q.x+q.y)-1.,sin(q.y));
}
vec3 gardenShift(vec3 p){
  float part=garden.x==1.?gardenParts.x:garden.x==2.?gardenParts.y:garden.x==3.?gardenParts.z:gardenParts.w;
  if(part==0.||garden.y==0.)return vec3(0.);
  #ifdef GARDEN_DEPTH
    if(gardenAir.w==0.)return vec3(0.);
  #endif
  float t=gardenAir.x,sky=garden.z,rain=gardenAir.y;
  #if defined(GARDEN_LUX) || defined(GARDEN_BSL)
    vec3 d=shoreGarden(p,t,sky,rain);
  #elif defined(GARDEN_BL)
    vec3 d=mapleGarden(p,t,sky);
  #elif defined(GARDEN_ITT)
    vec3 d=wildGrain(p,t,sky,rain);
  #else
    vec3 d=tidalGarden(p,t,sky,rain);
  #endif
  return garden.y*d;
}
`;export{a as g,e as m};
