import{v as h,k as y}from"./WorldCanvas-CwpRuNoz.js";import{G as g,O as u,K as w,au as x,o as k,a1 as b}from"./index-B_hssQgy.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const m={EP:[-5.55,1.21,-10.63,-.325,1.6,.91],CU:[.94,2.025,-5.01,0,1.13,.62],CR:[6,1.52,5.8,.9,1.14,.72]};function z(n){const[t,e,i,o,l]=m[n];return{position:[t+Math.sin(o)*1.27*l,e+.02,i+Math.cos(o)*1.27*l],target:[t,e,i],fov:37}}const _=`
float probeFog(float d,bool powder,bool thin){
  float a=powder?d:max(0.,(3.*d-startDistance)*scaleFog);
  if(thin)a=.4*sqrt(a);
  return 1.-exp(-(powder?a*a:a));
}
${y}
float starGrain(vec2 p){return fract(43758.54953*sin(dot(p,vec2(12.9898,4.1414))));}
float visibilityBelow(float vertical,float eye,float bed,float dark){
  float angle=clamp(-1.875*vertical-.225,0.,1.)*(1.+.75*vertical);
  return max(0.,angle*(1.-dark)*(2.+bed/66.6-.015*eye));
}
`,D=`
uniform float t,aspect,darkness,startDistance,scaleFog;
uniform int channel,site;
uniform bool thin,soul,stardust,awaken;
varying vec2 coord;
`+_+`
float random2(vec2 p){
  vec3 a=fract(vec3(p.xyx)*vec3(.1031,.103,.0973));
  a+=dot(a,a.yzx+33.33);
  return fract(a.z*(a.x+a.y));
}
float stone(vec2 p){
  vec2 b=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  vec2 dx=vec2(1.,0.);
  return mix(mix(random2(b),random2(b+dx),f.x),mix(random2(b+dx.yx),random2(b+1.),f.x),f.y);
}
vec3 below(vec3 ray){
  float eye=-94.,bed=-64.;
  float h=2./(1.+exp((bed-eye-180.)/50.));
  vec2 xz=ray.xz/(abs(ray.y)+.5*length(ray.xz));
  vec2 offset=vec2(.004*t,0.);
  vec2 uv=floor((xz*.2*h+offset*.1)*1024.)/1024.;
  float sparkle=6.*max(0.,starGrain(uv)*starGrain(uv+.1)*starGrain(uv+.23)-.4);
  vec3 stars=vec3(.1765,.1569,.1804)*sparkle*sparkle*(1.3-ray.y*ray.y);
  float layer=(5.+random2(floor(gl_FragCoord.xy)))/6.;
  layer*=layer;
  vec2 tile=floor(10.*(xz*(.5+layer)*h+offset));
  float phase=random2(tile)*100.+fract(t*.0125)*30.;
  float spots=stone(vec2(phase))*1.8*(1.-layer);
  vec3 dust=stars+1.5*(spots-.5)+.5;
  return dust*visibilityBelow(ray.y,eye,bed,darkness)*min(1.,h)+min(1.,h)-1.;
}
vec3 heat(vec3 c){return soul?valleyFlame(c):c;}
vec3 fireflies(vec2 uv,bool snow){
  float glow=0.;
  for(int j=0;j<3;j++){
    float i=float(j);
    vec2 g=uv*(10.+i*6.)+vec2(.36*sin(t*.77+i),t*(1.+.4*i)*(snow?1.:-1.));
    float k=random2(floor(g));
    vec2 r=fract(g)-(.2+.6*vec2(k,fract(k*217.)));
    glow+=smoothstep(.79,1.,k)*exp(-dot(r,r)*(snow?105.:220.))/(1.+i);
  }
  return snow?vec3(.83,.94,1.)*glow:heat(vec3(3.,1.,.37))*glow;
}
void main(){
  bool snow=channel==1,voidView=channel==2;
  vec2 p=(coord-.5)*vec2(aspect,1.);
  p.x+=site==0?.09:site==1?-.12:.035;
  p.y+=.04+.016*sin(.37*t);
  if(site==1)p.y*=1.26;
  if(site==2)p.x+=.12*sin(5.*p.y);
  float radius=length(p);
  vec2 r=p/max(radius,.0001);
  float angle=atan(p.y,p.x);
  if(snow)radius*=1.+.105*cos(6.*angle);
  else if(site==1)angle+=.74*radius;
  vec3 ray=normalize(vec3(p.x,-.68,p.y));
  vec3 air=snow?vec3(.38,.58,.78):heat(vec3(1.28,.195,.035));
  vec3 c=vec3(.007,.021,.059);
  float depth=6.;
  if(voidView){
    if(stardust)c+=max(below(ray),vec3(0.));
  }else{
    float fall=exp(-radius*5.);
    c=snow?vec3(.47,.69,.93):heat(vec3(2.6,1.38,.46))*fall;
  }
  // Project through successive fractured rings. Each occupied sector
  // replaces the more distant layer and records its own optical depth.
  for(int j=0;j<9;j++){
    float q=float(j),z=5.45-.54*q;
    vec2 section=r*vec2(4.,3.)+vec2(19.*q,11.*float(site));
    float sector=(angle+3.141593)*floor(63.+6.*q)/6.283186;
    float stepId=floor(sector);
    float k=random2(vec2(stepId,q+13.*float(site)));
    float boundary=.118+q*.073+.18*stone(section)+.09*k;
    float cut=radius-boundary;
    if(cut<0.)continue;
    depth=z+.25*k;
    float facet=fract(sector);
    vec2 loc=vec2(stepId+facet,cut*17.);
    float grain=.63*stone(loc*4.)+.37*stone(loc*13.);
    float rim=exp(-cut*56.)*(.35+.65*k);
    float key=.08+.56*k*k+.23*max(0.,dot(r,vec2(.67,-.74)));
    float crack=smoothstep(.85,.99,facet)*(.22+.78*grain);
    float rock=key*(.2+.8*grain)*(.4+.6*step(.2,facet));
    if(voidView){
      float factor=awaken?darkness:0.;
      float reef=step(.74,grain)*(.28+rim)*(.23+.2*k);
      float power=1.+(k>.5?4.:2.)*factor;
      c=vec3(.07,.16,.27)*rock*(1.-darkness)+vec3(.04,.86,.95)*(power*reef+.2*rim);
    }else if(snow){
      vec3 ice=mix(vec3(.028,.09,.21),vec3(.37,.69,.84),rock);
      c=ice+vec3(.52,.78,.94)*(rim+crack*.22)+vec3(.66,.77,.91)*step(.59,grain)*key*.29;
    }else{
      float flicker=.65+.35*sin((3.+k)*t+18.*grain+q);
      float gas=pow(max(0.,1.-cut*6.),3.)*smoothstep(.28,.74,stone(loc+vec2(0.,-t)));
      vec3 lava=vec3(2.7,.86,.11)*(rim+flicker*(crack*.69+gas));
      c=vec3(.108,.065,.074)*rock+heat(lava);
    }
  }
  if(voidView){
    vec2 mask=vec2(abs(p.x-.02)-.036,p.y+.035+.018*sin(t));
    float eyes=exp(-dot(mask*vec2(70.,120.),mask*vec2(70.,120.)));
    vec3 light=pow(vec3(.065,.38,.46),vec3(1.5))+.3*(awaken?darkness:0.);
    c+=eyes*light*(1.5+3.*light.g);
  }else{
    float fog=probeFog(depth*(snow?.67:1.),snow,thin);
    c=mix(c,air,fog)+fireflies(p,snow);
  }
  float vignette=1.-.52*dot(coord-.5,coord-.5);
  gl_FragColor=vec4(max(vec3(0.),c)*vignette*(site==1?.17:site==0?.56:.79),1.);
}
`;function j(n,t){const[e,i,o,l,f,v]=m[t],d=t==="CR",r={t:{value:0},aspect:{value:f/v},channel:{value:0},site:{value:["EP","CU","CR"].indexOf(t)},darkness:{value:0},thin:{value:!1},soul:{value:!1},stardust:{value:!1},awaken:{value:!1},startDistance:{value:.3},scaleFog:{value:.28}},s=new g;s.name="Depth camera",s.position.set(e,i,o),s.rotation.y=l;const p=new u(new w(f,v),new x({vertexShader:"varying vec2 coord;void main(){coord=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",fragmentShader:D,uniforms:r}));if(p.position.z=d?.052:.082,s.add(p),!d){const a=new k({color:3948872,metalness:.52,roughness:.38}),c=new u(new b(f+.115,v+.12,.16),a);s.add(c)}return n.add(s),{update(a,c){r.t.value=c,r.channel.value=a.Depths_channel,r.thin.value=a.Depths_LESS_LAVA_FOG,r.darkness.value=a.Depths_darkness??0,r.soul.value=h(a),r.stardust.value=!!a.Depths_BEDROCK_NOISE,r.awaken.value=!!a.Depths_INTENSE_DEEP_DARK},dispose(){s.removeFromParent();const a=new Set;for(const c of s.children)c.geometry.dispose(),a.add(c.material);for(const c of a)c.dispose()}}}function T(n,t){let e;function i(){e==null||e.dispose(),e=null}return{shot:z(t),dispose:i,prepare(o,l){if(!o.enabled||!o.depthsActive)return i();e??(e=j(n,t)),e.update(o,l)}}}export{T as depths,_ as optics,z as probeShot};
