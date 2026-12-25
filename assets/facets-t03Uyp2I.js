import{v as A,a9 as M,V as p,a4 as L}from"./index-wv5RTnng.js";const G=`
const mat3 ledgerWide=mat3(.4124,.3576,.1805,.2126,.7152,.0722,.0193,.1192,.9505)
  *mat3(1.7166084,-.3556621,-.2533601,-.6666829,1.6164776,.0157685,.0176422,-.0427763,.94222867);
vec3 wideGlint(vec3 dye,float gain){
  vec3 c=dye*(.012522878+dye*(.682171111+.305306011*dye));
  return (c*ledgerWide)*gain;
}
float luminousGain(float meter,float floorGain){
  return .1*mix(floorGain,100.,clamp(exp(-10.*meter),0.,1.));
}
vec3 stampTint(vec3 base,vec4 stamp){
  return mix(base,stamp.rgb,stamp.a);
}
`,N=`
varying vec3 stone,face,eye;
void main(){
  stone=position/.11;
  vec4 p=modelViewMatrix*vec4(position,1.);
  eye=-p.xyz;
  face=normalMatrix*normal;
  gl_Position=projectionMatrix*p;
}
`;function T(a){return G+`
varying vec3 stone,face,eye;
uniform vec4 polish;
uniform float seconds,exposure,contact;
vec3 cutStone(vec3 p){
  vec3 n=normalize(face),v=normalize(eye);
  float edge=1.-abs(dot(n,v));
  float side=.5+.5*dot(n,normalize(vec3(.72,.43,.46)));
  float seam=min(abs(p.x),min(abs(p.y),abs(p.z)));
  float border=1.-smoothstep(.0,.026,seam);
  float flame=1.-smoothstep(.05,.8,abs(p.y));
  vec3 base=mix(vec3(.07,.013,.044),vec3(.9,.35,.036),mix(.55,side,polish.x));
  float split=abs(p.x)-abs(p.z);
  float prism=step(0.,split)*.28+.32*step(.44,abs(p.y))+.14*step(.7,abs(p.y));
  base*=.32+prism+.3*flame;
  base+=vec3(.94,.42,.17)*(.25*flame+border*.7+pow(edge,3.));
  base+=vec3(.31,.17,.095)*exp(-170.*abs(split));
  float a=sin(dot(p,vec3(8.,5.,9.))+.91*seconds);
  float b=cos(dot(p,vec3(-3.,9.,6.))-1.38*seconds);
  vec3 dye=mix(vec3(.29,.13,.93),vec3(.46,.96,1.),.5+.5*a);
  float thread=pow(.5+.5*a,9.)+.55*pow(.5+.5*b,17.);
  float mark=1.-smoothstep(.015,.048,abs(abs(p.y)-.24));
`+{PH:`
  return (base*ledgerWide+wideGlint(dye,polish.y)*thread)*inverse(ledgerWide);
`,BL:`
  vec3 gem=pow(dye,vec3(2.2));
  vec3 band=vec3(1.,.57,.17)*mark;
  return base+gem*thread*luminousGain(exposure,.1)*polish.z+band*luminousGain(exposure,.5)*polish.w;
`,BSL:`
  vec4 stamp=vec4(.22,.82,.98,contact*.48*polish.y);
  return stampTint(base,stamp)+vec3(.1,.27,.36)*mark*polish.y;
`}[a]+`
}
void main(){gl_FragColor=vec4(max(vec3(0.),cutStone(stone))*.3,1.);}
`}function E(a,t){if(!t.enabled||!t.facetsActive)return null;const o=t.Facets_cut;return a==="PH"?[o,t.Facets_ENCHANTMENT_GLINT_BRIGHTNESS,0,0]:a==="BL"?[o,0,+!t.Facets_DISABLE_ENCHANT_GLINT,+!t.Facets_DISABLE_VANILLA_EMISSIVES]:[o,+t.Facets_ENTITY_FLASH,0,0]}function F(a,t){const o=new p().fromArray(t).sub(a).setY(0);return o.lengthSq()<.01&&(o.z=1),o.setLength(.84).y=.095,{target:a.toArray(),position:o.add(a).toArray(),fov:38}}function V(a,t,o,f){const e=Object.values(t)[0];if(!e)return null;const d=F(e.position,o),s=new A(e.geometry,e.material);s.raycast=()=>{},s.scale.copy(e.scale),s.position.fromArray(d.target),s.rotation.y=.39;const i={seconds:{value:0},polish:{value:new M},exposure:{value:0},contact:{value:0}},c=new p,y=new p;let n,r,v;function u(){r&&(s.removeFromParent(),s.material=e.material=r,e.visible=v,r=null)}function b(){u(),n==null||n.dispose(),n=null}return{shot:d,end:u,dispose:b,begin(x,h,m,S,w){const g=E(f,x);if(!g)return b();if(!m&&!e.visible)return;n??(n=new L({uniforms:i,vertexShader:N,fragmentShader:T(f),toneMapped:!1})),i.polish.value.fromArray(g),i.seconds.value=S,i.exposure.value=Math.max(.04,Math.min(.32,(w??1)*.12)),c.subVectors(e.position,h.position);const l=h.getWorldDirection(y).dot(c),_=Math.sqrt(Math.max(0,c.lengthSq()-l*l));i.contact.value=m?1:l>0&&l<5?Math.max(0,1-_/.52):0,r=e.material,v=e.visible,m?(e.visible=!1,s.material=n,a.add(s)):e.material=n}}}export{V as facets,E as polishOf,F as shardView};
