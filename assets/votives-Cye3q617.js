import{a0 as I,af as F,a6 as N,n as D,at as A,ad as C,B as O,v as k,aH as G,a7 as R,aU as U}from"./index-CVQZXZsH.js";import{l as H,a as q}from"./radianceGrid-JJDtNJ7M.js";import{l as j,g as B,v as W}from"./radiance-B6NGR_jq.js";import"./sceneHours-BmMCDglZ.js";const z=`
float votivePeak(vec3 c){return max(max(c.r,c.g),c.b);}
vec3 withValue(vec3 c,float value){return c*(value/max(1.e-8,votivePeak(c)));}
`,K=B+z+`
uniform sampler2D cellData;
uniform bool firstStep;
uniform float lampSat,glassSat;
vec3 linearDye(vec3 c,float sat){
  float l=dot(c,vec3(.3086,.6094,.082));
  c=floor(clamp(mix(vec3(l),c,sat),0.,1.)*255.+.5)/255.;
  return mix(c/12.92,pow(c*.947867+.0521327,vec3(2.4)),step(.04045,c));
}
vec3 neighbour(vec3 p){
  if(outside(p))return vec3(0.);
  vec3 c=texelFetch(previousField,ivec2(tile(p.z)+p.xy),0).rgb;
  return withValue(c,exp2(votivePeak(c)*15.)-1.);
}
vec3 encodeLight(vec3 c){return withValue(c,log2(1.+votivePeak(c))/15.);}
void main(){
  vec2 pixel=floor(gl_FragCoord.xy),id=floor(pixel/cells.xy);
  vec3 p=vec3(pixel-id*cells.xy,id.x+columns*id.y);
  if(outside(p)){gl_FragColor=vec4(0.);return;}
  vec4 cell=texelFetch(cellData,ivec2(pixel),0);
  // 32 marks a transmissive emitter (wax or jelly). Circuits are opaque.
  float range=mod(round(255.*cell.a),32.);
  vec3 transmission=cell.a==0.?linearDye(cell.rgb,glassSat):vec3(step(32.,255.*cell.a));
  vec3 sum=vec3(0.);
  if(!firstStep&&votivePeak(transmission)>0.){
    vec3 x=vec3(1.,0.,0.);
    sum=transmission*(.96/6.)*(neighbour(p+x)+neighbour(p-x)+
        neighbour(p+x.yxz)+neighbour(p-x.yxz)+neighbour(p+x.zyx)+neighbour(p-x.zyx));
  }
  if(range>0.)sum+=withValue(linearDye(cell.rgb,lampSat),exp2(range)-1.);
  gl_FragColor=vec4(encodeLight(sum),1.);
}
`,Y=j+z+`
uniform float normalMix,mist;
float fade(vec3 p){
  vec3 d=p-windowMin;
  vec3 f=clamp(min(d,windowSize-1.-d)*.1,0.,1.);
  return f.x*f.y*f.z;
}
vec3 sampleLamp(vec3 p){
  vec3 c=lookup(p).rgb;
  float v=1.-sqrt(1.-clamp(votivePeak(c),0.,1.));
  return withValue(c,15.*v*v);
}
vec3 illuminate(vec3 dir,float depth){
  vec3 colour=vec3(0.);
  float dl=min(depth,windowSize*.87)/32.;
  for(int i=0;i<32;i++){
    vec3 p=eyeCell+dir*((float(i)+.5)*dl);
    if(outside(p))break;
    vec3 c=sampleLamp(p);
    float density=exp(-5.*clamp(1.-length(c)/16.,0.,1.))*mist*fade(p);
    colour+=c*(1.-exp(-density*dl));
  }
  return colour;
}
void main(){
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(sceneLight,0));
  vec4 nd=texelFetch(normalDepth,ivec2(gl_FragCoord.xy),0);
  vec4 colour=texelFetch(sceneLight,ivec2(gl_FragCoord.xy),0);
  vec3 ray=rotation*vec3((2.*uv-1.+lens.zw)/lens.xy,-1.);
  vec3 dir=normalize(ray);
  float depth=length(ray)*cellsPerMetre/max(.00001,nd.a);
  vec3 p=eyeCell+dir*depth;
  vec3 plane=cross(dFdx(p),dFdy(p));
  if(nd.a>0.){
    vec3 n=rotation*(2.*nd.rgb-1.);
    n=length(n)>.001?normalize(n):-dir;
    plane=length(plane)>1.e-6?normalize(plane):n;
    vec3 q=p+mix(.5*plane,n-.5*plane,normalMix);
    float falloff=1.-pow(1.-pow(fade(q),1.5),3.);
    vec3 albedo=clamp(sqrt(max(colour.rgb,vec3(0.))),.15,.93);
    colour.rgb+=albedo*sampleLamp(q)*(.2*falloff);
  }
  if(mist>0.)colour.rgb+=illuminate(dir,depth);
  gl_FragColor=colour;
}
`,E=[[-1.43,.18,1.32,[.569,0,1]],[1.43,.18,1.32,[1,.553,.718]],[-2.76,1,3.25,[0,.839,.839]],[2.76,1,3.25,[.569,0,1]],[-2.76,1,5.6,[1,.553,.718]],[2.76,1,5.6,[0,.839,.839]]];function Z(w){const m=new I,t=new I;m.name="Glass votives",m.add(t);const l=new Set;function v(n,o,s,p=m){l.add(n),l.add(o);const r=new G(n,o,s.length);l.add(r);const d=new R;s.forEach(([i,c,f,P,V,y,L],T)=>{r.setMatrixAt(T,d.makeScale(P,V,y).setPosition(i,c,f)),L&&r.setColorAt(T,L)}),p.add(r)}const h=new F(1,1,1,24),u=[],a=[],e=[],x=[],g=[],_=new N(15120267);for(const[n,o,s,p]of E){const r=new N(...p);for(const d of[.027,.42])u.push([n,o+d,s,.2,.03,.2,_]);for(const d of[.075,.38])u.push([n,o+d,s,.178,.008,.178,_]);x.push([n,o+.225,s,.175,.355,.175,r]);for(let d=0;d<4;d++){const i=n+(d%2-.5)*.119,c=s+(Math.floor(d/2)-.5)*.119,f=[.26,.21,.17,.135][d];a.push([i,o+.042+f/2,c,.048,f,.048,r.clone().lerp(_,.45)]),e.push([i,o+.069+f,c,.015,.038,.015,r.clone().addScalar(.7)])}}for(const n of[-1,1])g.push([n*1.31,.18,1.92,.94,.016,.03]);v(h,new D({roughness:.26,metalness:.62}),u),v(h,new D({roughness:.67}),a),v(h,new A({transparent:!0,depthWrite:!1,opacity:.19}),x),v(new C(1,10,8),new A({color:new N(3,2.4,2)}),e),v(new O,new A({color:16216898}),g);const S=new A({color:new N(.4,2.3,1.8),transparent:!0,opacity:.63,depthWrite:!1}),M=new C(.116,24,12,0,Math.PI*2,0,1.72);l.add(M),t.add(new k(M,S));const b=Array.from({length:9},(n,o)=>{const s=o*Math.PI*2/9,p=.06+.04*(1+Math.sin(4*s));return[.075*Math.cos(s),-p,.075*Math.sin(s),.005,p*2,.005]});return v(h,S,b,t),w.add(m),{jelly:t,move(n){t.position.set(1.05*Math.sin(.64*n),.83+.17*Math.sin(1.9*n),1.67+.22*Math.sin(.96*n)),t.scale.y=1+.12*Math.cos(3*n),t.rotation.z=.19*Math.cos(.64*n)},dispose(){w.remove(m);for(const n of l)n.dispose()}}}function J(w,m){const t=H(w,"END"),{lower:l,n:v,columns:h,scale:u}=t,a=t.texture.image,e=new Uint8Array(a.data.length),x=new U(e,a.width,a.height);x.name="Votive light cells";function g(o,s,p){return q(Math.floor(o*u)-l[0],Math.floor(s*u)-l[1],Math.floor(p*u)-l[2],v,h)}function _(o,s,p){if(!(o<0)){for(let r=0;r<3;r++)e[o+r]=Math.round(s[r]*255);e[o+3]=p}}let S,M=-1,b;function n(o){const s=o.Votives_LPV_ENTITY_LIGHTS&&!o.Votives_LPV_NOSHADOW_HACK,p=m.position,r=s?g(p.x,p.y,p.z):-1,d=[o.Votives_LPV_COLORED_CANDLES,o.Votives_LPV_REDSTONE_LIGHTS,o.Votives_LPV_SATURATION,o.Votives_LPV_TINT_SATURATION].join(",");if(t.update()||d!==S){S=d,e.set(a.data);for(let i=0;i<e.length;i+=4){if(!e[i+3])continue;const c=Math.max(e[i],e[i+1],e[i+2]);if(!c){e[i+3]=0;continue}for(let f=0;f<3;f++)e[i+f]=Math.round(255*Math.sqrt(e[i+f]/c));e[i+3]=Math.min(11,Math.round(5+Math.log2(c)))}for(const[i,c,f,P]of E){for(let V=-1;V<=1;V++)for(let y=-1;y<=1;y++)for(let L=1;L<=3;L++)(V||y)&&_(g(i+V/u,c+L/u,f+y/u),P.map(T=>.57+.43*T),0);_(g(i,c+.28,f),o.Votives_LPV_COLORED_CANDLES?P:[1,.4,.1],45)}if(o.Votives_LPV_REDSTONE_LIGHTS)for(const i of[-1,1])for(let c=0;c<8;c++)_(g(i*(.87+c/u),.19,1.92),[.939,.305,.164],9-c)}else{if(M===r)return!1;M>=0&&e.set(b,M)}return r>=0&&(b=e.slice(r,r+4),_(r,[.18,1,.75],46)),M=r,x.needsUpdate=!0,!0}return{lower:l,n:v,scale:u,columns:h,texture:x,update:n}}function te(w,m){let t,l,v;function h(){t==null||t.dispose(),t=null,l==null||l.dispose(),l=null}function u(){const a={lampSat:{value:1},glassSat:{value:1},normalMix:{value:.5},mist:{value:0}};return W(w,m,"END",{field:J(m,l.jelly),propagation:K,lighting:Y,uniforms:a,configure(e){return a.lampSat.value=e.Votives_LPV_SATURATION*.01,a.glassSat.value=e.Votives_LPV_TINT_SATURATION*.01,a.normalMix.value=e.Votives_LPV_NORMAL_STRENGTH*.01,a.mist.value=e.Votives_LPV_VL_FOG_ILLUMINATION?e.Votives_LPV_VL_FOG_ILLUMINATION_BRIGHTNESS*.01:0,2**e.Votives_LPV_SIZE}})}return{shot:{position:[0,1.33,8.83],target:[0,1.04,.9],fov:48},prepare(a,e){if(!a.enabled||!a.votivesActive)return h();v=a,l??(l=Z(m)),l.move(e),w.params.enabled&&a.Votives_LPV_ENABLED?t??(t=u()):(t==null||t.dispose(),t=null)},get needsDepth(){return!!t},select(a,e,x,g){return(t==null?void 0:t.select(a,e,v,x,g))??a},dispose:h}}export{J as votiveField,te as votives};
