import{a6 as C,a9 as B,a8 as L,V as M,v as R,w as j,a4 as A,a2 as T,a3 as V}from"./index-uakagQcP.js";import{f as H}from"./recessShader-L98RuaNu.js";const O=`
vec3 windowRay(int i){
  const float g=1.3247179572;
  vec2 p=fract(.5+float(i)*(1./vec2(g,g*g)));
  float a=p.x*6.28318530718,h=2.*p.y-1.;
  vec3 d=vec3(vec2(sin(a),cos(a))*sqrt(1.-h*h),h);
  return d.y<0.?-d:d;
}
`,P=`
mat3 windowBasis(vec3 d){
  vec3 l=.4886025119*d.xzy;
  vec2 xy=1.092548431*d.y*d.xz;
  return mat3(.2820947918,l,xy,.3153915653*(3.*d.z*d.z-1.),
    .772548404*d.x*d.z,.386274202*(d.x*d.x-d.y*d.y));
}
vec3 opening(float visible){
  float c=1.-visible;
  return 3.141592654*vec3(visible,(2./3.)*(1.-c*sqrt(c)),visible*(.25+.75*c));
}
vec3 irradiance(mat3 a,mat3 b,mat3 c,vec3 ray,float visible){
  mat3 base=windowBasis(ray);
  vec3 k=opening(visible);
  return a*(base[0]*k.xyy)+b*(base[1]*k.yzz)+c*(base[2]*k.zzz);
}
`,W=`
float eveningLift(float y){
  float t=y+.3;
  return 1.+.5*clamp((exp(-25.*t*t)-.05)/.95,0.,1.);
}
`;function G(e){return`uniform vec3 chartEye;
`+e.replace("varying vec3 vDir;","vec3 vDir;").replace(/void main\(\s*\)/,"void ordinaryDome()").replace(/\bcameraPosition\b/g,"chartEye")+O+W+`
    void main(){
      ivec2 cell=ivec2(gl_FragCoord.xy);
      vec3 d=windowRay(cell.x+16*cell.y);
      gl_FragColor=vec4(skyColor(d)*uExposure*eveningLift(uSunDir.y),1.);
    }
  `}const N=O+P+`
uniform sampler2D domeSamples;
void main(){
  int n=int(gl_FragCoord.x);
  vec3 total=vec3(0.);
  for(int i=0;i<256;i++){
    mat3 basis=windowBasis(windowRay(i));
    vec3 energy=texelFetch(domeSamples,ivec2(i%16,i/16),0).rgb;
    total+=energy*basis[n/3][n%3];
  }
  gl_FragColor=vec4(total*(6.28318530718/256.),1.);
}
`,I=P+`
uniform sampler2D skyBands;
vec3 band(int n){return texelFetch(skyBands,ivec2(n,0),0).rgb;}
vec3 daylightAt(vec3 d,float visibility){
  mat3 a=mat3(band(0),band(1),band(2));
  mat3 b=mat3(band(3),band(4),band(5));
  mat3 c=mat3(band(6),band(7),band(8));
  vec3 up=irradiance(a,b,c,vec3(0.,1.,0.),1.);
  float access=visibility*clamp(.74+.4*d.y,0.,1.);
  return max(vec3(0.),mix(up,irradiance(a,b,c,d,visibility),access*access)/piAO);
}
`,K=H+`
uniform float altitude;
void main(){
  float sky=0.;
  for(int i=0;i<25;i++){
    vec2 uv=vec2(.1+.2*float(i%5),.45+.12*float(i/5));
    sky+=smoothstep(4.,42.,axialAO(uv));
  }
  float eye=mix(.22,1.,sky/25.)*smoothstep(-.22,.42,altitude);
  gl_FragColor=vec4(vec3(eye),1.);
}
`,Y=`
float classicEye(float light){return 4.-3.*light;}
`;function U(e){return H+(e?I:`uniform sampler2D eyeMeter;
`+Y)+`
uniform vec3 ambientSky;
uniform bool detailed;
uniform float gain;
vec3 windowFill(vec2 uv,vec3 normal,float z){
  vec3 p=viewAO(uv,z);
  vec3 bent=normal;
  float ao=1.;
  for(int i=0;i<8;i++){
    vec2 tap=uv+polarAO(float(i)*piAO*.25)*lens.xy*.13/max(z,1.);
    vec3 delta=viewAO(tap,axialAO(tap))-p;
    float r=max(.001,length(delta));
    vec3 ray=delta/r;
    float shadow=max(dot(ray,normal)-.06,0.)*(1.-smoothstep(.22,1.25,r));
    ao-=shadow*.115;
    bent-=ray*shadow*.12;
  }
  vec3 n=mat3(worldFromEye)*normalize(bent);
  `+(e?"if(detailed)return daylightAt(n,ao);":"")+`
  return ambientSky*ao*(.7+.3*n.y);
}
void main(){
  ivec2 pos=ivec2(gl_FragCoord.xy);
  vec4 colour=texelFetch(frameLit,pos,0);
  vec2 uv=gl_FragCoord.xy/pixels;
  vec4 g=geometryAO(uv);
  if(g.a>1./planes.y){
    vec3 fill=windowFill(uv,normalize(2.*g.rgb-1.),1./g.a);
    vec3 response=sqrt(max(vec3(.004),colour.rgb));
    colour.rgb+=gain*.32*response*fill/(1.+fill);
  }
  `+(e?"":"if(detailed){float scale=classicEye(texelFetch(eyeMeter,ivec2(0),0).r);colour.rgb*=mix(1.,scale,gain/(1.+dot(colour.rgb,vec3(.425,1.43,.145))));}")+`
  gl_FragColor=colour;
}
`}const X=`
varying vec3 vDir;
void main(){
  vec2 lens=vec2(projectionMatrix[0][0],projectionMatrix[1][1]);
  vDir=vec3((position.xy+projectionMatrix[2].xy)/lens,-1.)*mat3(viewMatrix);
  gl_Position=vec4(position.xy,1.,1.);
}
`;function Z(e){return e==="PH"?{position:[-.4,1.6,8],target:[1.9,1,-3],fov:71}:{position:[6.4,1.6,1.6],target:[6.6,1.88,-8],fov:71}}function w(e,i){return new T(e,i,{type:V,depthBuffer:!1})}function p(e,i,r={}){return new A({uniforms:i,defines:r,fragmentShader:e,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",toneMapped:!1,depthTest:!1,depthWrite:!1})}function J(e,i,r){const a=i.material,o=a.uniforms,l=a.fragmentShader,n=w(1,1),d=w(r?9:1,1),m=new C,S=new C,k=new B,g=new L,F=new M,_=new M,s={pixels:{value:m},planes:{value:S},lens:{value:k},worldFromEye:{value:g},gain:{value:0},detailed:{value:!1},ambientSky:{value:F},altitude:{value:0},frameND:{value:e.rtND.texture},frameLit:{value:n.texture},[r?"skyBands":"eyeMeter"]:{value:d.texture}},z=p(U(r),s),v=r?w(16,16):null,u=r?p(G(l),{...o,chartEye:{value:_}},{...a.defines}):null,E=r?p(N,{domeSamples:{value:v.texture}}):p(K,s),t=r?null:new R(new j(2,2),new A({uniforms:o,defines:{...a.defines},vertexShader:X,fragmentShader:l,depthTest:!0,depthWrite:!1}));function D(){t!=null&&t.parent&&(t.removeFromParent(),i.visible=!0)}return{source:a,code:l,end:D,configure(c){s.gain.value=c.Hemisphere_gain,s.detailed.value=r?c.Hemisphere_SH_SKYLIGHT:c.Hemisphere_CLASSIC_EXPOSURE,t&&c.Hemisphere_SKY_DEFERRED&&i.visible&&(t.layers.mask=i.layers.mask,t.frustumCulled=!1,t.renderOrder=2e4,i.parent.add(t),i.visible=!1)},select(c,f,b){const y=f.projectionMatrix.elements;m.set(e.w,e.h),S.set(f.near,f.far),k.set(y[0],y[5],y[8],y[9]),g.copy(f.matrixWorld),_.setFromMatrixPosition(g),s.altitude.value=o.uSunDir.value.y;const x=o.uZenith.value,h=o.uHorizon.value;return F.set(x.r+h.r,x.g+h.g,x.b+h.b).multiplyScalar(.5*o.uExposure.value),s.detailed.value&&(u&&b.call(e,u,v),b.call(e,E,d)),n.setSize(e.w,e.h),b.call(e,c,n),z},dispose(){D(),t==null||t.material.dispose(),t==null||t.geometry.dispose(),u==null||u.dispose(),v==null||v.dispose(),E.dispose(),z.dispose(),d.dispose(),n.dispose()}}}function q(e,i,r){let a;const o=e.getObjectByName("skyDome");function l(){a==null||a.dispose(),a=null}return{shot:Z(r),get active(){return!!a},prepare(n){if(!o||!n.enabled||!n.hemisphereActive||!n.Hemisphere_gain||!i.params.enabled)return l();a&&(a.source!==o.material||a.code!==o.material.fragmentShader)&&l(),a??(a=J(i,o,r==="PH")),a.configure(n)},select(n,d,m){return(a==null?void 0:a.select(n,d,m))??n},end(){a==null||a.end()},dispose:l}}export{q as hemisphere,Z as hemisphereView};
