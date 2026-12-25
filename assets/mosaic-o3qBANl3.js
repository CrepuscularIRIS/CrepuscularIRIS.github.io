import{a2 as w,a3 as q,V as d,a8 as g,a9 as z,a6 as h,a4 as S}from"./index-uakagQcP.js";import{f as A}from"./recessShader-L98RuaNu.js";const k=`
vec3 parkFilm(vec3 c,float a){
  vec3 s=mix(vec3(1.),c,a);
  return s*s*(1.-pow(a,32.));
}
vec3 bayFilm(vec3 c,float a){
  float iris=1.05*pow(a,.5*(1.-a));
  return mix(vec3(1.),c,iris)*((1.-pow(a,64.))*(1.-a));
}
vec3 templeFilm(vec3 c,float a){
  float open=pow(max(0.,1.-pow(a,5.)),.2);
  return open*max(normalize(c+.0001),vec3(1.-open));
}
`,L={SOL:`
    float angle=atan(q.y,q.x)*2.54648;
    float band=step(.57,r)+step(.83,r);
    float spoke=angle+.5*mod(band,2.);
    float hue=mod(floor(spoke)+band,4.);
    vec3 dye=hue<1.?ruby:hue<2.?gold:hue<3.?aqua:navy;
    float bars=min(abs(r-.83),abs(r-.57));
    bars=min(bars,min(fract(spoke),1.-fract(spoke))*r*.38);
    if(r<.23){dye=gold;bars=abs(r-.13);}
    if(min(abs(r-.23),bars)<.012)return metal;
    return vec4(dye,.92);
  `,LUX:`
    vec2 moon=q-vec2(-.21,.33);
    float arc=max(length(moon)-.37,.32-length(moon-vec2(.13,.06)));
    float wave=q.y+.12+.105*sin(5.*q.x+.45)+.035*sin(10.*q.x);
    float band=floor(-wave*4.);
    vec3 dye=arc<0.?gold:mix(navy,ruby,.48+.42*sin(q.x*3.+q.y));
    if(wave<0.)dye=mix(aqua,navy,min(1.,band*.36));
    float line=min(abs(arc),wave>0.?wave:abs(fract(wave*4.+.5)-.5)*.25);
    if(line<.012||r>.91&&r<.93)return metal;
    return vec4(dye,arc<0.?.88:.68);
  `,BL:`
    float angle=atan(q.y,q.x);
    float petal=r-.56-.17*cos(5.*angle-1.57);
    float core=r-.28-.08*cos(5.*angle+1.57);
    if(min(abs(petal),abs(core))<.017||abs(r-.12)<.019||abs(r-.87)<.012)return metal;
    vec3 dye=petal>0.?mix(aqua,navy,.5+.4*cos(10.*angle)):ruby;
    if(core<0.)dye=r<.12?gold:vec3(1.,.34,.26);
    return vec4(dye,.93);
  `};function O(e){const t={SOL:"parkFilm",LUX:"bayFilm",BL:"templeFilm"}[e];return A+k+`
#include <packing>
uniform vec3 toSun,centre,across;
uniform mat4 sunMap;
uniform bool colour,hasMap;
uniform sampler2D depthAtlas;
uniform float radius,density;
const vec3 ruby=vec3(1.,.056,.18),aqua=vec3(.04,.89,.83),navy=vec3(.11,.14,.9),gold=vec3(1.,.63,.065);
const vec4 metal=vec4(.19,.09,.028,1.);
vec4 firedGlass(vec2 q){
  float r=length(q);
  vec2 a=abs(q);
  if(r>=.956){
    if(r<1.||abs(a.x-.965)<.026&&q.y<.25||abs(q.y-.24)<.026&&a.x<1.06)return metal;
    return vec4(0.);
  }
`+L[e]+`
}
vec2 chartPane(vec3 p){
  vec3 v=p-centre;
  return vec2(dot(v,across),v.y)/radius;
}
float mapOpen(vec3 p){
  if(!hasMap)return 1.;
  vec3 s=(sunMap*vec4(p,1.)).xyz;
  if(any(greaterThan(abs(s-.5),vec3(.5))))return 1.;
  return step(s.z-.0014,unpackRGBAToDepth(texture2D(depthAtlas,s.xy)));
}
vec3 throughPane(vec2 at){
  vec4 glaze=firedGlass(at);
  if(glaze.a==0.)return vec3(1.);
  if(glaze.a==1.)return vec3(0.);
  float a=glaze.a*density;
  vec3 trans=max(vec3(0.),`+t+`(glaze.rgb,a));
  float mono=dot(trans,vec3(.2126,.7152,.0722));
  return colour?trans:vec3(mono);
}
vec3 windowDye(vec3 lit,vec2 q,float key,float shine){
  if(q.y< -2.6)return lit;
  vec4 glaze=firedGlass(q);
  if(glaze.a==1.)return glaze.rgb*(.33+.48*abs(key)+.07*sin(51.*length(q)));
  if(glaze.a==0.)return lit;
  float ripple=.93+.07*cos(21.*q.x+2.*sin(31.*q.y));
  vec3 base=lit*mix(vec3(1.),glaze.rgb,density*.62);
  return mix(base,glaze.rgb*ripple*(.35+.6*abs(key)),glaze.a*density)+shine*.22;
}
vec3 glasswork(vec2 uv){
  vec3 lit=texture2D(frameLit,uv).rgb;
  float z=axialAO(uv);
  vec3 eye=worldFromEye[3].xyz;
  vec3 ray=mat3(worldFromEye)*viewAO(uv,1.);
  vec3 normal=vec3(-across.z,0.,across.x);
  float key=dot(toSun,normal);
  float eyeSide=dot(centre-eye,normal);
  float facing=dot(ray,normal);
  float intersect=eyeSide/(abs(facing)<.0001?.0001:facing);
  bool nearGlass=intersect>.01&&intersect<z;
  if(abs(key)>.03){
    vec3 p=eye+ray*z;
    float travel=(eyeSide-facing*z)/key;
    if(travel>.002&&travel<28.&&z<planes.y){
      vec2 at=chartPane(p+travel*toSun);
      if(abs(at.x)<1.09&&at.y<1.05&&at.y>-2.6){
        vec3 n=mat3(worldFromEye)*(geometryAO(uv).xyz*2.-1.);
        float light=smoothstep(0.,.31,dot(toSun,n))*mapOpen(p)*(1.-smoothstep(17.,28.,travel));
        vec2 dx=vec2(.002+.0015*travel,0.);
        vec3 t=.25*(throughPane(at+dx)+throughPane(at-dx)+throughPane(at+dx.yx)+throughPane(at-dx.yx));
        lit*=mix(vec3(1.),t,.78*light);
      }
    }
    // Integrate only the air within the shaft through the glass.
    float stepSize=min(18.,nearGlass?intersect:z)/10.;
    vec3 scatter=vec3(0.);
    for(int i=0;i<10;i++){
      float distanceAlong=(float(i)+.5)*stepSize;
      float path=(eyeSide-facing*distanceAlong)/key;
      if(path<=.02||path>=12.)continue;
      vec3 sampleAt=eye+ray*distanceAlong;
      vec2 q=chartPane(sampleAt+toSun*path);
      if(dot(q,q)>1.)continue;
      scatter+=throughPane(q)*mapOpen(sampleAt)*(1.-path/12.);
    }
    lit+=.009*stepSize*scatter*density;
  }
  if(nearGlass){
    vec2 q=chartPane(eye+intersect*ray);
    float shine=pow(1.-abs(dot(normalize(ray),normal)),4.);
    vec2 d=.46*intersect/(radius*lens.y*pixels.y)*vec2(1./max(.16,abs(facing)),1.);
    lit=.25*(windowDye(lit,q+d,key,shine)+windowDye(lit,q-d,key,shine)
       +windowDye(lit,q+vec2(d.x,-d.y),key,shine)+windowDye(lit,q+vec2(-d.x,d.y),key,shine));
  }
  return lit;
}
void main(){gl_FragColor=vec4(glasswork(gl_FragCoord.xy/pixels),1.);}
`}const x={SOL:[[1,1.56,-14],[-.62,0,.78],1.36,[1.83,2.32,-8.8],[-.1,.86,-14.5]],LUX:[[-.45,1.38,-8.4],[1,0,0],1.15,[1.74,1.58,.64],[-.3,.7,-4.3]],BL:[[-1.7,1.72,-5.45],[.71,0,.69],.94,[2.4,2.3,-4.75],[-.9,.98,-6.25]]};function M(e){const[,,,t,n]=x[e];return{position:t,target:n,fov:65}}function D(e,t){return e==="BL"?t.Mosaic_TRANSLUCENT_COLORED_SHADOWS:t.Mosaic_SHADOW_COLOR}function F(e,t,n){const a=new w(1,1,{type:q,depthBuffer:!1}),i=new d,[v,r,m]=x[t],o={pixels:new h,planes:new h,lens:new z,sunMap:new g,density:0,colour:!1,depthAtlas:null,hasMap:!1,radius:m,centre:new d(...v),across:new d(...r).normalize(),worldFromEye:new g,toSun:new d,frameND:e.rtND.texture,frameLit:a.texture},f=Object.fromEntries(Object.entries(o).map(([l,c])=>[l,{value:c}])),p=new S({uniforms:f,toneMapped:!1,depthTest:!1,depthWrite:!1,fragmentShader:O(t),vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}"});return{configure(l){f.density.value=l.Mosaic_density,f.colour.value=D(t,l)},select(l,c,b){var y;const u=c.projectionMatrix.elements;o.pixels.set(e.w,e.h),o.planes.set(c.near,c.far),o.lens.set(u[0],u[5],u[8],u[9]),o.worldFromEye.copy(c.matrixWorld),n.getWorldPosition(o.toSun).sub(n.target.getWorldPosition(i)).normalize();const s=n.castShadow&&n.shadow;return f.hasMap.value=!!(s!=null&&s.map),f.depthAtlas.value=((y=s==null?void 0:s.map)==null?void 0:y.texture)??null,s&&o.sunMap.copy(s.matrix),a.setSize(e.w,e.h),b.call(e,l,a),p},dispose(){a.dispose(),p.dispose()}}}function E(e,t,n){let a,i;e.traverse(r=>{r.isDirectionalLight&&(!i||r.castShadow)&&(i=r)});function v(){a==null||a.dispose(),a=null}return{shot:M(n),get active(){return!!a},prepare(r){if(!i||!r.enabled||!r.mosaicActive||!r.Mosaic_density||!t.params.enabled)return v();a??(a=F(t,n,i)),a.configure(r)},select(r,m,o){return(a==null?void 0:a.select(r,m,o))??r},dispose:v}}export{E as mosaic,M as mosaicView,D as tintPane};
