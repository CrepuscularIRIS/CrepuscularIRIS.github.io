import{V as U,av as Y,w as re,E as se,b0 as Ne,R as Z,t as ce,au as N,D as H,O as V,aF as le,aG as de,as as ee,K as fe,aP as ge,H as Oe,$ as xe,ei as _e,hz as Pe,b4 as Ie,hA as Fe,L as Ge}from"./index-B_hssQgy.js";import{x as Ue,y as ye}from"./WorldCanvas-CwpRuNoz.js";import{s as Ee}from"./sceneHours-BmMCDglZ.js";import{r as Ae}from"./planarWaterReflection-n_MV9PSs.js";import{c as qe,l as Be,b as Ve,d as je,a as we}from"./lagoonWater-DInMYnyg.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const He=e=>Math.min(1,Math.max(e,0));function Ye(e,t,a){const r=u=>e["Moonlit_"+u],i=Math.sin(2*Math.PI*Ee(t,a)),o=Math.sqrt(Math.max(0,i)),l=He(.5+8*Math.sin(a.elevation*Math.PI/180)),n=1-l*l,s={warm:(1-o)**2,night:n},c=r("rain"),f=r("phase"),g=1+n*(Ue(r,f,!1)-1),p=u=>r("MOON_PHASE_INF_"+u)?g:1,d=ye(r,"LIGHT",c,s),y=ye(r,"ATM",c,s).clone().multiplyScalar(p("ATMOSPHERE")),w=d.clone().multiplyScalar(p("LIGHT")),v=d.clone().multiplyScalar(p("REFLECTION")**2),E=r("AMBIENT_MULT")-100,b=E<0?1+.006*E*(.5+.2*l+.8*o)*(1-.5*c):1+.002*E;return{phase:f,night:n,rain:c,noon:o,air:y,direct:w,specular:v,bounce:b}}function Ze(e){const t={bayPhase:{value:new Y},baySilver:{value:new U(1,1,1)}},a=new Map;function r(i,o,l,n,s,c,f){var z;const g=t.bayPhase.value;if(!i.enabled||!i.moonlitActive){for(const[M,A]of a)M.copy(A);a.clear(),g.set(0,0,0,0),t.baySilver.value.setScalar(1);return}const{phase:p,night:d,direct:y,air:w,specular:v,bounce:E}=Ye(i,o,l),b=p*Math.PI/4;g.set(Math.sin(b),Math.cos(b),d,1),t.baySilver.value.copy(v);const u=new re().setRGB(...y),x=new re().setRGB(...w),h=x.clone().lerp(u,.45).multiplyScalar(E),S=new Set,_=(Ee(o,l)-.75)*2*Math.PI,T=new U(.315+.2*Math.sin(_),.14+.22*Math.cos(_),-1).normalize();for(const{u:M}of n){const A=(z=M.uMoonDir)==null?void 0:z.value;A&&(a.has(A)||a.set(A,A.clone()),A.copy(T));const C=(D,q)=>{var W;for(const X of D){const P=(W=M[X])==null?void 0:W.value;!(P!=null&&P.isColor)||S.has(P)||(S.add(P),P.multiply(q))}};C(["uSunColor","uBcWarm","uCloudLit","uBcLit","uLitCloud"],u),C(["uHorizon","uGlow","uZenith","uGround","uFog","uAirTop","uAirRim"],x),C(["uCloudShade","uBcShade","uDarkCloud"],h),C(["uShallow","uBody","uNear","uFar","uDeep"],u)}for(const M of s){const A=M.o;if(A.color.multiply(M===c?u:h),M!==c||!d)continue;const C=A.target.position,D=M.position.distanceTo(C),q=A.position.clone().sub(C).normalize().lerp(T,d);A.position.copy(q.setLength(D)).add(C),A.updateMatrix(),A.updateMatrixWorld(!0)}for(const M of f)M.sunlight.multiply(u),M.mat.color.multiply(h),M.haze.multiply(x)}return{read:e,apply:r,uniforms:t}}const Xe=`
uniform vec4 bayPhase;
uniform vec3 baySilver;
void lunarLimb(inout vec3 colour,vec3 ray){
  if(uMoon<=0.)return;
  float mu=clamp(dot(ray,uMoonDir),0.,1.);
  if(mu<.54)return;
  vec3 right=normalize(cross(uMoonDir,vec3(0.,1.,0.)));
  vec2 q=vec2(dot(right,ray),dot(cross(right,uMoonDir),ray))/.037;
  bool square=coveDiscs.x>.5&&coveDiscs.y<.5;
  float r=square?max(abs(q.x),abs(q.y)):length(q);
  float cover=1.-smoothstep(.955,1.015,r);
  float z=sqrt(max(0.,1.-dot(q,q)));
  float sunlit=q.x*bayPhase.x+z*bayPhase.y;
  if(square)sunlit=(floor(q.x*9.)+.5)*bayPhase.x/9.+sqrt(max(.01,1.-q.x*q.x))*bayPhase.y;
  float fraction=.5+.5*bayPhase.y;
  float halo=(.78*pow(mu,220.)+.13*pow(mu,21.))*fraction;
  vec3 silver=vec3(.69,.81,1.);
  vec3 stone=vec3(.035,.055,.106);
  if(cover>0.){
    vec2 texel=square?floor(q*9.)/9.:q;
    float crater=skyNoise(4.2*texel+3.1)*.55+skyNoise(12.*texel)*.32+skyNoise(29.*texel)*.13;
    float rock=.52+.51*smoothstep(.24,.71,crater);
    float lit=smoothstep(-.035,.035,sunlit);
    float gain=square?coveDiscs.z:1.;
    stone=mix(stone,silver*rock*gain*2.36,lit);
  }
  colour=mix(colour+silver*halo*uMoon,stone*uMoon,cover*smoothstep(0.,.17,uMoon));
}
`;function be(e){return e.replace("vec3 skyColor(vec3 d){",Xe+`
vec3 skyColor(vec3 d){`).replace("col+=coveBody(d,uMoonDir","if(bayPhase.w<.5)col+=coveBody(d,uMoonDir").replace("if (coveDiscs.x<.5 && uMoon > 0.0)","if(bayPhase.w>.5)lunarLimb(col,d);else if (coveDiscs.x<.5 && uMoon > 0.0)").replace("col += uSunCol * glint * uSpec;",`{
      if(bayPhase.w>.5){
        float cosine=clamp(dot(R,uMoonDir),0.,1.);
        float lobe=pow(cosine,360.)+3.8*pow(cosine,1400.);
        float shimmer=sunPath(R,uMoonDir,9.)*(.31+1.3*pow(cosine,64.));
        float openWater=smoothstep(.08,2.,d)*(1.-coverage);
        float moonlight=(lobe+shimmer)*openWater*uGlints*min(.65,1.35*uMoon);
        vec3 reflected=mix(uSunCol*glint,vec3(.44,.61,.98)*moonlight,bayPhase.z);
        col+=baySilver*reflected*uSpec;
      }else col += uSunCol * glint * uSpec;
    }`)}function Ke(){const e=new Uint8Array(16384);let t=457;for(let r=0;r<e.length;r++)t=Math.imul(t,1664525)+1013904223>>>0,e[r]=t>>>24;const a=new se(e,128,128,Ne);return a.wrapS=a.wrapT=Z,a.minFilter=a.magFilter=ce,a.needsUpdate=!0,a}function $e(){const e={depositField:{value:Ke()}};for(const a of["greenBed","greenGrain","goldBed","goldGrain","rockEye"])e[a]={value:new Y};function t(a,r){const i=(o,l,n,s,c)=>{const f=g=>a[o+"_"+o.toUpperCase()+"_"+g];l.value.set(f("NOISE")?f("TRANSPARENCY"):0,f("NOISE_REMOVE_INTENSITY"),f("SIDE_INTENSITY")*.1,f("NOISE_DISTANCE")),n.value.set(f("SIZE"),f("NOISE_INTENSITY"),s,+c)};i("Moss",e.greenBed,e.greenGrain,a.Moss_MOSS_IN_CAVES,a.Moss_MOSS_IN_CAVES<2),i("Sand",e.goldBed,e.goldGrain,a.Sand_SAND_CONDITION,a.Sand_SAND_IN_CAVES),e.rockEye.value.set(r.x+20,r.y,r.z+2,1)}return{uniforms:e,update:t,dispose(){e.depositField.value.dispose()}}}const Qe=`
uniform sampler2D depositField;
uniform vec4 greenBed,greenGrain,goldBed,goldGrain,rockEye;
float bedNoise(vec3 p){
  float z=fract(p.z)*128.;
  vec2 axis=vec2(23.,29.)/128.;
  vec2 st=p.xy+axis*floor(z);
  return mix(texture2D(depositField,st).r,texture2D(depositField,st+axis).r,fract(z));
}
float stoneGrain(vec3 p,float frequency){
  uvec3 cell=uvec3(floor(mod(p,100.)*frequency+.03)*frequency);
  uvec3 h=cell*uvec3(1597334673u,3812015801u,2798796415u);
  uint red=1597334673u*(h.x^h.y^h.z);
  return float(red)*(2./4294967295.)-1.;
}
float rangeWeight(float distanceXZ,float reach){
  float u=distanceXZ/(100.*reach);
  return max(0.,1.-u*u);
}
float settled(vec4 bed,vec4 grain,float normalY,vec2 light,float variation,float erosion,float depth){
  float shelf=normalY>.5?normalY:bed.z;
  float keep=clamp(2.7+bed.y*erosion*variation,0.,1.);
  float shadow=grain.w>.5?1.:(1.-4.3*pow(light.x,25.))*pow(light.y,14.);
  float limit=10./max(.001,depth)-.3+min(.1,1.3*keep);
  return clamp(shelf*keep*shadow,0.,clamp(limit,0.,1.));
}
void sediment(inout vec3 rock,inout float gloss,inout float sparkle,inout float glow,
              vec3 pos,vec3 normal,vec2 light,vec4 soil,float retention){
  vec2 delta=abs(pos.xz-rockEye.xz);
  float reach=max(delta.x,delta.y);
  float variation=dot(vec3(-2.4,-.7,.2),vec3(bedNoise(pos*.0005),bedNoise(pos*.005),bedNoise(pos*.02)));
  if(greenBed.x>0.){
    bool humid=greenGrain.z<.5;
    float fade=humid?rangeWeight(reach,greenBed.w):1.;
    if(fade>.001){
      float habitat=humid?soil.x:1.;
      float area=settled(greenBed,greenGrain,normal.y,light,variation,1.5,0.)*habitat;
      float cover=area*habitat*retention;
      float fleck=stoneGrain(pos,greenGrain.x);
      vec3 green=1.1*(vec3(.2745,.3412,.1412)+vec3(.1765,.2392,-.0157)*(.15*fleck))+.0325*greenGrain.y*fleck;
      gloss*=1.-cover;
      if(rock.g>1.5*rock.b)gloss=mix(gloss,max(gloss,.3*rock.g),cover);
      glow*=1.-habitat*retention*.2;
      rock=mix(rock,green,area*fade*greenBed.x*retention);
    }
  }
  if(goldBed.x>0.){
    bool localSand=goldGrain.z<.5;
    float fade=goldGrain.z>1.5?1.:rangeWeight(reach,goldBed.w);
    if(fade>.001){
      float sand=soil.y+soil.z;
      float habitat=localSand?sand:(goldGrain.z<1.5?soil.w:1.);
      float area=settled(goldBed,goldGrain,normal.y,light,variation,2.,-pos.y)*habitat;
      vec3 base=vec3(.9216,.8353,.6196);
      if(localSand)base=mix(base,soil.y*base+soil.z*vec3(.5843,.3412,.1569),sand);
      vec3 grains=1.1*base+.0325*stoneGrain(pos,goldGrain.x)*goldGrain.y;
      float cover=area*habitat*retention;
      gloss=mix(gloss,2.*pow(max(rock.g,0.),16.),cover);
      gloss=mix(gloss,min(gloss,1.),cover);
      sparkle=mix(sparkle,2.,cover);
      glow*=1.-.2*(goldGrain.z>1.5?1.:habitat*retention);
      rock=mix(rock,grains,area*fade*goldBed.x*retention);
    }
  }
}
`,Je=`
  float gloss=.7,sparkle=1.,glow=1.;
  float pool=smoothstep(-.12,.03,p.y);
  float lush=pool*(1.-smoothstep(.55,2.4,p.y))*smoothstep(.27,.61,cloud);
  float dry=smoothstep(.18,.94,p.y)*(.38+.62*edge);
  float mineral=pool*(1.-smoothstep(.28,.64,cloud))*smoothstep(.18,.7,edge);
  float rust=smoothstep(.54,.85,seam);
  vec4 soil=vec4(lush,mineral*(1.-rust),mineral*rust,dry);
  vec2 rockLight=vec2(wet*.18,clamp(.35+.5*edge+.28*openSky,0.,1.));
  float retention=pool*mix(.21,1.,smoothstep(-.57,.44,n.y));
  sediment(basalt,gloss,sparkle,glow,p+vec3(48.,0.,-6.),n,rockLight,soil,retention);
`,et={position:[28,1.05,-8],target:[28,1.8,-18],fov:65};function tt(){const e=[],t=[];for(let o=0;o<=76;o++){const l=o/76,n=2-10*l;for(let s=0;s<=136;s++){const c=-.39+(Math.PI+.78)*s/136,f=Math.cos(c),g=Math.sin(c),p=Math.sin(13*c+n*.43)+.43*Math.sin(26*c-n*.81),d=Math.sin(17*g-.7*n+2*f)+.6*Math.sin(42*g+.5*n),y=.13*Math.sin(35*c+n*2)+.09*Math.sin(c*61-n*5.5)+.04*Math.sin(s*41+o*79),w=.65*Math.exp(-((g-.08)**2)*100),v=.6*Math.cos(n*.84+f)+.32*Math.sin(n*2.1-g),E=4.8+.26*d+.42*p+y+v-w,b=1.08+.22*Math.sin(l*4.4)-.12*Math.sin(c*3),u=n+l**5*(.85*Math.cos(c*7)+.3*p+.21*d),x=g*(E+.6+.65*Math.sin(c*4+.3)+.41*Math.sin(n));if(e.push(f*E*b+.5*l,x-.45*l**6,u),s&&o){const h=o*137+s;t.push(h-136-2,h-1,h,h,h-136-1,h-136-2)}}}const i=new le;return i.setAttribute("position",new de(e,3)),i.setIndex(t),i.computeVertexNormals(),i}const J=`
#ifdef DEPOSITS
${Qe}
#endif
varying vec3 rockPoint,wall;
uniform vec3 grottoSky,grottoShade;
uniform float grottoTime;
float salt(vec3 cell){
  cell=fract(cell*.1031);
  cell+=dot(cell,cell.yzx+33.33);
  return fract((cell.x+cell.y)*cell.z);
}
float calcite(vec3 p){
  vec3 c=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  vec3 x=vec3(1.,0.,0.),y=x.yxz,z=x.yzx;
  return mix(mix(mix(salt(c),salt(c+x),f.x),mix(salt(c+y),salt(c+x+y),f.x),f.y),
             mix(mix(salt(c+z),salt(c+x+z),f.x),mix(salt(c+z+y),salt(c+x+y+z),f.x),f.y),f.z);
}
void main(){
  vec3 p=rockPoint;
  vec3 n=normalize(wall);
  vec3 view=normalize(cameraPosition-p-vec3(28.,0.,-8.));
  if(dot(n,view)<0.)n=-n;
  float edge=smoothstep(-2.,8.7,-p.z);
  float openSky=max(0.,dot(n,normalize(vec3(-.23,.52,-1.))));
  float grain=calcite(p*9.)*.55+.3*calcite(p*23.)+.15*calcite(p*54.);
  float cloud=calcite(.93*p)+.17*grain;
  vec3 layer=p*vec3(.53,4.5,.64);
  layer.y+=p.x*.5+cloud*2.;
  float seam=calcite(layer+grain*.15);
  vec3 basalt=mix(vec3(.08,.085,.124),vec3(.43,.29,.23),smoothstep(.35,.95,cloud));
  basalt*=.22+.8*seam+.64*grain;
  float wet=1.-smoothstep(.06,.79,p.y-.38*cloud);
  vec3 water=vec3(.015,.35,.43);
  vec3 indirect=mix(.22*grottoShade,water,.25+.44*wet);
  float sheen=pow(1.-max(0.,dot(n,view)),4.);
  float glint=pow(max(0.,dot(reflect(-view,n),normalize(vec3(.4,-.24,-1.)))),10.);
  vec2 focus=p.xz+p.y*.75;
  float pattern=sin(3.*focus.x+2.*sin(focus.y+grottoTime))+sin(5.*focus.y-1.2*grottoTime+cos(3.*focus.x));
  float caustic=exp(-17.*pattern*pattern)*max(0.,.5-.5*n.y)*exp(-max(0.,p.y));
  vec3 scatter=indirect*(.5+.85*caustic)+grottoSky*(.11+.72*openSky)*edge;
  #ifdef SHELF
    float sunward=clamp(dot(n,normalize(vec3(.84,1.,-.7))),0.,1.);
    float rim=smoothstep(.02,.6,p.y);
    float dust=calcite(p*140.);
    scatter+=grottoSky*(.05+sunward*.75)*(.22+.78*rim);
    scatter*=(.48+.82*seam)*(.23+.98*grain+.58*dust);
  #endif
  #ifdef DEPOSITS
    ${Je}
  #else
    float gloss=.7,sparkle=1.,glow=1.;
  #endif
  vec3 colour=basalt*scatter+(.08+.32*wet)*(gloss/.7)*sparkle*grain*grottoSky*(glint+.17*sheen);
  // Dots of luminous plankton cling to wet recesses, below the dry salt line.
  #ifdef SHELF
  vec3 grid=p*vec3(37.,38.,37.);
  float colony=smoothstep(.37,.65,cloud)*(1.-smoothstep(.04,.44,p.y))*step(.95,salt(floor(grid)));
  #else
  vec3 grid=p*vec3(16.,21.,16.);
  float colony=smoothstep(.37,.65,cloud)*step(.89,salt(floor(grid)));
  #endif
  float light=exp(-13.*dot(fract(grid)-.5,fract(grid)-.5));
  colour+=vec3(.015,1.9,2.4)*wet*colony*light*glow;
  gl_FragColor=vec4(colour,1.);
}
`;function ot(){const e=[],t=[];function r(o,l,n,s,c,f,g){const p=e.length/3;for(let d=0;d<=24;d++){const y=d/24,w=Math.cos(y*Math.PI),v=Math.sqrt(Math.max(0,1-w**6));for(let E=0;E<72;E++){const b=2*Math.PI*E/72,u=Math.sin(5*b+g)+.48*Math.cos(11*b)+.2*Math.sin(25*b-1.3*g),x=.043*Math.sin(3.7*d+g)+.012*Math.cos(43*b+17*d),h=v*(1+.1*u+x),S=h*Math.cos(b),_=h*Math.sin(b),T=.016*Math.sin(34*S+3*_)+.03*Math.cos(8*_+3*S);if((d>0&&d<24||E===0)&&e.push(o+s*(S+.16*_),l+c*(w+.12*S-.15*_+T),n+f*_),d){const z=p+1+(d-1)*72,M=z+E,A=z+(E+1)%72;d>1&&t.push(M-72,A-72,d===24?z:M),d<24&&t.push(M,d===1?p:A-72,A)}}}}r(-3.68,.08,-5.66,1.12,.62,.98,.28),r(-3.02,.04,-5.62,.87,.39,.74,4),r(-2.44,-.03,-5.26,.51,.21,.51,2),r(-2.42,-.02,-6.11,.38,.3,.32,1),r(-1.77,-.04,-5.98,.22,.13,.2,.66);const i=new le;return i.setAttribute("position",new de(e,3)),i.setIndex(t),i.computeVertexNormals(),i}function at(e){const t=new U,a=new U,r=new U,i=new N({uniforms:{grottoSky:{value:t},grottoShade:{value:a},grottoTime:{value:0}},vertexShader:`varying vec3 rockPoint,wall;
      void main(){
        rockPoint=position;
        wall=normal;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,fragmentShader:J,side:H}),o=new V(tt(),i);o.position.set(28,0,-8),o.name="Tidal arch",o.visible=!1,e.add(o);let l,n,s,c,f;function g(){s&&(s.material=f),c==null||c.dispose(),c=null,o.material=i,l==null||l.dispose(),n==null||n.dispose(),l=n=null}return{show(p,d,y,w,v){y!=null&&y.enabled&&(y.Moss_MOSS_NOISE||y.Sand_SAND_NOISE)?(l||(n=$e(),l=new N({uniforms:{...i.uniforms,...n.uniforms},vertexShader:i.vertexShader,fragmentShader:J,defines:{DEPOSITS:1},side:H})),n.update(y,w),o.material=l):l&&g(),v&&!s&&(f=new N({uniforms:i.uniforms,vertexShader:i.vertexShader,fragmentShader:J,defines:{SHELF:1},side:H}),s=new V(ot(),f),s.name="Wave-cut shelf",o.add(s)),s&&(s.visible=!!v,v&&l&&!c&&(c=new N({uniforms:l.uniforms,vertexShader:i.vertexShader,fragmentShader:J,defines:{SHELF:1,DEPOSITS:1},side:H})),s.material=c??f),t.set(...p.uHorizon.value).lerp(r.set(...p.uCloudLit.value),.35),a.set(...p.uCloudShade.value),i.uniforms.grottoTime.value=d,o.visible=!0},hide(){o.visible=!1},release:g,dispose(){g(),f==null||f.dispose(),s==null||s.geometry.dispose(),o.removeFromParent(),i.dispose(),o.geometry.dispose()}}}const it=`
uniform sampler2D horizonCloud;
vec4 horizonSample(vec3 d){
  if(d.y<.018)return vec4(0.);
  float azimuth=dot(d.xz,d.xz)<.0000001?0.:atan(d.z,d.x);
  vec2 p=vec2(azimuth/6.2831853+.5,sqrt(asin(min(1.,d.y))*.63661977));
  vec4 c=textureLod(horizonCloud,p,0.);
  return vec4(c.rgb/max(.00001,c.a),c.a);
}
`;function ze(e){const t="if(uCloudStudy>.5)return layeredClouds(d);";if(!e.includes(t))throw Error("Missing bay cloud deck");return it+e.replace(t,"if(uCloudStudy>.5)return horizonSample(d);")}const rt=`
  varying vec2 chart;
  void main(){
    float angle=(chart.x-.5)*6.2831853;
    float pitch=chart.y*chart.y*1.57079633;
    vec3 ray=vec3(cos(angle)*cos(pitch),sin(pitch),sin(angle)*cos(pitch));
    vec4 c=layeredClouds(ray);
    gl_FragColor=vec4(c.rgb*c.a,c.a);
  }
`;function nt(e,t){const a=t.material,r=a.fragmentShader.indexOf("void main()"),i=a.fragmentShader.indexOf("#ifndef MARINE_VOLUME",r);if(r<0||i<0)throw Error("Missing cloud deck entry point");const o=new ee(512,144,{type:Ae(e,"low").frameBufferType,depthBuffer:!1});o.texture.wrapS=Z;const l={horizonCloud:{value:o.texture}},n=new N({uniforms:{...a.uniforms,...l},defines:{...a.defines},vertexShader:a.vertexShader,fragmentShader:ze(a.fragmentShader),side:a.side,transparent:a.transparent,depthWrite:a.depthWrite,depthTest:a.depthTest,blending:a.blending}),s=new V(new fe(2,2),new N({uniforms:a.uniforms,defines:{...a.defines},depthWrite:!1,depthTest:!1,vertexShader:"varying vec2 chart;void main(){chart=uv;gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:a.fragmentShader.slice(0,r)+rt+a.fragmentShader.slice(i)}));s.layers.enableAll(),s.frustumCulled=!1;const c=()=>{t.material===n&&(t.material=a)};return{uniforms:l,draw(f){const g=e.getRenderTarget();try{e.setRenderTarget(o),e.render(s,f)}finally{e.setRenderTarget(g)}t.material=n},restore:c,dispose(){c(),o.dispose(),s.material.dispose(),s.geometry.dispose(),n.dispose()}}}const Le=[[-2.3,1.85,1.26],[2.25,2.25,1.34],[-1,2.15,.34],[1.13,1.65,.31],[1.7,4.5,.88],[-3.3,5,1.88],[-1,6,.68],[4,7,1.46],[.6,9,1.21],[-5,12,2.1],[6,14,2.5]],st=`
float bankShade(vec2 xz){
  if(reefGarden<.5)return 1.;
  vec2 q=xz-vec2(34.,-23.);
  vec2 p=vec2(3.*q.x+8.*q.y,8.*q.x-3.*q.y)/8.544;
  float d=9.;
  ${Le.map(([e,t,a])=>"d=min(d,length(p-vec2("+e+","+t+"))/"+a.toFixed(2)+");").join(`
  `)}
  return .28+.72*smoothstep(.64,1.34,d);
}
`;function ct(){const e=[],t=[],a=[];let r=6118,i=0;function o(){return r=Math.imul(r,1664525)+1013904223>>>0,r/4294967296}function l(p,d,y=0,w=0){e.push(...p),t.push(...d),a.push(y,w,i)}const n=new ge(1,1),s=new ge(1,0);function c(p,d,y,w,v,E,b=0,u=0){const x=(!u&&w<.26||w<.02?s:n).attributes.position,h=o()*.35+.72;for(let S=0;S<x.count;S++){const _=x.getX(S),T=x.getY(S),z=x.getZ(S),M=u?1:1+.13*Math.cos(7*T+4*z+p)*Math.sin(5*_-y),A=h*(.62+.38*T);l([p+w*M*_,d+v*T,y+w*z*(u?.19:.84)],E.map(C=>C*A),b,u)}}function f(p,d,y,w,v,E,b,u){const x=p+v*Math.sin(w),h=d+v*Math.cos(w),S=y+v*(o()-.5),_=v*.13,T=v*.08,z=b.map(W=>W*(.42+u)),M=b.map(W=>W*(.6+u)),A=()=>l([p-_,d,y],z,u),C=()=>l([p+_,d,y],z,u),D=()=>l([x+T,h,S],M,u+v),q=()=>l([x-T,h,S],M,u+v);if(A(),C(),D(),A(),D(),q(),!!E)for(const W of[-1,1])f(x,h,S,.76*w+W*(.18+.63*o()),v*(.56+o()*.28),E-1,b,u+v)}for(const[p,d,y]of Le)for(let w=0;w<32;w++){const v=6.28*o(),E=(w/32)**.78,b=y*(.58+.37*o())*(1-E*.96),u=p+y*E*Math.sin(v),x=d+y*E*Math.cos(v),h=Math.min(1.26,b*(.45+.38*o()));if(c(u,.07*b,x,b,h,[.146,.162,.148]),w>16)continue;const S=o()>.35?[.98,.141,.08]:[.98,.54,.103];for(let _=0;_<6;_++){const T=.07+Math.min(1,b)*o()*.24;f(u+b*(o()-.5),h*.83,x-b*.24,(o()-.5)*1.7,T,4,S,0)}for(let _=0;_<10;_++){const T=b*o()*.19;c(u+b*(o()-.5),h*.79,x-b*.54+o()*b*.24,T,T*.43,[.37,.51,.26])}}for(let p=0;p<43;p++){const d=(o()-.5)*4.6,y=1.4+o()*.62-.18*d*d,w=3.2+2*o(),v=.055+.102*o(),E=v*.47,b=1+p/43;i=d,c(d,y,w,v,E,[.55,.8,.97],0,b);for(const u of[-1,1]){const x=[1,.53,.05];l([d-v*.68,y,w],x,0,b),l([d-v*1.58,y+u*E,w],x,-v,b),l([d-v*1.27,y,w],x,-v,b)}c(d+.56*v,y+.07*E,w-.14*v,v*.087,v*.087,[.004,.008,.01],0,b)}n.dispose(),s.dispose();const g=new le;for(const[p,d,y]of[["position",e,3],["hue",t,3],["flow",a,3]])g.setAttribute(p,new de(d,y));return g}function lt(e){const t=new V(ct(),new N({uniforms:{reefWave:e},side:H,vertexShader:`
      uniform vec4 reefWave;
      attribute vec3 hue;
      attribute vec3 flow;
      varying vec3 albedo,place;
      void main(){
        vec3 p=position;
        float t=reefWave.x;
        if(flow.y>0.){
          float phase=flow.y*32.;
          p.z+=flow.x*.61*sin(11.*t+phase)+.19*sin(.75*t+phase);
          p.x+=mod(.4*t+flow.z+8.,16.)-8.-flow.z;
          p.y+=.09*sin(t*1.3+phase);
        }else{
          p.x+=flow.x*.115*sin(1.7*t+1.1*p.x+.8*p.z);
        }
        place=vec3(34.,-2.2,-23.)+vec3(3.*p.x+8.*p.z,8.544*p.y,8.*p.x-3.*p.z)/8.544;
        albedo=hue;
        gl_Position=projectionMatrix*viewMatrix*vec4(place,1.);
      }
    `,fragmentShader:`
      varying vec3 albedo,place;
      void main(){
        vec3 n=normalize(cross(dFdx(place),dFdy(place)));
        float light=.44+.55*max(0.,dot(n,normalize(vec3(-.4,1.,-.3))));
        light*=.3+.7*smoothstep(-2.21,-1.8,place.y);
        gl_FragColor=vec4(albedo*light,1./(1.+.1*distance(cameraPosition,place)));
      }
    `}));return t.frustumCulled=!1,t.layers.enableAll(),t}const Re=`
uniform sampler2D reefSeed;
uniform vec4 reefWave; // seconds, frequency, height, parallax
vec2 driftNoise(vec2 p){
  vec2 grid=p*64.+.5;
  vec2 phase=fract(grid);
  vec2 coord=floor(grid)+phase*phase*(3.-2.*phase)-.5;
  return textureLod(reefSeed,coord/64.,0.).ba;
}
float softenedCrest(float h){
  float a=abs(2.*h-1.);
  return 1.-(a<.2?.1+2.5*a*a:a);
}
float seaLevel(vec3 world){
  float t=.0035*reefWave.x;
  vec2 q=((world.xz-world.y)*reefWave.y-3.875*t)*vec2(-1.,1.);
  float h=driftNoise(vec2(2.*q.x,1.2*q.y+2.1*q.x)).y;
  q=.475*q-t*vec2(5.16,7.75);
  h+=4.*driftNoise(vec2(2.*q.x,1.4*q.y-2.1*q.x)).y;
  q=.67*q+vec2(7.75*t,0.);
  h+=8.*driftNoise(vec2(q.x,q.y+1.1*q.x)).x;
  q=.7*q-vec2(2.82*t,0.);
  h+=16.*driftNoise(vec2(q.x,.75*q.y-1.7*q.x)).y;
  q=.45*q+vec2(t,0.);
  h+=30.*softenedCrest(driftNoise(vec2(q.x,.8*q.y-1.7*q.x)).x);
  q=.5*q+vec2(t,0.);
  h+=20.*softenedCrest(driftNoise(vec2(q.x,.8*q.y+1.7*q.x)).y);
  return h/79.;
}
vec2 tideGrade(vec3 pos,float gain){
  pos.xz-=.06;
  vec2 probe=vec2(seaLevel(pos+vec3(.12,0.,0.)),seaLevel(pos+vec3(0.,0.,.12)));
  return (seaLevel(pos)-probe)*(gain*reefWave.z/12.);
}
vec3 driftPoint(vec3 p,vec3 sight){
  float depth=1.;
  float fall=abs(sight.y);
  vec2 stride=sight.xz*(.8*reefWave.z);
  for(int j=0;j<12;j++){
    float gap=depth-seaLevel(p);
    if(gap<=0.)break;
    p.xz+=stride*clamp(gap*(fall+.05)/.12,0.,1.);
    depth-=fall*.6;
  }
  return p;
}
`,dt=Re+`
uniform float reefSize;
void main(){
  vec2 uv=gl_FragCoord.xy*(50./reefSize);
  vec3 n=normalize(vec3(tideGrade(vec3(uv.x,1.,uv.y),25.),1.));
  gl_FragColor=vec4(.5+.5*n,1.);
}
`,ft=Re+`
uniform sampler2D reefMap;
uniform vec4 reefLight; // enabled, caustics, extinction, sunlight
uniform vec4 reefAir; // density, steps, fog tint, deep water light floor
vec2 crossSea(vec3 point,vec3 view){
  if(reefLight.x<.5||reefWave.z==0.)return vec2(0.);
  if(reefWave.w>.5)point=driftPoint(point,view);
  return tideGrade(point,18.)*(1.-smoothstep(18.,70.,length(point-cameraPosition)));
}
vec2 bentFoot(vec3 p){
  vec3 l=refract(-normalize(bcLight()),vec3(0.,1.,0.),1./1.2);
  vec2 uv=(p.xz+p.y*l.xz/min(-.001,l.y))*.02;
  vec3 n=normalize(textureLod(reefMap,uv,0.).xyz*2.-1.);
  // At eta=1 the deflection on the upward leg has slope 2 nz n.xy / (2 nz²-1).
  return 2.*n.z*n.xy/max(.03,2.*n.z*n.z-1.);
}
float reefCaustic(vec3 p,float submerged){
  if(reefLight.y<.5||reefWave.z==0.)return 1.;
  float total=0.;
  vec3 top=p+vec3(0.,1.,0.);
  vec2 jitter=.1*(textureLod(reefSeed,floor(p.xz*15.)/64.,0.).rg-.5);
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec2 delta=vec2(float(i),float(j))*.1+jitter;
    vec2 miss=delta-bentFoot(top+vec3(delta.x,0.,delta.y));
    total+=max(0.,1.-49.7*dot(miss,miss));
  }
  return mix(.2+.16*total,1.,.3*(1.-submerged));
}
vec3 deepTransmission(float distanceToHit,float submerged){
  vec3 dye=mix(vec3(.2,.5,.7),vec3(.1,.6,1.),submerged);
  return pow(.99*dye,vec3(distanceToHit*mix(.25,.04,submerged)*reefLight.z));
}
float reefPhase(float cosine){
  return (.1193662*.51/2.49)*(1.+cosine*cosine)*inversesqrt(pow(max(.09,1.49-1.4*cosine),3.));
}
vec3 reefMedium(vec3 c,float path,float submerged,vec3 view){
  if(reefLight.x<.5)return c;
  vec3 sun=refract(-normalize(bcLight()),vec3(0.,1.,0.),1./1.2);
  float cosine=clamp(dot(sun,view),-1.,1.);
  float gain=mix(3.*pow(cosine*5.+5.2,-1.4),1./(cosine*5.+5.1),submerged);
  float visibility=exp2(-path*mix(.29,.04,submerged)*reefLight.z);
  vec3 fog=vec3(.05,.6,1.)*(.09+.91*uTwilight.w)*mix(.04,.02,submerged);
  fog*=mix(1.,.6+.4*view.y,submerged)+uSunColor*reefLight.w*gain;
  return mix(fog,c*deepTransmission(path,submerged),visibility);
}
vec3 reefBed(vec3 c,vec3 p,float below){
  if(reefLight.x<.5)return c;
  float focus=reefCaustic(p,below);
  return c*mix(1.,reefLight.w*focus,.74*uTwilight.w);
}
`,ut=`
varying vec2 reefUV;
uniform sampler2D reefLife;
uniform float reefGarden;
vec3 reefShafts(vec3 dir,float extent){
  if(reefAir.x<=0.||reefLight.w<=0.||uTwilight.w<=0.)return vec3(0.);
  vec3 sun=normalize(bcLight());
  vec3 beam=refract(-sun,vec3(0.,1.,0.),1./1.2);
  vec3 energy=vec3(0.);
  float visibility=1.-.65*bcShadow(vec3(cameraPosition.x,0.,cameraPosition.z));
  float ds=40./reefAir.y;
  float noise=textureLod(reefSeed,gl_FragCoord.xy/64.,0.).g;
  // Integrate the short first interval even at the coarsest quality.
  for(int i=0;i<128;i++){
    float start=float(i)*ds;
    float span=min(ds,extent-start);
    if(span<=0.||float(i)>=reefAir.y)break;
    float along=start+span*(.35+.3*noise);
    vec3 pos=cameraPosition+along*dir;
    vec2 shift=bentFoot(pos+vec3(0.,1.,0.));
    float cone=.2+2.8*min(.68,length(shift));
    float light=cone*cone*cone/max(3.,.1*along);
    energy+=span*light*deepTransmission(along,1.);
  }
  float phase=reefPhase(clamp(dot(-beam,dir),-1.,1.));
  vec3 tint=mix(vec3(1.),vec3(.2,.65,1.),reefAir.z);
  vec3 radiance=tint*energy*uSunColor*phase*(.04*reefLight.w*reefAir.x*visibility*uTwilight.w);
  return radiance/(1.+radiance);
}
vec3 depthLight(vec3 color,float reach){
  if(reefAir.w<=0.)return color;
  // Ten local blocks per metre for the cove's shallow shelf.
  float ratio=1./(1.+max(0.,-cameraPosition.y));
  float dim=max(reefAir.w,1.-(1.-ratio)*(1.-ratio));
  float shadow=clamp(.8+reach/40.-.38*uTwilight.w,0.,1.);
  return color*mix(1.,dim,shadow);
}
`,pt=`
uniform vec4 bayOptions; // quality (-2 is host), texel width, mosaic, relief
uniform mat4 bayReflect;
uniform highp sampler2D bayDepth;

vec2 grainPoint(vec2 cell,float spread){
  vec2 noise=textureLod(reefSeed,(cell+.5)/64.,0.).rg;
  return cell+.5+.5*sin(reefWave.x+noise*6.283185*spread);
}
float cellEdge(vec2 p,float spread){
  vec2 cell=floor(p),nearby=cell,centre=vec2(0.);
  float best=9.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
    vec2 key=cell+vec2(i,j);
    vec2 v=grainPoint(key,spread)-p;
    float d=dot(v,v);
    if(d<best){centre=v;nearby=key;best=d;}
  }
  float radius=2.;
  for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++){
    if(i==0&&j==0)continue;
    vec2 v=grainPoint(nearby+vec2(i,j),spread)-p;
    vec2 axis=v-centre;
    radius=min(radius,.5*dot(v+centre,axis)*inversesqrt(max(.00001,dot(axis,axis))));
  }
  return radius;
}
vec3 mosaicWater(vec3 body,vec2 pos){
  float fade=1.-smoothstep(.04,.22,max(length(dFdx(pos)),length(dFdy(pos))));
  if(bayOptions.z<.5||fade==0.)return body;
  float time=reefWave.x;
  vec2 uv=floor((.375+.25*(pos+.002*time))*64.)/64.;
  float edge=cellEdge(5.*uv,pow(length(uv-.5),1.2));
  vec2 warp=.05*time+uv;
  vec3 a=textureLod(reefSeed,warp,0.).rgb;
  vec3 b=textureLod(reefSeed,warp.yx*.731-.7,0.).gbr;
  vec3 foam=mix(a,b,smoothstep(.22,.73,vn(uv*1.41)));
  float border=1.-smoothstep(.04,.06,edge);
  float lip=1.3*max(.02,border*(foam.y-.55));
  float fleck=floor(16.*seaNoiseAt(uv*.25+.005*foam.xz+time*.002))/16.;
  vec2 grid=uv*100.;
  float row=floor(grid.y);
  float drift=sign(mod(row,5.024)-1.)*time*h21(vec2(row,.27));
  float dots=h21(floor(vec2(.32*grid.x+drift,grid.y)));
  float dust=1.-smoothstep(0.,clamp(.5+.5*sin(time*.1),.005,.15),dots);
  vec3 pigment=mix(.2*uShallow+.11,vec3(.001),fleck*lip)+2.*(lip+max(.02,dust*(foam.y-.55)));
  return mix(body,body*(.55+4.*pigment*pigment),fade*.85);
}
vec3 mosaicNormal(vec3 n,vec2 p){
  if(bayOptions.w==0.)return n;
  vec2 uv=(floor(p*16.)+.5)/64.+reefWave.x*vec2(.017,.006);
  vec2 g=vec2(seaNoiseAt(uv+vec2(1./64.,0.)),seaNoiseAt(uv+vec2(0.,1./64.)))-seaNoiseAt(uv);
  return normalize(n+vec3(g.x,0.,g.y)*.095);
}
// Resolve texel coordinates in the tangent derivatives of this facet. A
// degenerate footprint at the horizon falls back to the unsnapped direction.
vec2 snapOffset(vec2 p){
  vec2 dx=dFdx(p),dy=dFdy(p);
  float det=dx.x*dy.y-dy.x*dx.y;
  if(bayOptions.y<=0.||det*det<=.01*dot(dx,dx)*dot(dy,dy))return vec2(0.);
  vec2 diff=(floor(p/bayOptions.y)+.5)*bayOptions.y-p;
  return vec2(dot(vec2(dy.y,-dy.x),diff),dot(vec2(-dx.y,dx.x),diff))/det;
}
vec3 snapped(vec3 v,vec2 shift){
  return v+clamp(dFdx(v)*shift.x+dFdy(v)*shift.y,vec3(-1.),vec3(1.));
}
vec4 pierTrace(vec3 start,vec3 direction){
  vec4 a=bayReflect*vec4(start,1.),b=bayReflect*vec4(direction,0.);
  float stepLength=.5,t=stepLength;
  vec4 hit=vec4(0.);
  int refinements=0;
  for(int i=0;i<30;i++){
    vec4 clip=a+t*b;
    if(clip.w<.001)break;
    vec3 pos=.5+.5*clip.xyz/clip.w;
    vec2 margin=min(pos.xy,1.-pos.xy);
    float edge=min(margin.x,margin.y);
    if(edge<0.)break;
    float depth=textureLod(bayDepth,pos.xy,0.).r;
    if(depth<.99999&&depth<=pos.z){
      vec4 test=textureLod(uReflection,pos.xy,0.);
      if(pos.z-depth<.045){
        hit=test;
        hit.a*=smoothstep(.0,.04,edge);
      }
      if(++refinements>=6)break;
      t-=stepLength;
      stepLength*=.5;
    }else stepLength*=refinements>0?1.:1.32;
    t+=stepLength;
  }
  return hit;
}
`;function R(e,t,a){if(e.split(t).length!==2)throw Error("Missing or ambiguous bay shader section "+t);return e.replace(t,a)}function vt(e){return e=R(e,"float bedDepth(",ft+`
float bedDepth(`),e=R(e,"vec3 sand=vec3(.35,.34,.27)*pattern*(1.+.32*focus);",`
    vec3 sand=vec3(.35,.34,.27)*pattern*(1.+.32*focus);
    if(reefLight.x>.5&&dist<16.)sand=reefBed(sand,vec3(bed.x,-depth,bed.y),0.);`),e=R(e,`void main(){
    vec3 toEye`,`
  float seaNoiseAt(vec2 p){return textureLod(reefSeed,p,0.).r;}
  `+pt+`
void main(){
    vec3 toEye`),e=R(e,"vec3 R = reflect(-V, n);",`
    vec2 cap=crossSea(vWorld,-V)*smoothstep(.08,2.3,d);
    n=mosaicNormal(normalize(n+vec3(cap.x,0.,cap.y)),vWorld.xz);
    vec2 offset=snapOffset(vWorld.xz);
    vec3 bayPoint=snapped(vWorld,offset);
    vec3 face=normalize(snapped(n,offset));
    vec3 sight=normalize(cameraPosition-bayPoint);
    vec3 R=reflect(-sight,face);`),e=R(e,"vec4(vWorld.x,0.,vWorld.z,1.)","vec4(bayPoint.x,0.,bayPoint.z,1.)"),e=R(e,"mat3(viewMatrix)*vec3(n.x,0.,n.z)","mat3(viewMatrix)*vec3(face.x,0.,face.z)"),e=R(e,"float cosv = clamp(dot(V, n),","float cosv = clamp(dot(sight,face),"),e=R(e,"coverage*=lagoonWave.w;",`
    if(bayOptions.x==-1.||bayOptions.x==0.)coverage=0.;
    if(bayOptions.x==2.&&R.y>.0){
      vec4 answer=pierTrace(bayPoint+face*(.025*dist*(1.-F)+.05),R);
      land.rgb=mix(land.rgb,answer.rgb,answer.a);
      coverage=max(coverage,answer.a);
    }
    coverage*=lagoonWave.w;`),e=R(e,"base=waterPaint(base,vWorld.xz);",`
    base=waterPaint(base,vWorld.xz);
    base=mosaicWater(base,vWorld.xz);
    if(reefLight.x>.5){
      vec3 bedHit=seaBed(vWorld,refract(-V,n,.7502));
      base=reefMedium(base,bedHit.z,0.,-V);
    }
    if(bayOptions.x==-1.)F=-1.;`),e=e.replaceAll("clamp(F * uFres + 0.02, 0.0, uFres)","(F<0.?0.:clamp(F * uFres + 0.02, 0.0, uFres))"),R(e,"col += uSunCol * glint * uSpec;","if(bayOptions.x!=-1.)col += uSunCol * glint * uSpec;")}function mt(e){return e=R(e,"vec3 marineFog(",ut+st+`
vec3 marineFog(`),e=R(e,"return marineFog(c,t);",`
    c=reefBed(c,vec3(xz.x,-bedDepth(xz),xz.y),1.);
    return marineFog(c*bankShade(xz),t);`),e=R(e,"vec3 outgoing=refract(ray,inward,1.333);",`
    vec2 cap=crossSea(hit,ray);
    inward=normalize(inward-vec3(cap.x,0.,cap.y));
    vec3 outgoing=refract(ray,inward,1.333);`),R(e,"gl_FragColor=vec4(merged,1.);",`
    float stopAt=min(40.,mix(1.1/max(.001,-ray.y),reach,above));
    if(reefGarden>.5){
      vec4 life=textureLod(reefLife,reefUV,0.);
      float path=10./max(.01,life.a)-10.;
      if(path<stopAt){
        vec3 point=cameraPosition+ray*path;
        vec3 color=reefBed(life.rgb*(.17+.83*uTwilight.w),point,1.);
        merged=marineFog(color,path);
        stopAt=lengthInWater=path;
      }
    }
    merged=reefMedium(merged,lengthInWater,1.,ray);
    merged+=reefShafts(ray,stopAt);
    merged=depthLight(merged,lengthInWater);
    gl_FragColor=vec4(merged,1.);`)}function ht(e,t){const a=t?"vec3 outgoing=refract":"vec2 offset=snapOffset",r=e.indexOf(a),i=e.indexOf("#ifndef MARINE_VOLUME",r);if(r<0||i<0)throw Error("Unrecognised seaglass material");const o=t?`
    if(ray.y<=0.||reach<=0.)discard;
    if(reefGarden>.5&&textureLod(reefLife,reefUV,0.).a>1./(1.+.1*reach))discard;
    vec3 delta=mat3(viewMatrix)*(inward+vec3(0.,1.,0.));
    float distanceZ=-reach*(mat3(viewMatrix)*ray).z;`:`
    if(d<.05)discard;
    vec3 delta=mat3(viewMatrix)*(n-vec3(0.,1.,0.));
    float distanceZ=-(viewMatrix*vec4(vWorld,1.)).z;`;return e.slice(0,r)+o+`
    gl_FragColor=vec4(delta.xy*.5+.5,.8,8./(8.+distanceZ));
  }
  `+(t?`void main(){submerged();}
`:"")+e.slice(i)}function gt(e){return e=R(e,"vec4 nd(vec2 uv)",`
    uniform sampler2D bayMask;
    uniform vec2 bayBend;
    bool wetPixel(vec2 uv,vec4 water){
      if(abs(water.b-.8)>=.01||water.a>=.986||water.a<=0.)return false;
      float front=textureLod(tND,uv,0.).a;
      return front<=0.||front*(8./water.a-8.)<=1.002;
    }
    vec2 seaCoord(vec2 uv){
      vec4 water=textureLod(bayMask,uv,0.);
      if(!wetPixel(uv,water))return uv;
      vec3 point=vec3((uv*2.-1.+uProj.zw)/uProj.xy,-1.)*(8./water.a-8.);
      vec2 slope=water.rg*4.-2.;
      slope*=sqrt(max(0.,1.-.25*dot(slope,slope)));
      float strength=bayBend.x*(1.+abs(point.y)*bayBend.y)/max(8.,length(point));
      vec2 bent=clamp(uv+strength*slope*vec2(uProj.x,uProj.y)/1.37,.0,1.);
      return wetPixel(bent,textureLod(bayMask,bent,0.))?bent:uv;
    }
    vec4 nd(vec2 uv)`),R(e,"vec3 col = texture2D(tColor, vUv).rgb;","vec3 col = texture2D(tColor, seaCoord(vUv)).rgb;")}function xt(){let e=83172;const t=new Uint8Array(4096*4);for(let r=0;r<t.length;r++)e=Math.imul(e,1664525)+1013904223>>>0,t[r]=e>>>24;const a=new se(t,64,64);return a.wrapS=a.wrapT=Z,a.minFilter=a.magFilter=ce,a.needsUpdate=!0,a}function ne(e){return e.mirrorsActive?e["Mirrors_"+_e[e.mirrorsProfile]+"_WATER_REFLECT_QUALITY"]:-2}function yt(e,t,a){const r=t.mirrorsActive&&t.mirrorsProfile===2,i=r&&t.Mirrors_EP_PIXELATED_WATER_REFLECTIONS&&ne(t)>=0?t.Mirrors_EP_PIXEL_SCALE:0,o=t.undertowActive&&t.Undertow_UNDERWATER_FOG;e.reefWave.value.set(a,t.Undertow_WAVE_SCALE,t.Undertow_WAVE_HEIGHT,+t.Undertow_WATER_PARALLAX),e.reefLight.value.set(+t.undertowActive,+(t.undertowActive&&t.Undertow_CAUSTICS),o?t.Undertow_WATERFOG_DENSITY:0,t.Undertow_SUNLIGHT_INTENSITY),e.reefAir.value.set(t.undertowActive&&t.Undertow_UNDERWATER_VFOG?t.Undertow_UNDERWATER_VFOG_DENSITY:0,t.Undertow_VFOG_QUALITY,+o,r?t.Mirrors_EP_DARKER_DEPTH_OCEANS*.05:0),e.bayOptions.value.set(ne(t),i?2**(i>0?i-1:i)/16:0,r?t.Mirrors_EP_PIXEL_WATER:0,+(r&&Pe(t)&&t.Mirrors_EP_WATER_GENERATED_NORMALS))}function wt(e){return!!(e.undertowActive||e.mirrorsActive||e.seaglassActive&&e.Seaglass_REFRACTION)}function Se(e,t){const a=new V(e,new N({...t,depthWrite:!1,depthTest:!1}));return a.frustumCulled=!1,a.matrixAutoUpdate=!1,a.layers.enableAll(),a}function bt(e){const t=()=>({value:new Y}),a={reefWave:t(),reefLight:t(),reefAir:t(),bayOptions:t(),reefSeed:{value:xt()},reefMap:{value:null},reefSize:{value:500},reefLife:{value:null},reefGarden:{value:0},bayDepth:{value:null},bayReflect:{value:new Oe}},r={bayMask:{value:null},bayBend:{value:new xe}},i=new xe,o=new re,l=new Map;let n,s,c,f,g,p,d,y;function w(x,h,S){const _=e.getRenderTarget(),T=e.getClearAlpha();e.getClearColor(o);try{e.setRenderTarget(x),e.setClearColor(0,0),e.clear(),e.render(h,S)}finally{e.setRenderTarget(_),e.setClearColor(o,T)}}function v(x,h){const{geometry:S,material:_}=x;return Se(S,{defines:{..._.defines},uniforms:_.uniforms,vertexShader:_.vertexShader,fragmentShader:ht(_.fragmentShader,h),side:_.side})}function E(x,h,S,_,T,z){if(yt(a,S,_),a.bayDepth.value=(h==null?void 0:h.texture)??null,h&&a.bayReflect.value.copy(h.projection),!!e){if(e.getDrawingBufferSize(i),S.undertowActive&&(S.Undertow_CAUSTICS||S.Undertow_UNDERWATER_VFOG&&z)){const M=Math.min(500,i.y);c||(c=new ee(M,M,{depthBuffer:!1}),c.texture.wrapS=c.texture.wrapT=Z,a.reefMap.value=c.texture,f=Se(new fe(2,2),{uniforms:{reefSeed:a.reefSeed,reefWave:a.reefWave,reefSize:a.reefSize},vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:dt})),c.setSize(M,M),a.reefSize.value=M,w(c,f,x)}a.reefGarden.value=+(!!z&&S.undertowActive&&S.Undertow_reef),a.reefGarden.value&&(n||(n=new ee(i.x,i.y),a.reefLife.value=n.texture,s=lt(a.reefWave)),n.setSize(i.x,i.y),w(n,s,x)),y=S.seaglassActive&&S.Seaglass_REFRACTION,y&&(g||(g=new ee(i.x,i.y,{depthBuffer:!1,type:Ae(e,"low").frameBufferType}),r.bayMask.value=g.texture),g.setSize(i.x,i.y),z?(d??(d=v(z,!0)),w(g,d,x)):(p??(p=v(T,!1)),T.updateWorldMatrix(!0,!1),p.matrix.copy(T.matrixWorld),p.matrixWorldNeedsUpdate=!0,w(g,p,x)),r.bayBend.value.set(S.Seaglass_REFRACTION_STRENGTH,+!!z))}}function b(x){return y?(l.has(x)||l.set(x,new N({defines:{...x.defines},uniforms:{...x.uniforms,...r},vertexShader:x.vertexShader,fragmentShader:gt(x.fragmentShader),depthTest:!1,depthWrite:!1})),l.get(x)):null}function u(){a.reefSeed.value.dispose(),f==null||f.geometry.dispose(),f==null||f.material.dispose(),p==null||p.material.dispose(),d==null||d.material.dispose(),n==null||n.dispose(),s==null||s.geometry.dispose(),s==null||s.material.dispose(),c==null||c.dispose(),g==null||g.dispose();for(const x of l.values())x.dispose();l.clear()}return{uniforms:a,begin:E,composite:b,dispose:u,end(){y=!1}}}function St(){const t=new Uint8Array(262144),a=2*Math.PI,r=[[5,3,.28],[3,-8,.19],[9,5,.18],[13,2,.12],[7,16,.1],[17,-9,.08],[33,6,.05]];for(let o=0;o<256;o++)for(let l=0;l<256;l++){const n=l*a/256,s=o*a/256,c=(o*256+l)*4,f=n+.09*Math.sin(2*s+n),g=s+.12*Math.cos(3*n-s),p=.09*Math.cos(2*s+n),d=-.12*Math.sin(3*n-s);let y=0,w=0,v=0;for(const[E,b,u]of r){const x=E*f+b*g+2*b,h=u*Math.cos(x);y+=u*Math.sin(x),w+=h*(E*(1+p)+3*b*d),v+=h*(b*(1-d)+2*E*p)}t[c]=Math.round(127.5+24*w/(1+.14*Math.abs(w))),t[c+1]=Math.round(127.5+24*v/(1+.14*Math.abs(v))),t[c+2]=Math.round(127.5+62*Math.sin(4*f-3*g)+37*Math.sin(9*g+4*f)+27*Math.cos(18*f-17*g)),t[c+3]=Math.round(127.5+120*y)}const i=new se(t,256,256);return i.magFilter=ce,i.minFilter=Ge,i.wrapS=i.wrapT=Z,i.generateMipmaps=!0,i.needsUpdate=!0,i}function Mt(){const e={shortWater:{value:!1},tideMap:{value:St()}};for(const t of["Lift","Mix","Chop","Body","Deep","Lens","Light","Tint"])e["tide"+t]={value:new Y};return e}function Tt(e,t,a,r){const i=_e[t.tideProfile],o=(g,p)=>t["Tide_"+i+"_"+g]??p;e.shortWater.value=Ie(t,i)===0;const l=Fe(i,o("WATER_STYLE_DEFINE")),n=o("WATER_CAUSTIC_STYLE_DEFINE"),s=t.windActive&&t.windProfile===[2,3,4][t.tideProfile]?t["wind_"+i+"_WAVING_SPEED"]??1:1,c=o("WATER_ALPHA_MULT"),f=o("WATER_REFRACTION_INTENSITY");e.tideLift.value.set(a,+o("WAVING_WATER_VERTEX"),s,l),e.tideMix.value.set(o("WATER_SPEED_MULT"),o("WATER_SIZE_MULT")*.01,+o("CLEAR_WATER_SPOTS",!1),o("WATER_FOAM_I")*.01),e.tideChop.value.set(o("WATER_BUMP_SMALL"),o("WATER_BUMP_MED"),o("WATER_BUMP_BIG"),o("WATER_BUMPINESS")),e.tideBody.value.set(c*.01,o("WATER_FOG_MULT")*.01,+(c<200&&o("BRIGHT_CAVE_WATER")),+(e.shortWater.value?o("WATER_NOISE_COLORING")===1:o("WATER_NOISE_COLORING")!==0)),e.tideLens.value.set(o("WATER_REFRACTION_DEFINE")===0?0:f,o("UNDERWATER_DISTORTION")?f:0,o("UNDERWATER_DISTORTION_STRENGTH",3),o("FRESNEL_MULTIPLIER",1)),e.tideLight.value.set(n===-1?l:n,o("WATER_CAUSTIC_STRENGTH",1),Math.sqrt(o("LIGHTSHAFT_WATER_I")*.01),+o("COMP_WATER_TWEAKS",!0)),e.tideTint.value.set(o("WATERCOLOR_R")*.01,o("WATERCOLOR_G")*.01,o("WATERCOLOR_B")*.01,o("WATERCOLOR_MODE")),e.tideDeep.value.set(o("UNDERWATERCOLOR_R")*.01,o("UNDERWATERCOLOR_G")*.01,o("UNDERWATERCOLOR_B")*.01,(r==null?void 0:r.elements[5])??1)}const _t=`
uniform vec4 tideLift;
vec3 tideWave(vec2 p){
  float x=dot(p,vec2(.7,-1.4));
  vec2 phase=vec2(1.4,1.)*(x+3.*tideLift.x*tideLift.z);
  float dh=dot(cos(phase),vec2(1.4,1.));
  return (.0125*tideLift.y)*vec3(sin(phase.x)+sin(phase.y),dh*vec2(.7,-1.4));
}
`;function Ce(e){return e.replace("vec3 crossing(",_t+`
vec3 crossing(`).replace("vec3 extra=crossing(p);","vec3 extra=crossing(p)+tideWave(p);")}const Et=`
uniform sampler2D tideMap;
uniform bool shortWater;
uniform vec4 tideMix,tideChop,tideBody,tideLens,tideLight,tideTint,tideDeep;
vec2 tideUV(vec3 pos){
  vec2 p=tideLift.w<3.?floor(pos.xz*16.)/16.:pos.xz;
  return .032*(p+2.*pos.y);
}
vec2 tideFlow(){
  return vec2(0.,-.018*tideLift.x*tideMix.x);
}
float tideNoise(vec2 uv){
  return texture2D(tideMap,uv).b;
}
float tideTile(vec2 p){
  vec2 cell=floor(p*16.)/16.;
  float phase=tideLift.x*.024;
  float pattern=tideNoise(cell*.067+phase)+tideNoise(cell*.13-phase);
  return .45+.13*mix(floor(2.*pattern),1.5,smoothstep(.04,.2,fwidth(p.x)+fwidth(p.y)));
}
vec3 tideNormal(vec3 pos,vec3 view,vec3 host,float shore){
  if(tideLift.w<2.)return host;
  vec2 uv=tideUV(pos);
  vec2 flow=tideFlow();
  float quiet=1.;
  if(tideMix.z>.5){
    float edge=tideNoise(uv.x*.045+uv*.042+flow*.006);
    quiet-=.85*min(1.,2.*(1.-smoothstep(0.,.5,edge)));
  }
  vec2 p=uv*(tideMix.y*2.5);
  flow*=2.5;
  vec2 delta=-.01*view.xz/max(.16,abs(view.y));
  if(!shortWater)for(int j=0;j<4;j++){
    p+=delta*texture2D(tideMap,p-flow).a;
    p+=delta*texture2D(tideMap,p*.25-flow*.5).a;
  }
  vec2 ripples=(texture2D(tideMap,p*4.-flow*2.).rg-.5)*tideChop.x;
  ripples+=(texture2D(tideMap,p+flow).rg-.5)*tideChop.y;
  ripples+=(texture2D(tideMap,p*.25-flow*.5).rg+texture2D(tideMap,p*.05-flow*.05).rg-1.)*tideChop.z;
  float grazing=1.-clamp(abs(view.y),0.,1.);
  vec2 tilt=ripples*(.192*tideChop.w*quiet*(1.-.7*grazing)*shore);
  vec3 shifted=normalize(vec3(tilt.x,sqrt(max(.001,1.-dot(tilt,tilt))),tilt.y));
  float fold=1.-clamp(reflect(-view,shifted).y,0.,1.);
  shifted=mix(shifted,vec3(0.,1.,0.),.5*pow(fold,8.));
  return normalize(host+shifted-vec3(0.,1.,0.));
}
vec3 coastDye(vec2 p){
  // A coastal gradient stands in for biome colours at the reef and sandbar.
  return mix(vec3(.082,.31,.67),vec3(.154,.49,.55),smoothstep(.25,.74,vn(p*.023)));
}
vec4 tidePigment(vec3 pos,float travel,float grazing){
  vec3 pigment=vec3(.43,.6,.8);
  if(tideTint.w>=2.){
    pigment=coastDye(pos.xz);
    if(tideTint.w>2.5)pigment.g=max(.39,pigment.g);
    if(tideLight.w>.5)pigment*=vec3(1.,.85,.8)*(2.-pigment);
  }
  float tile=tideTile(pos.xz);
  vec3 paint=pigment*tideTint.rgb*(tideLift.w<3.?tile*tile:.375);
  if(tideBody.w>.5){
    float cloud=tideNoise(.25*(tideUV(pos)+tideFlow()*(tideLift.w<2.?1.:2.5)));
    paint=pow(paint,vec3(1.+.25*(cloud-.5)));
  }
  float clear=exp(-.075*travel*tideBody.y);
  if(tideBody.z>.5)paint*=1.+pow(clear,4.);
  float a=(tideLift.w<3.?.84:.98)*(1.-.75*clear);
  return vec4(paint,mix(pow(a,1./tideBody.x),1.,pow(clamp(grazing,0.,1.),4.)));
}
float tideFroth(vec3 pos,float depth){
  float edge=tideLift.w<3.?min(1.2,14.4*pow(tideTile(pos.xz),8.)):
    1.6*pow(tideNoise(4.*tideUV(pos)+1.25*tideFlow()),2.);
  return .65*pow(clamp(1.-depth/max(.0001,edge),0.,1.),2.);
}
float tideGradient(vec2 p,vec2 axis){
  return dot(texture2D(tideMap,p+axis).rg-texture2D(tideMap,p-axis).rg,vec2(14.));
}
float tideCaustic(vec2 p){
  if(tideLight.x<3.){
    float c=tideTile(p);
    return 1.2*c*c*c*mix(1.,tideLight.y,c);
  }
  vec2 drift=vec2(0.,.035*tideLift.x*tideMix.x);
  float convergence=tideGradient(p*.08+drift,vec2(.001,0.))+tideGradient(p*.06-drift,vec2(0.,.001));
  float light=.35+.65*clamp(.35+.8*convergence,0.,1.);
  return light*max(0.,mix(1.,tideLight.y,convergence));
}
`,At=`
vec2 tideBed(vec3 pos,vec3 view,vec3 normal,float dist,vec3 hit){
  if(tideLens.x<=0.||hit.z<=0.)return hit.xy;
  // Refract against the short wave normal in world space. A projected
  // jitter divided by camera distance, then multiplied twice by water
  // depth, all but disappears in the shallow region where sand is visible.
  vec2 uv=tideUV(pos)*tideMix.y*6.-tideFlow()*3.;
  vec2 slope=texture2D(tideMap,uv).rg-.5;
  float bend=.10*tideLens.x*smoothstep(0.,.14,hit.z)*(1.-smoothstep(6.,16.,dist));
  vec3 facet=normalize(normal+vec3(slope.x,0.,slope.y)*bend);
  vec3 displaced=seaBed(pos,refract(-view,facet,.7502));
  if(displaced.x<shoreX(displaced.y))return hit.xy;
  return mix(hit.xy,displaced.xy,smoothstep(0.,.08,displaced.z));
}
`;function zt(e){if(e=Ce(e),!e.includes("vec3 extra=crossing(p)+tideWave(p);")||!e.includes("base=waterPaint("))throw Error("Missing bay wave or pigment");return e.replace("float bedDepth(",Et+`
  float bedDepth(`).replace("vec3 shoalLight(",At+`
  vec3 shoalLight(`).replace("vec2 bed=hit.xy;","vec2 bed=tideBed(vWorld,V,n,dist,hit);").replace("if(uLookEnabled>.5) focus*=uLookFocus;",`if(uLookEnabled>.5) focus*=uLookFocus;
    focus+=2.5*(tideCaustic(bed)-.57)*uTwilight.w;`).replace("vec3 R = reflect(-V, n);",`n=tideNormal(vWorld,V,n,smoothstep(.05,2.3,d));
    vec3 R = reflect(-V, n);`).replace("base=waterPaint(base,vWorld.xz);",`
    base=waterPaint(base,vWorld.xz);
    float pathToBed=max(.0,vWorld.y+bedDepth(vWorld.xz))/max(.025,V.y);
    vec4 dye=tidePigment(vWorld,pathToBed,1.-V.y);
    base=mix(base,dye.rgb*(.05+.95*uTwilight.w),.65*dye.a);`).replace("foam = clamp(foam, 0.0, 1.0);",`
    float froth=tideFroth(vWorld,max(0.,bedDepth(vWorld.xz)+vWorld.y));
    foam=clamp(max(foam,froth*lace)*min(1.,tideMix.w),0.,1.);`).replace("col = mix(col, foamCol, foam * 0.40);",`foamCol*=max(1.,tideMix.w);
    col = mix(col, foamCol, foam * 0.40);`).replace("float bt = clamp(bw * tr,",`tr*=1.-dye.a;
    float bt = clamp(bw * tr,`)}function Lt(e){return e=qe+`uniform mat4 projectionMatrix;
`+e,e.replace("vec3 ray=normalize(vWorld);",`
  vec3 local=mat3(viewMatrix)*vWorld;
  vec2 uv=.5+.5*local.xy*vec2(projectionMatrix[0][0],projectionMatrix[1][1]);
  float offset=.00035*tideLens.y*sin(25.*(uv.x+uv.y)+tideLift.x*tideLens.z);
  vec2 shift=2.*offset/vec2(projectionMatrix[0][0],projectionMatrix[1][1]);
  vec3 ray=normalize(vWorld+vec3(shift,0.)*mat3(viewMatrix));`).replace("vec3 inward=normalize(vec3(slope.x,-1.,slope.y));","vec3 inward=-tideNormal(hit,ray,normalize(vec3(-slope.x,1.,-slope.y)),1.);").replace("vec3 wet=mix(underside,windowLight,transmitted*(1.-.38*alpha));",`
  float bounce=min(1.,tideLens.w*coastFresnel(-dot(ray,inward)));
  vec3 wet=mix(underside,windowLight,transmitted*(1.-.38*alpha)*(1.-bounce));`).replace("vec3 c=vec3(.35,.39,.35)*pattern",`
  pattern*=1.+.68*(tideCaustic(xz)-.53)*visibility;
  vec3 c=tideDeep.rgb*vec3(.35,.39,.35)*pattern`).replace("return mix(waterTransfer(c,deep,distanceToHit*.38),deep*vec3(.32,.84,1.04),fade);",`
  vec3 transmitted=mix(waterTransfer(c,deep,distanceToHit*.38),deep*vec3(.32,.84,1.04),fade);
  vec3 medium=tideTint.w<2.?vec3(.46,.62,1.):pow(vec3(.014,.18,.37),vec3(.33,.21,.26));
  float thickness=distanceToHit*tideBody.y/48.;
  return mix(transmitted,medium*tideDeep.rgb*(.2+.1*uTwilight.w)*(.08+.92*uTwilight.w),1.-exp(-thickness*thickness));`).replace("float streak=max(0.,band-.46);","float streak=max(0.,band-.46)*(.6+.7*tideCaustic(lightPath));").replace("vec3 merged=mix(floorLight,wet,above);",`
  // Unify the grazing rays before adding shafts. Both hits converge to
  // the same far colour, including where the finite shelf ends.
  vec3 merged=mix(floorLight,wet,above);
  float horizon=1.-smoothstep(.0,.14,abs(ray.y));
  merged=mix(merged,tideDeep.rgb*vec3(.034,.13,.214)*(.12+.88*uTwilight.w),horizon);`).replace("merged+=vec3(.16,.59,.68)","merged+=tideLight.z*tideDeep.rgb*vec3(.16,.59,.68)")}const Rt=`
uniform vec4 coveDiscs; // enabled, round, brightness, dusk desaturation
uniform float coveCold;
vec3 coveBody(vec3 d,vec3 axis,vec3 light,float gain,float day,bool moon){
  if(gain<=0.||d.y<-.02)return vec3(0.);
  float delta=max(0.,1.-dot(d,axis));
  float cut=smoothstep(-.02,.03,d.y);
  vec3 tint=moon?vec3(.52,.69,1.):light;
  if(coveDiscs.y>.5){
    float radiance=min(moon?20.:40.,(moon?.001:.002)/max(.00001,delta-.0001));
    return tint*radiance*gain*cut*(moon?.64:.125);
  }
  if(delta>.004)return vec3(0.);
  vec3 right=normalize(cross(axis,vec3(.0001,1.,0.)));
  vec2 uv=vec2(dot(d,right),dot(d,cross(right,axis)))*(moon?26.:21.);
  float edge=1.-smoothstep(.94,1.,max(abs(uv.x),abs(uv.y)));
  vec2 pixel=floor(uv*9.);
  float grain=skyNoise(pixel*.37+7.);
  vec3 paint=mix(tint*.5,tint*1.3,grain)*(.72+.28*edge);
  if(moon)paint*=1.-.44*smoothstep(.41,.79,skyNoise(pixel*.13));
  float grey=dot(paint,vec3(.2126,.7152,.0722));
  paint=mix(paint,vec3(grey),.3*(1.-day)*coveDiscs.w);
  return cut*edge*gain*coveDiscs.z*paint;
}
`,Ct=`
vec3 bayVeil(vec3 d){
  if(uSkyCurtain.x<=0.||coveCold<.005||d.y<=.005)return vec3(0.);
  #ifdef SEA_MIRROR
    float steps=uSkyCurtain.w;
  #else
    float steps=uSkyCurtain.z;
  #endif
  vec2 bearing=d.xz/max(.035,d.y);
  vec2 drift=uUpperTime*vec2(.0105,-.006);
  float rise=1.-exp2(-20.*d.y);
  float sharp=1.+15.*rise*sqrt(clamp(d.y*(2.-d.y),0.,1.));
  vec2 anchor=cameraPosition.xz*.0035+vec2(4.7,9.1);
  float transmission=1.;
  for(int j=0;j<26;j++){
    if(float(j)>=steps||transmission<.01)break;
    float s=(float(j)+.5)/steps;
    vec2 q=bearing*(uSkyCurtain.y*12.5+12.*s)*.0175+anchor;
    float a=skyNoise(q*2.8+drift);
    float b=skyNoise(q.yx*2.8-drift);
    float crease=pow(max(0.,1.-1.5*abs(a+b-1.)),sharp);
    float fine=.5+.5*skyNoise(q*43.+drift*2.);
    float density=smoothstep(0.,1.,crease*fine)*(1.-s);
    transmission*=1.-min(1.,density*6./steps);
  }
  float alpha=rise*(1.-transmission);
  vec3 cyan=vec3(.1,1.,.2),blue=vec3(.1,.2,1.),rose=vec3(1.,.1,.6);
  float mode=uSkyLower.w;
  float hue=skyNoise(d.zx*2.2+vec2(7.,.017*uUpperTime));
  vec3 tint;
  if(mode<.5){
    float shift=skyNoise(d.xz*1.2+drift);
    tint=mix(mix(blue,cyan,hue),mix(blue,rose,skyNoise(d.xz*1.9-4.)),shift);
  }else if(mode<2.5)tint=mix(blue,mode<1.5?cyan:rose,hue);
  else tint=mix(uSkyLower.rgb,uSkyUpper.rgb,hue);
  return tint*tint*(alpha*alpha*.64*uSkyCurtain.x*coveCold*uTwilight.z);
}
`;function Me(e){return e.replace("vec3 skyColor(vec3 d){",Rt+`
  vec3 skyColor(vec3 d){`).replace("col += uSunColor * (disc",`if(coveDiscs.x>.5){
      col+=coveBody(d,uSunDir,uSunColor,uSunPower,sunUp,false);
      col+=coveBody(d,uMoonDir,vec3(1.),uMoon,sunUp,true);
    }else col += uSunColor * (disc`).replace("if (uMoon > 0.0)","if (coveDiscs.x<.5 && uMoon > 0.0)").replace("return colour*(.94*uSkyCurtain.x/count)","if(coveDiscs.x>.5)colour*=coveCold; return colour*(.94*uSkyCurtain.x/count)").replace("light+=night*nightCurtain(d);","light+=night*nightCurtain(d); if(coveDiscs.x>.5)light+=night*bayVeil(d);").replace("vec3 nightCurtain(vec3 d) {",Ct+`
vec3 nightCurtain(vec3 d) {
  if(coveDiscs.x>.5 && coveCold<=0.)return vec3(0.);`)}const Dt=`
uniform vec4 marineAir; // density, distance, thinning altitude, horizon fade
uniform vec4 marineEye; // rain, cave, daylight access, local visibility
float marineHeight(float y){
  float below=1.-clamp((63.+y-marineAir.z-.1)/60.,0.,1.);
  return mix(below*below,1.,.2*marineEye.x);
}
vec3 seaMist(vec3 col,vec3 d,float reach){
  if(marineAir.x<=0.)return col;
  float limit=min(coastClip,marineEye.w);
  float farRatio=min(1.,reach/limit);
  float rain=marineEye.x;
  float top=marineHeight(uCamPos.y+reach*d.y);
  float viewer=marineHeight(uCamPos.y+15.);
  float factor=mix(.1+.9*top,1.,.8*viewer)*(1.-.5*viewer*(1.-rain));
  float path=pow(reach*(.001-.0007*rain),2.-rain*rain)*reach;
  float mist=(1.-exp(-path*min(1.,192./limit)*100./marineAir.y))*factor;
  float daylight=marineEye.z;
  float cave=marineEye.y*(1.-daylight);
  mist*=marineAir.x-.1-.15*(1.-rain);
  mist*=marineEye.y>.5?(.2+.8*sqrt(daylight))*(1.-cave):daylight;
  float sun=clamp(dot(d,coastSun),-1.,1.);
  float noon=sqrt(clamp(coastSun.y/.574,0.,1.));
  float darkness=clamp(-coastSun.y/.407,0.,1.);
  float blend=pow(1.-darkness,max(.25,4.-sun-2.5*coastDay*coastDay));
  vec3 sky=mix(coastTop*(2.5-.625*max(top*top*top*top,rain))*(1.-blend),coastRim*(.9+.3*noon),blend);
  vec3 rim=mix(coastRim,coastTop,sqrt(max(0.,d.y)));
  float border=marineAir.w*(1.-exp(-3.*pow(farRatio,16.)));
  col=mix(col,sky,clamp(mist,0.,1.));
  col=mix(col,rim,border);
  return mix(col,vec3(.008,.021,.034),cave*.9*(1.-exp(-.015*reach)));
}
`,Wt=`
uniform vec4 coastMist; // distance extinction, far coast, shaft strength and tint choice
uniform vec3 coastColour,coastSun,coastLight,coastRim,coastTop;
uniform float coastDay,coastClip;
uniform float coastX[11],coastZ[11];
${Dt}
float waterEdge(float z){
  for(int i=0;i<10;i++){
    if(z>=coastZ[i+1])return mix(coastX[i],coastX[i+1],
      clamp((z-coastZ[i])/(coastZ[i+1]-coastZ[i]),0.,1.));
  }
  return coastX[10];
}
float coastVisibility(vec3 ray,float lengthToSurface){
  vec3 l=coastSun*uCamRot;
  float extent=min(120.,lengthToSurface);
  float light=0.;
  // Stratified eye-ray integration. Project each sample towards the sun and
  // reject blockers on the camera depth surface. Outside the frustum assume sky.
  for(int i=0;i<12;i++){
    float z=(float(i)+.5)/12.;
    vec3 point=ray*(extent*z*z);
    float clear=1.;
    for(int j=1;j<=4;j++){
      float k=float(j);
      vec3 test=point+l*(k*k*.95);
      if(test.z>=-.05)break;
      vec2 at=.5+.5*(uProj.xy*test.xy/(-test.z)-uProj.zw);
      if(any(lessThan(at,vec2(0.)))||any(greaterThan(at,vec2(1.))))break;
      float depth=textureLod(tND,at,0.).a;
      if(depth>0. && -test.z>1./depth+.16){
        clear=0.;
        break;
      }
    }
    light+=clear*z;
  }
  return light/6.;
}
vec3 saltAir(vec3 col,float inverseDepth,vec2 uv){
  vec2 film=(uv*2.-1.+uProj.zw)/uProj.xy;
  vec3 eye=vec3(film,-1.);
  vec3 ray=normalize(eye);
  vec3 d=uCamRot*ray;
  float distanceToHit=inverseDepth>0.?length(eye)/inverseDepth:1.e5;
  // The translucent water can be absent from the normal buffer.
  float surface=uCamPos.y/max(.0001,-d.y);
  if(d.y<0.&&surface>0.&&surface<distanceToHit){
    vec3 hit=uCamPos+d*surface;
    if(surface<-coastClip/ray.z && hit.x>waterEdge(hit.z) && hit.x<1340. && hit.z>-1200. && hit.z<200.){
      distanceToHit=surface;
    }
  }
  float mu=clamp(.5+.5*dot(d,coastSun),0.,1.);
  float sun=max(coastSun.y,0.);
  vec3 sky=mix(coastRim,coastTop,sqrt(max(0.,d.y)));
  bool geometry=distanceToHit<1.e4;
  float dist=min(distanceToHit,250.);
  if(coastMist.x>0.&&geometry){
    float beam=mu*mu*(1.-max(0.,d.y))*(1.-exp(-dist*dist/4096.));
    beam*=.1+.9*pow(1.-.7*sun,3.);
    float altitude=.5+.5*d.y;
    float top=exp(-1.4*altitude*altitude*(1.+coastDay));
    float optical=dist*coastMist.x/(256.*(6.+5.*coastSun.y));
    vec3 pigment=mix(coastColour,coastLight*sqrt(max(coastLight,vec3(0.))),beam);
    vec3 haze=mix(coastRim*.42,pigment,coastDay)*(.1+(.3+.5*coastDay)*top);
    col=mix(col,haze,1.-exp(-optical));
  }
  if(coastMist.z>0.){
    float air=coastVisibility(ray,dist)*coastMist.z;
    float sunset=pow((1.-sun)*min(1.,5.*sun),2.);
    float glare=pow(mu,18.)*sunset;
    vec3 tint=coastMist.w>.5?sky:coastLight;
    float path=1.-exp(-dist*.019);
    col+=tint*(air*path*glare*.42);
    float veil=(1.-exp2(-dist*.00015))*(1.+(1.-sun)*.5);
    col=mix(col,sky,min(.8,air*veil));
  }
  if(geometry && coastMist.y>0.){
    float fade=smoothstep(.6*coastClip,.9*coastClip,distanceToHit);
    col=mix(col,sky,fade*fade);
  }
  return geometry?seaMist(col,d,distanceToHit):col;
}
`;function kt(e){return e.replace("vec4 nd(vec2 uv)",Wt+`
    vec4 nd(vec2 uv)`).replace("/* volumetric light:",`col=saltAir(col,i0,vUv);
      /* volumetric light:`)}const Nt={grotto:et,shelf:{grotto:!0,shelf:!0,position:[25.98,1.47,-11.15],target:[24.8,.77,-14.35],fov:58},shoal:{position:[3.3,1.12,-5.5],target:[4.6,-.34,-10.2],fov:67},"rose-bay":{position:[6.5,1.02,-5],target:[8.1,2.65,-18],fov:68},"under-bay":{position:[34,-1.1,-23],target:[42,1.35,-26],fov:88}};function Ot(e,t=new Date){const a=t.getHours()*60+t.getMinutes();return a!==e&&a!==(e+1)%1440?e:a+(t.getSeconds()+t.getMilliseconds()*.001)/60}function Pt(e,t,a){const r=t/1440,i=e.Lagoon_ANIMATION_SPEED;return[.4,.3].map(o=>{const l=o*8.28*i;return e.Lagoon_WORLD_TIME_ANIMATION?r*Math.round(1200*l/(2*Math.PI))%1*2*Math.PI:a*l%(2*Math.PI)})}function Te(e,t,a=new U){const r=e[t+"_I"]/255;return a.set(...["R","G","B"].map(i=>(e[t+"_"+i]*r)**2))}function It(e){if(!e.Canopy_AURORA_PERBIOME)return 1;const t=e.Canopy_cold;return t<.005?0:t*t*(3-2*t)}function ie(e,t,a,r=e.vertexShader){return new N({fragmentShader:a,vertexShader:r,uniforms:{...e.uniforms,...t},defines:{...e.defines},transparent:e.transparent,depthTest:e.depthTest,depthWrite:e.depthWrite,side:e.side,blending:e.blending,premultipliedAlpha:e.premultipliedAlpha,toneMapped:e.toneMapped,lights:e.lights,fog:e.fog})}function io(e,t,a,r,i,o,l=!1){var ue,pe;const n=t.getObjectByName("sea");let s;if(t.traverse(L=>{var I;const G=L.material;(I=G==null?void 0:G.defines)!=null&&I.CUSTOM_SKY&&L.name==="skyDome"&&(s=L)}),!((pe=(ue=n==null?void 0:n.material)==null?void 0:ue.defines)!=null&&pe.BEACH_SURF)||!s)return null;const c=s.material,f=n.material,g=c.uniforms,p=()=>({value:new Y}),d=Ze(a),y={...d.uniforms,coveDiscs:p(),coveCold:{value:0}},w={...y,lagoonInk:p(),lagoonBody:p(),lagoonWave:p()},v={marineAir:p(),marineEye:p(),coastX:f.uniforms.uSX,coastZ:f.uniforms.uSZ,coastClip:{value:0},coastMist:p(),coastColour:{value:new U},coastSun:g.uSunDir,coastLight:g.uSunColor,coastRim:g.uHorizon,coastTop:g.uZenith,coastDay:{value:0}},E=new U,b=l&&i&&t.getObjectByName("cloudDeck");let u,x,h,S,_,T,z,M,A,C,D=!1;function q(L,G){L.userData.grotto?(S??(S=at(e)),S.show(g,G,a(),L.position,L.userData.shelf)):S==null||S.release();const I=a();x=o==null?void 0:o.depth(!!(I.enabled&&ne(I)===2&&!L.userData.bayDive))}function W(){S==null||S.hide(),h==null||h.restore(),u==null||u.end(),A&&(A.layers.mask=C,A=null),M&&M.removeFromParent(),_&&s.material===_&&(s.material=c),T&&n.material===T&&(n.material=f),D=!1}function X(){var L;h==null||h.dispose(),h=null,u==null||u.dispose(),u=null,(L=T==null?void 0:T.uniforms.tideMap)==null||L.value.dispose(),T==null||T.dispose(),M==null||M.geometry.dispose(),M==null||M.material.dispose(),T=M=null}function P(){X(),_==null||_.dispose(),z==null||z.dispose(),_=z=null}function De(L,G,I,We=!1,ke=!1){var me,he;const m=a(),k=wt(m);if(!m.enabled||!(m.seamistActive||m.moonlitActive||m.canopyActive||m.saltairActive||m.lagoonActive||m.tideActive||k)){(_||T||z)&&P();return}const te=m.canopyActive,B=m.lagoonActive,O=!!m.tideActive,oe=(B||O||k)&&!!L.userData.bayDive,ae=!!(k&&m.cloudActive&&((he=(me=b==null?void 0:b.material)==null?void 0:me.defines)!=null&&he.WEATHER_DECK));if(T&&(!!T.uniforms.tideMap!==O||!!u!==k||!!h!==ae)&&X(),te||B||O||k||m.moonlitActive){y.coveDiscs.value.set(+te,+m.Canopy_ROUND_SUN_MOON,m.Canopy_SKYBOX_BRIGHTNESS,+m.Canopy_SKY_DESATURATION),y.coveCold.value=It(m);const $=m.Lagoon_WORLD_TIME_ANIMATION&&!We&&!ke?Ot(G):G;if(w.lagoonWave.value.set(...Pt(m,$,I),+(B&&m.Lagoon_WAVING_WATER),+(!B||m.Lagoon_REFLECTION)),Te(m,"Lagoon_WATER",E),w.lagoonInk.value.set(E.x,E.y,E.z,m.Lagoon_WATER_A),w.lagoonBody.value.set(m.Lagoon_WATER_MODE,m.Lagoon_WATER_I**2,m.saltairActive&&!m.Saltair_FOG?-m.Lagoon_WATER_F:m.Lagoon_WATER_F,+B),(O||k)&&!B&&(w.lagoonInk.value.set(.026,.19,.31,.22),w.lagoonBody.value.set(0,1,26,0)),(te||m.moonlitActive)&&(_??(_=ie(c,y,be(Me(c.fragmentShader)))),s.material=_),!T){ae&&(h=nt(i,b));const F=Be(Me(ae?ze(f.fragmentShader):f.fragmentShader)),j=Ve(f.vertexShader),Q=O?zt(F):F;k&&(u=bt(i)),T=ie(f,{...w,...O?Mt():{},...u==null?void 0:u.uniforms,...h==null?void 0:h.uniforms},be(k?vt(Q):Q),O?Ce(j):j)}if(O&&Tt(T.uniforms,m,I,L.projectionMatrix),n.material=T,oe){if(!M){const F=je(T.fragmentShader),j=O?Lt(F):F,Q=new N({defines:{...T.defines},uniforms:T.uniforms,vertexShader:k?we.replace("varying vec3 vWorld;","varying vec3 vWorld; varying vec2 reefUV;").replace("gl_Position=","reefUV=.5+.5*position.xy; gl_Position="):we,fragmentShader:k?mt(j):j,depthWrite:!1,depthTest:!1,transparent:!0});M=new V(new fe(2,2),Q),M.name="Lagoon dive",M.renderOrder=1e4,M.frustumCulled=!1,M.layers.set(2)}(O||k)&&L.layers&&(A=L,C=L.layers.mask,L.layers.set(2)),e.add(M)}h==null||h.draw(L),u==null||u.begin(L,x,m,I,n,oe?M:null)}const K=m.saltairActive,ve=m.seamistActive;if(D=!oe&&(ve||K&&(m.Saltair_FOG||m.Saltair_BORDER_FOG||m.Saltair_VOLUMETRIC_FOG)),D){z??(z=ie(r,v,kt(r.fragmentShader))),v.coastClip.value=L.far,v.marineAir.value.set(ve?m.Seamist_ATM_FOG_MULT:0,m.Seamist_ATM_FOG_DISTANCE??100,m.Seamist_ATM_FOG_ALTITUDE??63,+!!m.Seamist_BORDER_FOG),v.marineEye.value.set(m.moonlitActive?m.Moonlit_rain:0,+!!m.Seamist_CAVE_FOG,L.userData.grotto?.24:1,180),v.coastMist.value.set(K&&m.Saltair_FOG?m.Saltair_FOG_DENSITY:0,+(K&&m.Saltair_BORDER_FOG),K&&m.Saltair_VOLUMETRIC_FOG?m.Saltair_VOLUMETRIC_FOG_STRENGTH:0,m.Saltair_VOLUMETRIC_FOG_TYPE);const $=v.coastColour.value;if(m.Saltair_SKY_VANILLA){const F=g.uHorizon.value;$.set(F.r,F.g,F.b).multiplyScalar(m.Saltair_SKY_I**2)}else Te(m,"Saltair_SKY",$);v.coastDay.value=g.uTwilight.value.w}}return{shots:Nt,lighting:d,prepare:q,begin:De,end:W,dispose(){W(),P(),S==null||S.dispose(),S=null},get composite(){return(u==null?void 0:u.composite(D?z:r))??(D?z:null)}}}export{Nt as bayShots,It as coldWeight,Te as linearTint,io as roseBay,Ot as tideMinute,Pt as wavePhases};
