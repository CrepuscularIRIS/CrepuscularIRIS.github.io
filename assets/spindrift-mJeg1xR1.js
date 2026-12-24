import{w as G,cl as V,cm as E,am as X,an as C,a1 as N,a2 as j,b1 as q,V as W,a5 as F,a8 as I,a3 as k,a4 as H,v as B,ac as J}from"./index-KLsOy6sE.js";import{b as K}from"./tick-OhucK7kw.js";import{g as Q}from"./breezeBeds-D-7c1Lfv.js";import{l as Z}from"./sceneHours-BmMCDglZ.js";const $=`
attribute vec4 grain,flight;
uniform float driftTime;
uniform vec2 driftAir;
varying vec2 disk;
varying vec3 drift;
varying float reach;
const float turn=6.283185307;
void main(){
  vec3 p;
  float age=fract(driftTime*flight.w+flight.x);
  float angle=flight.y*turn;
  float radius=grain.w;
  float kind=flight.z;
  float opacity=sin(age*3.14159265);
  #ifdef SPRAY_LUX
    // Launch a little before the present time. Use the same along-shore
    // coordinate and both advancing fronts as the host's wet sand.
    // Only the breaking lip throws droplets, the inland film stays flat.
    float elapsed=age/flight.w;
    vec2 sheet;
    vec4 foam=swash(0.,grain.z,driftTime-elapsed,sheet);
    float pitch=grain.y;
    float arc=age*(1.-age);
    p=vec3(grain.x-min(sheet.y,.14)+.23-elapsed*(.12+.28*pitch),
      .008+.045*clamp(sheet.y,0.,.14)+4.905*elapsed*(1./flight.w-elapsed),grain.z);
    p.xz+=(vec2(-.25,sin(angle))*.32+driftAir*.12)*elapsed;
    opacity*=.16+.78*clamp(foam.x+foam.y,0.,1.);
    radius*=.7+.6*age;
    if(kind<.5){
      p.y=.006+.042*clamp(sheet.y,0.,.14)+.047*arc;
      radius*=5.6;
    }
  #elif defined(SPRAY_BL)
    p=grain.xyz;
    p.x+=.22*sin(age*turn+angle)+driftAir.x*.08*age;
    p.y+=age*1.56;
    p.z+=.09*cos(angle+age*turn)+driftAir.y*.08*age;
  #else
    p=grain.xyz;
    if(kind==1.){
      float life=1./flight.w;
      p.y+=4.905*age*(1.-age)*life*life;
      p.x+=.42*age*cos(angle);
      p.z+=.26*age*sin(angle);
    }else{
      p.x+=.14*sin(angle+age*7.)+driftAir.x*.27*age;
      p.y+=age*(kind==2.?1.12:1.84);
      p.z+=.22*age*sin(angle)+driftAir.y*.12*age;
      if(kind==2.)radius*=.4+age;
      #ifdef SPRAY_CR
        if(kind>=3.){
          float spin=age*turn*1.6+angle;
          p.x+=.24*cos(spin);
          p.z+=.19*sin(spin);
          p.y+=.1*sin(angle+age*14.);
        }
      #elif defined(SPRAY_CU)
        p.x+=.26*sin(age*4.+p.z)*age;
        p.y*=.85;
      #else
        if(kind>=3.)p.y+=.24*sin(angle+age*turn);
      #endif
    }
  #endif
  #if defined(SPRAY_EP) || defined(SPRAY_CU) || defined(SPRAY_CR)
    if(kind>=3.)radius*=2.2;
  #endif
  vec4 v=modelViewMatrix*vec4(p,1.);
  reach=length(v.xyz);
  disk=uv*2.-1.;
  vec2 size=vec2(radius);
  if(kind==1.)size.x*=.62;
  float spin=angle+age*(kind==2.?2.:.5);
  v.xy+=mat2(cos(spin),sin(spin),-sin(spin),cos(spin))*(disk*size);
  gl_Position=projectionMatrix*v;
  drift=vec3(kind,opacity,flight.y);
}
`,ee=`
uniform sampler2D driftDepth;
uniform vec4 driftMode;
uniform vec2 driftClip;
uniform vec3 driftSky;
varying vec2 disk;
varying vec3 drift;
varying float reach;
// Stable screen-space thinning keeps still view and the photo identical.
float stipple(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711,.00584))));}
float spindriftContact(float background,float front){
  // The source offsets clip depth by a quarter block before decoding
  // window depth. Collapse both projections here, at half a metre/block.
  float span=driftClip.y-driftClip.x;
  float shifted=front-.125*driftClip.y/span;
  float back=2.*span*background/(driftClip.y+background);
  float face=2.*span*shifted/(driftClip.y+shifted);
  return smoothstep(0.,.5,back-face);
}
void main(){
  float q=texelFetch(driftDepth,ivec2(gl_FragCoord.xy),0).a;
  float front=1./gl_FragCoord.w,behind=1./max(q,1e-6);
  float kind=floor(drift.x+.5),a=drift.y;
  float rr=dot(disk,disk);
  // Resolve the dither's expected coverage on larger sprites. One
  // binary sample per pixel otherwise turns into a visible mesh.
  float wide=1.-smoothstep(.26,.59,fwidth(disk.x));
  if(rr>1.)discard;
  vec3 rgb;
  #ifdef SPRAY_LUX
    if(driftMode.x>.5)a*=spindriftContact(behind,front);
    else if(behind<front)discard;
    float mist=exp(-4.*rr)*.43;
    float bead=.78*(1.-smoothstep(.13,.9,rr));
    a*=kind<.5?mist:bead;
    rgb=vec3(.74,.92,1.)*(driftSky*1.1+.24);
    rgb+=vec3(.76,.65,.49)*pow(max(0.,1.-length(disk-vec2(.18,.32))),6.);
  #else
    if(behind<front)discard;
    #ifdef SPRAY_BL
      float torch=drift.z;
      float strength=torch>=.9?driftMode.z:1.;
      float core=1.-smoothstep(.001,.036,rr);
      float halo=driftMode.y*exp(-6.*sqrt(rr))*(1.-smoothstep(.52,1.,rr));
      a*=core+.32*halo;
      rgb=driftSky*.18+vec3(1.,.49,.075)*strength*torch*torch*(.63+core);
    #else
      float d=stipple(gl_FragCoord.xy);
      float coverage=clamp(reach*2.-1.,0.,1.);
      if(driftMode.y>.5)a*=mix(step(d,coverage),coverage,wide);
      bool water=kind==1.,smoke=kind==2.;
      float power=0.;
      vec3 tint=water?vec3(.13,.28,.94):smoke?vec3(.54,.51,.49):
        kind==3.?vec3(.48,.13,.86):kind==4.?vec3(.82,.08,.04):vec3(.93,.51,.17);
      #ifdef SPRAY_EP
        if(kind==6.)tint=vec3(1.,.39,.06);
      #endif
      if(smoke){
        float clouds=.63+.28*sin(disk.x*6.+sin(disk.y*7.+drift.z*6.283185307));
        a*=.49*clouds*exp(-rr*3.5);
      }else if(water){
        a*=1.-smoothstep(.12,.92,rr);
      }else{
        float core=exp(-22.*rr);
        float aura=.17*exp(-5.*rr);
        a*=min(1.,core+aura);
      }
      if(driftMode.x>.5){
        if(water){
          a*=mix(step(d,.4),.4,wide);
          vec3 m=1.-tint;
          m*=m;m*=m;
          tint=.7*(1.-m*m);
        }else if(smoke){
          a*=.5;
        }else if(kind<4.5){
          power=clamp(tint.r*8.,1.6,5.);
          tint*=sqrt(tint);
        }else{
          power=2.;
          if(kind==5.)tint*=vec3(1.2,1.,.5);
        }
      }
      // Small tinted sprite cohorts only. Smoke and spray have a white
      // vertex multiplier even when the material has its own colour.
      if(driftMode.z>.5&&kind>=3.)power=5.;
      float ambient=.35+.65*drift.z;
      rgb=tint*(driftSky*ambient+power);
    #endif
  #endif
  if(a<.001)discard;
  gl_FragColor=vec4(rgb,clamp(a,0.,1.));
}
`;function te(a,g=!1){if(a==="LUX")return{position:[-.83,.76,-5.86],target:[1.29,.31,-7.92],fov:53};const{position:e,target:d}=Q(a,!0,g),o=a==="EP"?.15:a==="CU"?.012:a==="CR"?.005:.026;return{position:e,target:[d[0],o+(a==="BL"?1.12:.78),d[2]],fov:54}}function ie(a,g){const e=K(3311+a.charCodeAt(1)),d=[],o=[],f=new G(2,2),i=new V;for(const t of["position","uv"])i.setAttribute(t,f.attributes[t]);i.index=f.index;const s=(t,r,n,u,p,l)=>{d.push(t,r,n,u),o.push(e(),e(),p,l)};if(a==="LUX")for(let t=0;t<4700;t++){const r=-3.2-14*e();s(g(r),e(),r,.003+.01*e(),t%4===0?0:1,1/(.14+.33*e()))}else if(a==="BL")for(let t=0;t<560;t++)s((e()-.5)*2.25,-.9+e()*.44,(e()-.5)*1.45,.04+.073*e(),3,.16+.15*e());else{const t=a==="EP",r=a==="CR";for(let n=0;n<410;n++){const u=n<42,p=r?.93*Math.sin(n%3*2.094):t?n%2?-.82:.82:-.42,l=u?(e()-.5)*.94:p+(e()-.5)*(r?.62:t?.71:.92),h=u?(t?2.03:1.68)+.28*e():.61+.42*e(),m=u?3+n%3:n%(t?4:r?19:6)===0?2:e()<(t?.57:r?.18:.33)?1:(t?[3,3,4,6,5]:r?[3,5,3,4]:[5,5,4])[n%(t?5:r?4:3)],x=m===2?.15+.17*e():m===1?.005+.016*e():.004+.009*e();s(l,-.76,h,x,m,m===1?1/(.29+.37*e()):.19+.39*e())}}return i.setAttribute("grain",new E(new Float32Array(d),4)),i.setAttribute("flight",new E(new Float32Array(o),4)),i.instanceCount=d.length/4,i}function re(){const a=new X,g=[],e=[],d=[],o=(p,l,h,m)=>{for(const x of[p,l,h])g.push(...x.slice(0,3)),e.push(...m),d.push(x[3]??0)},f=[0,.1,0],i=[.28,0,0],s=[-.34,0,0],t=[0,-.18,0],r=[.36,.43,0],n=[.44,.35,0],u=[.6,.31,0];for(const p of[-1,1]){const l=[0,0,.12*p],h=[-.22,.57,.61*p,1];o(l,s,f,[.91,.45,.15]),o(l,f,i,[1,.65,.31]),o(l,t,i,[.7,.18,.07]),o(l,t,s,[.52,.09,.05]),o(l,h,s,[1,.75,.44]),o(l,h,i,[1,.88,.65]),o(l,s,[-.65,.46,0],[.95,.56,.25]),o(l,r,i,[1,.81,.55]),o(i,r,n,[1,.56,.18])}return o(r,n,u,[1,.1,.022]),a.setAttribute("position",new C(g,3)),a.setAttribute("color",new C(e,3)),a.setAttribute("fold",new C(d,1)),a}function ae(a,g,e){return g==="BL"?a.set(+e.Spindrift_PARTICLE_RENDERING_FIX,+e.Spindrift_BLOOMY_PARTICLES,e.Spindrift_LIT_PARTICLE_BRIGHTNESS,0):g==="LUX"?a.set(+e.Spindrift_SOFT_PARTICLES,0,0,0):a.set(+e.Spindrift_IPBR_PARTICLE_FEATURES,+e.Spindrift_REDUCE_CLOSE_PARTICLES,+e.Spindrift_GLOWING_COLORED_PARTICLES,0)}function ne(a,g){const e=re(),d=new k({side:J,uniforms:g,vertexColors:!0,toneMapped:!1,vertexShader:`
      uniform float driftTime;
      attribute float fold;
      varying vec3 paper;
      void main(){
        paper=color;
        vec3 p=position;
        float flap=.47*sin(driftTime*2.6+modelMatrix[3].x);
        vec2 wing=vec2(abs(p.z),p.y);
        wing=mat2(cos(flap),sin(flap),-sin(flap),cos(flap))*wing;
        if(fold>.5)p.yz=vec2(wing.y,sign(p.z)*wing.x);
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
      }`,fragmentShader:`
      uniform sampler2D driftDepth;
      uniform vec3 driftSky;
      varying vec3 paper;
      void main(){
        if(texelFetch(driftDepth,ivec2(gl_FragCoord.xy),0).a>gl_FragCoord.w)discard;
        gl_FragColor=vec4(paper*(driftSky*.44+vec3(.97,.72,.47)),1.);
      }`}),o=[[-.57,.12,.38,.46],[.15,-.18,.43,.68],[.72,.28,.27,.37]].map(([f,i,s,t])=>{const r=new B(e,d);return r.scale.setScalar(t),r.position.set(f,i,s),r.userData.rest=i,a.add(r),r});return{tick(f){for(const[i,s]of o.entries())s.position.y=s.userData.rest+.11*Math.sin(f*1.43+i*1.62),s.rotation.set(.18,.45*Math.cos(i+f*.91),.04*Math.sin(1.3*f+i))},dispose(){e.dispose(),d.dispose()}}}function oe(a,g,e,d,o){var x,_;const f=e==="LUX",i=e==="BL",s=new N(1,1,{type:j,depthBuffer:i}),t=new q;if(t.name="Drift field",!f){const[v,b,y]=d.target;t.position.set(v,b,y),t.rotation.y=Math.atan2(d.position[0]-v,d.position[2]-y)}const r=f?(_=(x=g.getObjectByName("sea"))==null?void 0:x.material)==null?void 0:_.uniforms:null,n={driftClip:{value:new F},driftDepth:{value:a.rtND.texture},driftMode:{value:new I},driftTime:{value:0},driftAir:{value:new F},driftSky:{value:new W},driftImage:{value:null}};f&&(n.uSwash=(r==null?void 0:r.uSwash)??{value:new I(1.6,8,1.1,.66)});const u=new k({uniforms:n,depthTest:!1,depthWrite:!1,toneMapped:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:"uniform sampler2D driftImage;void main(){gl_FragColor=texelFetch(driftImage,ivec2(gl_FragCoord.xy),0);}"}),p=new k({uniforms:n,defines:{["SPRAY_"+e]:1},transparent:!0,depthWrite:!1,toneMapped:!1,depthTest:i,vertexShader:(f?o.SWASH_GLSL:"")+$,fragmentShader:ee});i&&(p.blending=H);const l=new B(ie(e,o==null?void 0:o.shoreX),p);l.frustumCulled=!1,t.add(l);const h=i?ne(t,n):null;function m(v,b,y,c,w){var D;const{profile:U,current:{minute:Y}}=b,A=Z(U,Y),S=Math.min(1,Math.max(0,Math.sin(A.elevation*Math.PI/180)*1.6)),M=Math.exp(-Math.abs(A.elevation-4)*.11);n.driftSky.value.set(.21+.72*S+.68*M,.24+.71*S+.24*M,.38+.61*S);const R=c!=null&&c.outdoor?w?.4:c.now.speed:0,z=R*((c==null?void 0:c.dir[0])??0),L=R*((c==null?void 0:c.dir[1])??0),P=Math.cos(t.rotation.y),T=Math.sin(t.rotation.y);n.driftAir.value.set(z*P-L*T,z*T+L*P),n.driftTime.value=f&&!w?((D=r==null?void 0:r.uTime)==null?void 0:D.value)??y:y;const O=ae(n.driftMode.value,e,v);i&&(p.depthTest=!!O.x,h.tick(y))}return{update:m,draw(v,b,y){s.setSize(a.w,a.h),n.driftClip.value.set(b.near,b.far),n.driftImage.value=v;const c=a.r,w=c.autoClear;y.call(a,u,s);try{c.setRenderTarget(s),i&&c.clearDepth(),c.autoClear=!1,c.render(t,b)}finally{c.autoClear=w}return s.texture},dispose(){t.clear(),h==null||h.dispose();for(const v of[u,l.geometry,p,s])v.dispose()}}}function ce(a,g,e,d,o){const f=te(e,d);let i;function s(){i==null||i.dispose(),i=null}return{shot:f,dispose:s,get active(){return!!i},begin(t,r,...n){if(!a.params.enabled||!t.enabled||!t.spindriftActive||r.userData.strandDive||r.userData.bayDive){s();return}i??(i=oe(a,g,e,f,o)),i.update(t,...n)},finish(t,r,n,u){const p=t.tComp.value;try{return t.tComp.value=i.draw(p,r,n),u()}finally{t.tComp.value=p}}}}export{ae as driftMode,ce as spindrift};
