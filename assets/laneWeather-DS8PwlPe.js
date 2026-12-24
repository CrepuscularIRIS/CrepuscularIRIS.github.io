import{V as R,aU as D,aV as O,aT as H,a3 as N,v as q,R as I,q as B,a6 as C,a8 as V,cj as j}from"./index-KLsOy6sE.js";import{i as U,r as G}from"./tick-OhucK7kw.js";const M=156,L=1040,F=e=>(e+2.6)*20,T=e=>(e+46)*20;function $(e){const i=new Uint8Array(M*L),n=new R,o=new R,t=new R;function c(){if(Math.max(n.y,o.y,t.y)<.36||Math.min(n.y,o.y,t.y)>24)return;const r=F(n.x),f=T(n.z),u=F(o.x)-r,y=T(o.z)-f,h=F(t.x)-r,v=T(t.z)-f,w=u*v-y*h;if(Math.abs(w)<.04)return;const a=Math.max(0,Math.floor(r+Math.min(0,u,h))),l=Math.min(M,Math.ceil(r+Math.max(0,u,h))),m=Math.max(0,Math.floor(f+Math.min(0,y,v))),g=Math.min(L,Math.ceil(f+Math.max(0,y,v)));for(let s=m;s<g;s++)for(let x=a;x<l;x++){const b=x+.5-r,z=s+.5-f,S=(b*v-z*h)/w,E=(u*z-y*b)/w;S>=0&&E>=0&&S+E<=1&&(i[s*M+x]=255)}}e.updateMatrixWorld(!0),e.traverseVisible(r=>{var v,w,a,l;if(!r.isMesh||r.isInstancedMesh||r.isSkinnedMesh||(v=r.material)!=null&&v.transparent||(w=r.material)!=null&&w.isShaderMaterial)return;const f=r.geometry,u=(a=f==null?void 0:f.attributes)==null?void 0:a.position;if(!u)return;const y=((l=f.index)==null?void 0:l.count)??u.count,h=(m,g)=>m.fromBufferAttribute(u,f.index?f.index.getX(g):g).applyMatrix4(r.matrixWorld);for(let m=0;m<y;m+=3)h(n,m),h(o,m+1),h(t,m+2),c()});const p=i.slice();for(let r=0;r<i.length;r++)if(i[r]){const f=r%M;for(let u=r-M;u<=r+M;u+=M)u<0||u>=i.length||p.fill(255,u-(f>0?1:0),u+(f<M-1?2:1))}const d=new D(p,M,L,O);return d.userData.transient=!0,d.minFilter=d.magFilter=H,d.name="Ajin rain shelter",d.needsUpdate=!0,d}function K(){const e=new Uint8Array(262144);let i=18441;for(let o=0;o<e.length;o++)i=Math.imul(i,1664525)+1013904223|0,e[o]=i>>>24;const n=new D(e,512,512,O);return n.userData.transient=!0,n.wrapS=n.wrapT=I,n.minFilter=n.magFilter=B,n.name="Lane rainfall noise",n.needsUpdate=!0,n}const _=24,P=`
  uniform sampler2D laneCover;
  float laneOpen(vec2 p){
    vec2 st=(p+vec2(2.6,46.))/vec2(7.8,52.);
    if(any(lessThan(st,vec2(0.)))||any(greaterThan(st,vec2(1.))))return 0.;
    return 1.-texture2D(laneCover,st).r;
  }
`;function Y(e){const i=new N({uniforms:e,transparent:!0,depthWrite:!1,vertexShader:P+`
      attribute vec4 aDrop;
      uniform float laneTime;
      uniform vec4 laneLamp[${_}];
      uniform vec3 laneLampColor[${_}],laneLight;
      varying vec2 streak;
      varying float visibility;
      varying vec3 light;
      void main(){
        vec3 c=aDrop.xyz+vec3(1.3,0.,6.);
        float drift=laneTime*(.77+.19*aDrop.w);
        c.y=mod(c.y-drift*9.,12.);
        c.z=mod(c.z+46.-drift*.48,52.)-46.;
        c.x=mod(c.x+2.6+drift*.65,7.8)-2.6;
        vec3 eye=cameraPosition-c;
        vec3 across=normalize(vec3(eye.z+.00001,0.,-eye.x));
        float d=length(eye);
        float dist=max(.1,-(viewMatrix*vec4(c,1.)).z);
        vec3 direction=vec3(-.65/9.,1.,.48/9.);
        float len=min(.21+.25*aDrop.w,.083*dist/projectionMatrix[1][1]);
        vec3 p=c+direction*position.y*len+across*position.x*min(.023,dist*.004);
        visibility=smoothstep(.8,2.8,d)*(1.-smoothstep(18.,38.,d));
        visibility*=laneOpen(c.xz)*laneOpen(p.xz)*step(.16,p.y);
        light=laneLight;
        for(int i=0;i<${_};i++){
          vec3 diff=laneLamp[i].xyz-c;
          float block=min(1.,laneLamp[i].w/(1.+dot(diff,diff)));
          light+=laneLampColor[i]*block*block;
        }
        streak=uv;
        gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);
      }
    `,fragmentShader:`
      varying vec2 streak;
      varying float visibility;
      varying vec3 light;
      uniform float laneRain,laneOpacity;
      void main(){
        float a=1.-abs(2.*streak.x-1.);
        a*=smoothstep(0.,.17,streak.y)*(1.-smoothstep(.33,1.,streak.y));
        if(a<.1||visibility<.001)discard;
        vec3 water=vec3(.76,.87,1.);
        float alpha=.3*laneRain*visibility*a*length(water)/3.;
        gl_FragColor=vec4(sqrt(water)*light*laneOpacity,alpha);
      }
    `}),n=U(new q(G(11700,{box:[7.8,12,52],size:[1,1],seed:737}),i));return n.name="Lantern lane shower",n.renderOrder=9,n}const k=P+`
  uniform sampler2D laneNoise;
  uniform float laneWet,laneFilm,laneTime,laneRain;
  float retention(vec2 p){
    float wet=laneOpen(p)*laneWet;
    if(wet<=0.||laneFilm>.5)return wet;
    vec2 q=p*.005;
    float f=0.;
    for(int i=0;i<5;i++){
      f+=texture2D(laneNoise,q).r*exp2(float(i));
      q*=.5;
    }
    float a=wet*max(0.,.8*abs(f-15.5)-1.2);
    return wet*min(.95,a/(a+1./(1.+a)));
  }

  // Cubic B-spline reconstruction with two bilinear samples per axis.
  vec3 laneWeights(float x){
    float l=(1.-x)*(1.-x)*(1.-x)/6.;
    float r=x*x*x/6.;
    float sum=l+(4.-6.*x*x+3.*x*x*x)/6.;
    return vec3(-l/sum,1.+r/(1.-sum),sum);
  }
  float laneWave(vec2 p){
    vec2 cell=p*16.-.5;
    vec2 t=fract(cell);
    vec3 x=laneWeights(t.x),y=laneWeights(t.y);
    vec4 at=(floor(cell).xxyy+.5+vec4(x.xy,y.xy))/512.;
    float lo=mix(texture2D(laneNoise,at.yz).r,texture2D(laneNoise,at.xz).r,x.z);
    float hi=mix(texture2D(laneNoise,at.yw).r,texture2D(laneNoise,at.xw).r,x.z);
    return .15*sin(16.*(mix(hi,lo,y.z)+laneTime));
  }
  vec2 laneSlope(vec3 p){
    vec3 eye=cameraPosition-p;
    float facing=clamp(normalize(eye).y,0.,1.);
    float amp=sqrt(facing/sqrt(max(4.,length(p))));
    vec2 x=vec2(.05,0.);
    vec2 grad=vec2(laneWave(p.xz+x)-laneWave(p.xz-x),
                   laneWave(p.xz+x.yx)-laneWave(p.xz-x.yx))*amp/.05;
    return normalize(vec3(.03*grad,1.-.03*dot(grad,grad))).xy;
  }
`;function X(e,i){return new N({vertexShader:e.vertexShader,uniforms:{...e.uniforms,...i},transparent:!0,depthWrite:!1,blending:e.blending,polygonOffset:!0,polygonOffsetFactor:e.polygonOffsetFactor,polygonOffsetUnits:e.polygonOffsetUnits,fragmentShader:k+e.fragmentShader.replace("float pool=smoothstep",`
        float extra=retention(vWorld.xz);
        depth=mix(depth,1.,extra);
        vec2 slope=laneSlope(vWorld)*extra*laneRain;
        float pool=smoothstep`).replace("/* rain breaks",`
        uv+=(mat3(viewMatrix)*vec3(slope.x,0.,slope.y)).xy*.23+vec2(0.,.34*slope.y);
        /* rain breaks`).replace("float fres = uF0 + (1.0 - uF0)",`
        V.y=dot(V,normalize(vec3(slope.x,1.,slope.y)));
        float reflectance=max(uF0,.02*extra);
        float fres = reflectance + (1.0 - reflectance)`)})}function Z(e,i){const n=e.clone();return n.onBeforeCompile=(o,t)=>{e.onBeforeCompile(o,t),Object.assign(o.uniforms,i),o.vertexShader=`varying vec3 lanePoint;
`+o.vertexShader.replace("#include <worldpos_vertex>",`#include <worldpos_vertex>
 lanePoint=(modelMatrix*vec4(transformed,1.)).xyz;`),o.fragmentShader=k+`varying vec3 lanePoint;
`+o.fragmentShader.replace("#include <normal_fragment_maps>",`#include <normal_fragment_maps>
        float filmAmount=retention(lanePoint.xz);
        float coat=filmAmount*clamp(dot(normal,mat3(viewMatrix)[1]),0.,1.);
        roughnessFactor=max(.085,roughnessFactor*(1.-coat));
        diffuseColor.rgb*=1.-.15*coat;
        vec2 bump=laneSlope(lanePoint)*coat*laneRain;
        normal=normalize(normal+mat3(viewMatrix)*vec3(bump.x,0.,bump.y));`)},n.customProgramCacheKey=()=>e.customProgramCacheKey()+"-ajin-monsoon",n}const W=e=>.2125*e.r+.7154*e.g+.0721*e.b,A=e=>e<=0?0:e>=1?1:e*e*(3-2*e);function J(e,i){if(!i)return{rain:1,wet:1};const n=((e+540)%1440+1440)%1440,o=(1-2**(-400/200))/(1-2**(-400/200-800/25)),t=o*2**(-800/25),c=n<480?1-(1-t)*2**(-n*5/6/200):o*2**(-(n-480)*5/6/25);return{rain:A(n/12)*A((480-n)/12),wet:c}}function Q(e,i,n=new C){const{rain:o,wet:t}=J(i,e.Monsoon_passing),c=j[e.Monsoon_WEATHER_PERBIOME?e.Monsoon_climate:0],p=c==="R"?0:e.Monsoon_blend,d=r=>((1-p)*e["Monsoon_WEATHER_R"+r]*e.Monsoon_WEATHER_RI+p*e["Monsoon_WEATHER_"+c+r]*e["Monsoon_WEATHER_"+c+"I"])/255;return n.setRGB(d("R"),d("G"),d("B")),{tint:n,rain:o*e.Monsoon_amount,wet:t*e.Monsoon_amount,exposure:"CDBV".includes(c)?1-p:1}}function ee(e){let i,n;return e.traverse(o=>{var c;const t=o.material;(c=t==null?void 0:t.uniforms)!=null&&c.uRunoff&&t.uniforms.uSmear&&(n=o),t!=null&&t.isMeshStandardMaterial&&t.color.getHex()===5661551&&o.geometry.attributes.position.count===4&&(i=o)}),{road:i,mirror:n}}function te(e){const i=[],n=new Map,o=new Map;let t;function c(a){a!=null&&a.isColor&&!n.has(a)&&n.set(a,a.clone())}e.traverse(a=>{var m,g;(a.isPointLight||a.isSpotLight)&&i.push(a),(a.isHemisphereLight||a.isDirectionalLight||a.isAmbientLight)&&(c(a.color),c(a.groundColor));const l=(m=a.material)==null?void 0:m.uniforms;if(l!=null&&l.uCloudLit){t=l.uCloudLit;for(const s of["uZenith","uHorizon","uGround","uSunColor","uGlow","uCloudLit","uCloudShade"])c((g=l[s])==null?void 0:g.value);for(const s of["uStars","uCover","uSunPower"])l[s]&&o.set(l[s],{name:s})}}),i.sort((a,l)=>l.intensity-a.intensity);const p=[],d=[];for(let a=0;a<_;a++)p.push(new V(0,0,0,0)),d.push(new C(0));const r=e.fog,f=new C,u=new C;let y,h=!1;function v({tint:a,rain:l},m){h=!0;for(const[s,x]of n)x.copy(s),s.lerp(u.copy(a).multiplyScalar(W(x)),l);for(const[s,x]of o)x.old=s.value,s.value=x.name==="uCover"?s.value+(.93-s.value)*l*.62:s.value*(1-l);r&&(f.copy(r.color),y=r.density,u.copy(a).multiply(a),u.multiplyScalar(Math.min(3,1.2*W(f)/Math.max(.001,W(u)))),r.color.lerp(u,l),r.density=y+l*.012);const g=t?W(n.get(t.value)??t.value):.12;m.copy(a).multiplyScalar(.29+.48*Math.sqrt(Math.max(0,g)));for(let s=0;s<_&&s<i.length;s++){const x=i[s],b=x.matrixWorld.elements;p[s].set(b[12],b[13],b[14],Math.sqrt(Math.max(0,x.intensity))*.7),d[s].copy(x.color).multiplyScalar(1.4)}}function w(){if(h){for(const[a,l]of n)a.copy(l);for(const[a,l]of o)a.value=l.old;r&&(r.color.copy(f),r.density=y),h=!1}}return{apply:v,restore:w,position:p,colour:d}}function oe(e,i,n){let o,t,c,p;const d=new C;function r(v,w){var s;const a=n();if(!a.enabled||!a.monsoonActive){h();return}o??(o=te(e));const l=Q(a,v,d),m=a.Monsoon_REFLECTION_RAIN&&l.exposure*l.wet>1e-5,g=a.Monsoon_WEATHER&&l.rain>0;if(t||(t={laneTime:{value:0},laneRain:{value:0},laneWet:{value:0},laneFilm:{value:0},laneLight:{value:new C},laneOpacity:{value:0},laneCover:{value:null},laneNoise:{value:null},laneLamp:{value:o.position},laneLampColor:{value:o.colour}}),o.apply(l,t.laneLight.value),t.laneTime.value=w,t.laneRain.value=l.rain,t.laneOpacity.value=a.Monsoon_WEATHER_OPACITY,t.laneWet.value=l.wet,t.laneFilm.value=a.Monsoon_REFLECTION_RAIN_TYPE,g||m?(s=t.laneCover).value??(s.value=$(i)):t.laneCover.value&&(t.laneCover.value.dispose(),t.laneCover.value=null),g&&!c?(c=Y(t),e.add(c)):g||f(),m&&!p){const{road:x,mirror:b}=ee(i);t.laneNoise.value=K(),p=[];for(const[z,S]of[[x,Z],[b,X]])z&&(p.push([z,z.material]),z.material=S(z.material,t))}else m||u()}function f(){c&&(c.removeFromParent(),c.geometry.dispose(),c.material.dispose(),c=null)}function u(){if(p){for(const[v,w]of p)v.material.dispose(),v.material=w;p=null,t.laneNoise.value.dispose(),t.laneNoise.value=null}}function y(){o==null||o.restore()}function h(){var v;y(),f(),u(),(v=t==null?void 0:t.laneCover.value)==null||v.dispose(),t=o=null}return{begin:r,end:y,dispose:h}}export{oe as laneWeather,J as showerAt,Q as weatherState};
