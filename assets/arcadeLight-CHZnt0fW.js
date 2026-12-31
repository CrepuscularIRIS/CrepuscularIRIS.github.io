import{c$ as V,b3 as N,V as I,av as H,H as j,cT as k,at as q,t as Z,d0 as W}from"./index-B_hssQgy.js";import{o as X}from"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const O=[-5.3,0,-10,3.7,3.6,4.6],z=Object.keys(V),U={};function w(t,r,e,o,s,a,A){U[t]={x:r,y:e,z:o,w:s,h:a,axis:A}}for(const[t,r]of["SOUL","AM","PF","TLCF","OF"].entries())w(r,-3.85,1.935,2.9-1.35*t,1.16,.58,"x");w("ET",2.45,2.085,.6,1.09,.88,"x");for(const[t,r]of["SL","ER","LAVA","CTL","MB","RACO","NP","EP","SLRL","VF"].entries()){const e=t===2||t===8;w(r,e?3:t===5?2.645:2.72,e?1.81:t===5?2.12:2.035,1.45-t*1.2,.97,e?.29:t===5?.3:.78,"x")}for(const[t,r]of["GLSP","CB","JL","GS"].entries())w(r,-4.8+1.05*t,1.785,-7.55,.84,.28,"z");w("BS",-4.29,1.35,-3.95,.5,.5,"x");w("BC",.75,1.5,-9.44,1.8,1.05,"z");w("LIGHT",.3,1.175,-8.855,1.66,.31,"z");function Y(t,r,e){const o=t*.9856+e*.1692,s=e*.9856-t*.1692;return Math.abs(o)<.89&&Math.abs(s)<1.49&&r<.82&&r>.48||t<-4&&e>-5.6&&e<-4.9||t<-4.3&&e>-4.3&&e<-3.6&&r<1.85||r>2.8&&(t>2.49||t<-3.7)||r<2.3&&t<-3.85&&e>-3.16&&e<3.56||r<2.6&&t>2.45+.31*(e-.6)&&Math.abs(e-.6)<.59||r<2.5&&e<2.02&&t>2.72&&(!(Math.abs(e+.95)<.56||Math.abs(e+8.15)<.56)||t>3&&r<2)||r<2&&e<-7.55&&e>-8.52&&t<-1.14||t>-.95&&t<1.65&&e<-8.25&&e>-9.15&&r<1?!0:t>-.4&&t<1.9&&e<-9.45&&r<2.2}function $(t){const r=(O[5]-O[2])/(t/4),e=[0,1,2].map(o=>Math.ceil((O[o+3]-O[o])/r-1e-7)+2);return{step:r,dims:e,origin:O.slice(0,3).map(o=>o-r)}}function B(t){const{step:r,dims:e,origin:o}=$(t),[s,a,A]=e,f=s*a,p=f*A,v=new Int16Array(p).fill(-1);for(let i=1;i<A-1;i++)for(let m=1;m<a-1;m++)for(let d=1;d<s-1;d++){const n=o[0]+(d+.5)*r,h=o[1]+(m+.5)*r,c=o[2]+(i+.5)*r;v[d+m*s+i*f]=Y(n,h,c)?-1:0}const u=new Float32Array(p).fill(1);function l(i,m,d){for(let n=1;n<A-1;n++){const h=o[2]+(n+.5)*r-i.z;if(!(Math.abs(h)>i.w+r))for(let c=1;c<s-1;c++){const S=o[0]+(c+.5)*r-i.x,g=i.axis==="x"?S:h,y=i.axis==="x"?h:S;if(!(g<-.5*r||g>=.5*r||Math.abs(y)>.5*Math.max(i.w,r)))for(let C=1;C<a-1;C++){const R=o[1]+(C+.5)*r-i.y;if(Math.abs(R)>.5*Math.max(r,i.h))continue;const P=c+C*s+n*f;v[P]=m+1,u[P]=d}}}}for(const[i,m]of z.entries()){const d=U[m];if(l(d,i,1),["BS","BC","LIGHT","RACO","LAVA","SLRL"].includes(m))continue;const n=d.axis==="x"?d.x<0?.16:-.16:0;l({...d,x:d.x+n,z:d.axis==="z"?d.z+.16:d.z,y:.937,h:.025},i,.36)}const x=new Int32Array(p);let b=0;for(let i=0;i<p;i++)v[i]||(x[b++]=i);const F=new Float32Array(p),_=new Float32Array(p),L=t>=256?B(t/2):null,M=L?8:Math.max(12,Math.round(1.85/(r*r))),G=L&&new Float32Array(L.cells.length*4),E=L&&new Int32Array(p);if(L){const[i,m]=L.dims;for(let d=0;d<b;d++){const n=x[d],h=n%s+1>>1,c=Math.floor(n/s)%a+1>>1,S=Math.floor(n/f)+1>>1;E[n]=4*(h+i*(c+m*S))}}function D(i,m,d){for(let c=0;c<p;c++)F[c]=_[c]=v[c]>0?i[v[c]-1]*u[c]:0;if(L){L.solve(i,G,0);for(let c=0;c<b;c++)F[x[c]]=G[E[x[c]]]}let n=F,h=_;for(let c=0;c<M;c++){for(let g=0;g<b;g++){const y=x[g];h[y]=(n[y]+n[y-1]+n[y+1]+n[y-s]+n[y+s]+n[y-f]+n[y+f])/7.01}const S=h;h=n,n=S}for(let c=0;c<p;c++)m[4*c+d]=n[c]}return{dims:e,step:r,origin:o,cells:v,iterations:M,solve:D}}function T(t,r,e){const o=a=>r["Arcade_"+t+"_"+a],s=t==="TLCF"?1-.1*Math.cos(e+5*Math.sin(3*e)):t==="SOUL"?1-.15*Math.cos(1.25*e+4*Math.sin(2*e)):1;return["R","G","B"].map(a=>((o(a)+(t==="LAVA"&&a==="B"?.02:0))**s*o("I"))**r.Arcade_FLOODFILL_RADIUS)}function J(t,r,e,o){const s=z.map(a=>["TLCF","SOUL"].includes(a)?[0,0,0]:T(a,r,0));for(let a=0;a<3;a++)t.solve(s.map(A=>A[a]),e,a);o&&(t.solve(z.map(a=>+(a==="TLCF")),e,3),t.solve(z.map(a=>+(a==="SOUL")),e,t.cells.length*4))}const K=`
  uniform highp sampler3D uArcadeGrid;
  uniform mat4 uArcadeEye;
  uniform vec3 uArcadeBase,uArcadeScale,uFire,uIon;
  uniform vec4 uArcadePower;
  uniform float uArcadeStep,uCalibrate;

  vec3 arcadeLightAt(vec3 point){
    vec3 coord=(point-uArcadeBase)*uArcadeScale;
    if(any(lessThanEqual(coord,vec3(0.)))||any(greaterThanEqual(coord,vec3(1.))))return vec3(0.);
    // Two layers share one sampler. One border cell is black.
    coord.z=clamp(coord.z,.5*uArcadeStep*uArcadeScale.z,1.-.5*uArcadeStep*uArcadeScale.z)*.5;
    vec4 a=textureLod(uArcadeGrid,coord,0.);
    float cool=textureLod(uArcadeGrid,coord+vec3(0.,0.,.5),0.).r;
    return pow(a.rgb+a.a*uFire+cool*uIon,vec3(uArcadePower.x));
  }

  float arcadeNoise(vec3 cell){
    vec3 p=fract(cell*vec3(.143,.178,.113));
    p+=dot(p,p.zxy+19.41);
    return fract((p.x+p.z)*p.y);
  }
  float arcadeCloud(vec3 x){
    vec3 c=floor(x);
    vec3 f=smoothstep(vec3(0.),vec3(1.),fract(x));
    vec2 yz=vec2(0.);
    for(int i=0;i<2;i++){
      vec3 z=c+vec3(0.,0.,float(i));
      float l=mix(arcadeNoise(z),arcadeNoise(z+vec3(1,0,0)),f.x);
      float h=mix(arcadeNoise(z+vec3(0,1,0)),arcadeNoise(z+vec3(1,1,0)),f.x);
      yz[i]=mix(l,h,f.y);
    }
    float n=mix(yz.x,yz.y,f.z);
    return n*n*n;
  }
  vec3 spill(vec3 base,vec4 surface){
    vec3 view=receiver(vUv,surface.a);
    vec3 eye=uArcadeEye[3].xyz;
    vec3 ray=mat3(uArcadeEye)*view;
    vec3 normal=mat3(uArcadeEye)*(surface.rgb*2.-1.);
    vec3 point=eye+ray;
    if(uCalibrate>.5 && abs(point.x+3.87)<.12 && abs(point.y-1.3)<.19 && abs(point.z+1.15)<.56)return base;
    vec3 light=arcadeLightAt(point+normal*uArcadeStep);
    // Light the receiver, not the phosphor itself. Keep lettering and
    // bright speculars readable, including the calibration grid.
    float peak=max(base.r,max(base.g,base.b));
    vec3 tint=.052+.52*sqrt(clamp(base,vec3(0.),vec3(.8)));
    float diffuse=1.-smoothstep(.36,1.2,peak);
    vec3 bounce=light*tint*(uArcadePower.y*diffuse);
    vec3 haze=vec3(0.);
    if(uArcadePower.z>0.){
      // Midpoint integration stops at the first visible surface.
      float dist=length(ray);
      const int steps=16;
      vec3 delta=ray/float(steps);
      for(int i=0;i<steps;i++){
        vec3 p=eye+(float(i)+.5)*delta;
        vec3 glow=arcadeLightAt(p);
        float scatter=4.*length(glow);
        if(uArcadePower.w>.5)scatter*=arcadeCloud(p*1.53);
        haze+=glow*scatter;
      }
      haze*=min(dist,18.)*uArcadePower.z/float(steps);
    }
    // Shoulder on the additional radiance only, never on the original film.
    vec3 extra=bounce+haze;
    return base+extra/(1.+.78*extra);
  }
`;function Q(t){const r=B(t),[e,o,s]=r.dims,a=new Float32Array(r.cells.length*8),A=new Uint16Array(a.length),f=new k(A,e,o,s*2);f.name="Arcade · irradiance",f.type=q,f.minFilter=f.magFilter=Z;let p;function v(u){if(p!==u){if(!p||Object.keys(u).some(l=>l.startsWith("Arcade_")&&p[l]!==u[l]&&(l==="Arcade_FLOODFILL_RADIUS"||/^Arcade_(?!TLCF_|SOUL_)[A-Z]+_[RGBI]$/.test(l)))){J(r,u,a,!p);for(let l=0;l<a.length;l++)A[l]=W.toHalfFloat(a[l]);f.needsUpdate=!0}p=u}}return{grid:r,size:t,texture:f,update:v}}function Le(t,r){let e,o,s;function a(){e==null||e.texture.dispose(),o==null||o.dispose(),e=o=s=null}function A(f,p,v){const u=t.current??N.getState().looks["game-room-1"];if(!(u!=null&&u.enabled)||!u.arcadeActive)return e&&a(),f;s!==f&&(a(),s=f,o=X(f,K,"if(i0>.00001)col=spill(col,c0);",{uCalibrate:{value:0},uArcadeGrid:{value:null},uArcadeStep:{value:0},uArcadeEye:{value:new j},uArcadePower:{value:new H},uArcadeBase:{value:new I},uArcadeScale:{value:new I},uFire:{value:new I},uIon:{value:new I}}));const l=o.uniforms,x=u.Arcade_VOXEL_VOLUME_SIZE;if((e==null?void 0:e.size)!==x){e==null||e.texture.dispose(),e=Q(x);const{step:F,origin:_,dims:L}=e.grid;l.uArcadeStep.value=F,l.uArcadeBase.value.fromArray(_),l.uArcadeScale.value.fromArray(L.map(M=>1/(F*M))),l.uArcadeGrid.value=e.texture}e.update(u),l.uCalibrate.value=t.pixels?1:0,l.uArcadeEye.value.copy(p.matrixWorld),l.uFire.value.fromArray(T("TLCF",u,v)),l.uIon.value.fromArray(T("SOUL",u,v));const b=r?1:.26;return l.uArcadePower.value.set(1/u.Arcade_FLOODFILL_RADIUS,b*u.Arcade_FLOODFILL_BRIGHTNESS,u.Arcade_LPV_FOG?.014*b*u.Arcade_LPV_FOG_STRENGTH:0,Number(u.Arcade_LPV_CLOUDY_FOG)),o}return{select:A,dispose:a}}export{Le as arcadeLighting};
