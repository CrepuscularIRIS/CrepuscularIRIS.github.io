import{av as ae,E as fe,R as be,t as _e,L as ye,G as Ee,a1 as Re,bv as Me,aX as Se,a7 as we,V as U,H as ve,aU as Te,w as de,Q as Ie,O as Ae,aF as Oe,aG as $,o as Le,el as Ne,v as Ge,b1 as Be}from"./index-B_hssQgy.js";import{l as Ce}from"./sceneHours-BmMCDglZ.js";import{u as Fe}from"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";function De(s){const l=new Uint8Array(65536);let E=7201;for(let f=0;f<128;f++)for(let a=0;a<128;a++){const h=a%32-16,b=f%32-16,y=(f*128+a)*4,R=s==="CR"?Math.max(Math.abs(h),Math.abs(b)):s==="CU"?Math.hypot(h,b):Math.abs(h)+Math.abs(b),G=(a+f&3)===0,T=s==="CU"?Math.abs(R-10)<1||Math.abs(R-6)<1:s==="CR"?R===10||R<4:R===14||R===9||R<3,I=T?1:G?.54:.76;l[y]=Math.round(255*I),l[y+1]=Math.round((T&&s!=="CU"?223:255)*I),l[y+2]=Math.round((T&&s==="EP"?172:255)*I),E=Math.imul(E,1664525)+1013904223>>>0,l[y+3]=E>>>24}const t=new fe(l,128,128);return t.wrapS=t.wrapT=be,t.magFilter=_e,t.minFilter=ye,t.generateMipmaps=!0,t.needsUpdate=!0,t}const Pe=`
float threadStep(float mid,float edge,bool doll){
  float d=doll?abs(edge-1.)-abs(mid-1.):mid-edge;
  return sign(d)*clamp(abs(d)-.05,0.,.2);
}
float crownLamp(vec3 dye,vec2 uv,float power,float dist,float lod,bool safe,bool farGlow){
  vec2 cell=abs((floor(uv*16.)+.5)*.125-1.);
  float core=safe?.3:1.-max(cell.x,cell.y);
  float emission=1.7*(.3+core+pow(.33*dot(dye,dye),power));
  float fade=farGlow?clamp((dist-60.)/200.,0.,1.)*clamp(.4*lod,0.,1.):0.;
  return mix(emission,2.,fade);
}
`,ke=Pe+`
varying vec3 textile;
uniform sampler2D yarn;
uniform vec4 weaving,carving,lamps;
// Principal axis of the UV footprint. Compute the orientation on the
// texture side, avoiding inversion at edge-on triangles.
vec3 frameThread(vec2 coord,vec2 dx,vec2 dy,int taps,float lod){
  if(taps==0)return textureGrad(yarn,coord,dx,dy).rgb;
  vec2 h=vec2(dx.x,dy.x),v=vec2(dx.y,dy.y);
  float xx=dot(h,h),yy=dot(v,v),xy=dot(h,v);
  vec2 pair=vec2(xx-yy,2.*xy);
  float angle=dot(pair,pair)<1e-24?0.:.5*atan(pair.y,pair.x);
  vec2 axis=vec2(cos(angle),sin(angle))*sqrt(.5*(xx+yy+length(pair)));
  vec3 total=vec3(0.);
  for(int i=0;i<16;i++){
    if(i>=taps)break;
    vec2 sampleUV=coord+axis*((float(i)+.5)/float(taps)-.5);
    total+=textureLod(yarn,sampleUV,taps>=8?.4*lod:0.).rgb;
  }
  return total/float(taps);
}
float threadHeight(vec2 uv,vec3 tint){
  return length(textureLod(yarn,uv,0.).rgb*tint);
}
vec3 threadNormal(vec3 n,vec3 point,vec2 uv,vec3 tint,vec3 cloth,bool doll,float amount){
  vec2 stepSize=max(vec2(1./carving.z),fwidth(uv));
  float mid=length(cloth);
  vec2 slope;
  for(int i=0;i<2;i++){
    vec2 off=i==0?vec2(stepSize.x,0.):vec2(0.,stepSize.y);
    slope[i]=threadStep(mid,threadHeight(uv+off,tint),doll)
            -threadStep(mid,threadHeight(uv-off,tint),doll);
  }
  slope=clamp(slope*amount*.025*sqrt(carving.z/128.)/(carving.z*stepSize),-1.,1.);
  vec3 x=cross(dFdy(point),n),y=cross(n,dFdx(point));
  vec3 tu=x*dFdx(uv.x)+y*dFdy(uv.x),tv=x*dFdx(uv.y)+y*dFdy(uv.y);
  vec3 detail=slope.x*tu+slope.y*tv;
  return normalize(n+detail*inversesqrt(max(max(dot(tu,tu),dot(tv,tv)),1e-18)));
}
`,ze=`
  vec2 coord=textile.xy;
  bool doll=textile.z>.5&&textile.z<1.5;
  bool bulb=textile.z>1.5;
  bool finish=!doll||weaving.y>.5;
  vec3 dye=sRGBTransferOETF(vec4(diffuseColor.rgb,1.)).rgb;
  vec2 du=dFdx(coord),dv=dFdy(coord);
  float lod=max(0.,log2(max(1.,128.*max(length(du),length(dv)))));
  vec3 yarnColor=frameThread(coord,du,dv,doll||bulb||textile.z<0.?0:int(weaving.x),lod);
  vec3 paint=dye*yarnColor;
  if(bulb){
    float e=crownLamp(dye,coord,textile.z,length(vViewPosition)*lamps.z,lod,lamps.x>.5,lamps.y>.5);
    totalEmissiveRadiance=diffuseColor.rgb*(.48*e);
    diffuseColor.rgb*=diffuseColor.rgb;
  }else if(textile.z>=0.){
    float strength=doll?carving.y:carving.x;
    if(finish&&strength>0.)normal=threadNormal(normal,-vViewPosition,coord,dye,paint,doll,strength);
    if(finish&&weaving.z>0.){
      vec2 grid=floor(coord*weaving.w)/(weaving.w*3.);
      float grain=textureLod(yarn,grid,0.).a+.6;
      float power=(doll?.75:1.)*.0027*weaving.z*max(0.,1.-.3*dot(paint,paint))*max(0.,1.-.25*lod);
      paint*=pow(grain,power);
    }
    vec3 factor=sRGBTransferEOTF(vec4(paint,1.)).rgb;
    totalEmissiveRadiance*=factor/max(diffuseColor.rgb,vec3(.00001));
    diffuseColor.rgb=factor;
  }
`;function Ue(s,n){const l=De(s),E=new ae,t=new ae,f=new ae;return{compile(a){for(const[h,b]of Object.entries({yarn:l,weaving:E,carving:t,lamps:f}))a.uniforms[h]={value:b};a.vertexShader=`attribute vec3 cloth; varying vec3 textile;
`+a.vertexShader.replace("#include <begin_vertex>",`#include <begin_vertex>
 textile=cloth;`),a.fragmentShader=ke+a.fragmentShader.replace("#include <lights_physical_fragment>",ze+`
#include <lights_physical_fragment>`)},update(a){E.set(a.Brocade_ANISOTROPIC_FILTER,+a.Brocade_ENTITY_GN_AND_CT,a.Brocade_COATED_TEXTURES?a.Brocade_COATED_TEXTURE_MULT:0,a.Brocade_COATED_TEXTURE_RES??64);const h=a.Brocade_GENERATED_NORMALS?a.Brocade_GENERATED_NORMAL_MULT:0;t.set(h,h&&(a.Brocade_GENERATED_NORMAL_ENTITY_MULT||h),a.Brocade_GENERATED_NORMAL_RES,0),f.set(+a.Brocade_IPBR_COMPAT_MODE_DEFINE,+a.Brocade_DISTANT_LIGHT_BOKEH,128/n,0)},dispose(){l.dispose()}}}function Ve(s,n,l=!1){const E=new Ee;E.name="Miniature theatre";const t=new Re,f=new Me,a=new Se,h=new we(1,.035,5,48),b=[t,f,a,h],y=new U,R=new U(0,0,1),G=new Ie,T=new ve,I=new Te,u=new U,p=[],c=new Map;function i(e,o="base",w=0,m=0){const x=[e,o,w,m].join("/");return c.has(x)||(c.set(x,p.length),p.push({type:o,phase:w,center:m,rgb:new de(e).convertLinearToSRGB().toArray()})),c.get(x)}let d=[],_=[],M=[],O=[],A=0;function F(e){const o=new Ae(new Oe,n);o.geometry.setAttribute("position",new $(d,3)),o.geometry.setAttribute("normal",new $(_,3)),o.geometry.setAttribute("ink",new $(M,1)),l&&o.geometry.setAttribute("cloth",new $(O,3)),O=[],o.name=e,o.receiveShadow=!0,E.add(o),d=[],_=[],M=[]}function r(e,o,w,m,x,g,v,L,N=0){var re;T.compose(y.set(o,w,m),G.setFromAxisAngle(R,N),new U(x,g,v)),I.getNormalMatrix(T);const{position:q,normal:ge}=e.attributes;for(let Y=0;Y<(((re=e.index)==null?void 0:re.count)??q.count);Y++){const Q=e.index?e.index.getX(Y):Y;if(y.fromBufferAttribute(q,Q).applyMatrix4(T),d.push(y.x,y.y,y.z),y.fromBufferAttribute(ge,Q).applyNormalMatrix(I),_.push(y.x,y.y,y.z),l){const{uv:ne}=e.attributes;if(A>1)O.push(ne.getX(Q),ne.getY(Q),A);else if(Y%3===2){const J=d.length-9;y.fromArray(_,J).add(u.fromArray(_,J+3)).add(u.fromArray(_,J+6));const te=Math.abs(y.x),oe=Math.abs(y.y),ie=Math.abs(y.z),se=A?4:2.5;for(let Z=J;Z<d.length;Z+=3)O.push(d[Z+(te>oe&&te>ie?2:0)]*se,d[Z+(oe>te&&oe>ie?2:1)]*se,A)}}M.push(L)}}function D(e,o,w,m,x,g,v){r(t,(e+w)/2,(o+m)/2,x,Math.hypot(w-e,m-o),g,g,v,Math.atan2(m-o,w-e))}const k={EP:[4594468,15711605,5758682,16738116],SOL:[1059641,13080673,9956285,16757918],CU:[3153986,14130072,15172319,8315381],CR:[1188925,15642177,16413073,7728626]}[s],[P,S,B,z]=k.map(e=>i(e)),V=i(988193),j=i(1250334),pe=i(15981499),he=i(2110543),K=s==="CR",H=s==="CU",X=s==="EP";r(t,0,0,.016,1.48,.88,.034,V);for(let e=-10;e<=10;e++)if(r(t,e*.068,0,.036,.064,.78,.005,e%2?j:i(1579049)),H||K){const o=K?.024*(1+(e*e+5)%7):.11+.08*Math.cos(e*.85);r(t,e*.065,-.32+o/2,.05,.05,o,.015,e%2?z:B)}for(const e of[-1,1]){r(t,0,e*.411,.11,1.5,.06,.22,P),r(t,0,e*.399,.223,1.49,.008,.005,S),r(t,e*.713,0,.104,.054,.78,.21,P),r(t,e*.695,0,.21,.007,.77,.006,S);for(const o of[-1,1])r(t,e*.712,o*.41,.226,.047,.047,.007,S,Math.PI/4),r(f,e*.712,o*.41,.231,.016,.016,.009,B)}if(K)for(let e=-3;e<=3;e++)for(let o=-3;o<=3;o++)e*e+o*o<13&&r(t,e*.05,.12+o*.05,.055,.044,.044,.012,o<-1&&e===0?V:o%2?B:z);else{r(a,0,.125,.052,.229,.229,.012,H?V:X?i(9577531,"moon"):i(9813939));for(const e of H?[.06,.13,.15,.17,.19,.21,.235]:[.22,.237])r(h,0,.125,.069,e,e,.05,S);for(let e=0;e<36;e++){const o=e*Math.PI/18;r(t,.254*Math.cos(o),.125+.254*Math.sin(o),.07,e%3?.011:.023,.005,.004,S,o)}H&&r(a,0,.125,.07,.059,.059,.017,z)}for(const e of[-1,1]){const o=e*.324,w=e<0?B:z;if(!K&&!H){const m=i(e<0?10039332:2328228,"bark",e<0?0:1),x=i(e<0?13577541:2869947,"spores",e<0?1:7);for(let g=0;g<8;g++){const v=e*(.646-.042*g),L=.07+.06*Math.sin(.5*g)+.032*g;g<7&&D(v,L,v-.042*e,.07+.06*Math.sin(.5*(g+1))+.032*(g+1),.076,.014,m);const N=g%2?.041:-.034;D(v,L,v+.022*e,L+N,.081,.009,m),r(a,v+.022*e,L+N,.085,.024,.016,.015,x),r(f,v-.013*e,L+N,.088,.032,.011,.015,i(16764638,"cherry"),N*22)}for(let g=0;g<4;g++){const v=e*(.46+.051*g),L=-.194+.056*Math.cos(g*4);D(v,-.32,v,L,.119,.008,i(4284745));for(let N=0;N<5;N++){const q=N*Math.PI*.4;r(a,v+.022*Math.cos(q),L+.022*Math.sin(q),.127,.021,.012,.008,i(g===2?8872430:15348297,"flower",g+e),q)}r(f,v,L,.14,.011,.011,.006,S)}}if(H)for(let m=0;m<3;m++){const x=e*(.45+m*.08),g=.22-.065*m;D(x,g,x,g+.145,.09,.014,S),r(a,x-.024,g,.09,.035,.023,.01,w,.4)}A=1,r(a,o,-.174,.119,.101,.153,.046,w),r(a,o,.011,.133,.099,.095,.042,j),A=-1,r(a,o,-.004,.158,.078,.075,.038,pe);for(const m of[-1,1])r(a,o+.031*m,-.005,.195,.008,.012,.004,j),r(a,o+.046*m,-.022,.191,.013,.006,.004,i(12938341)),r(a,o+.046*m,.049,.175,.058,.026,.023,j,-m*.25);if(r(t,o,-.041,.193,.018,.005,.003,P),A=0,r(t,o,-.315,.12,.228,.023,.146,S),X)for(let m=0;m<3;m++){const x=i([16624693,16744482,16768116][m],"fire",m*.35);r(f,e*(.13+.018*m),-.19+.018*m,.139+m*.008,.024,.064,.012,x,(m-1)*.37)}}const xe=i(11175645,"crystal");for(let e=-2;e<=2;e++)r(f,e*.038,-.239,.18,.029,.079-.009*Math.abs(e),.022,xe,-e*.26);if(X){r(t,0,.135,.099,.014,.479,.017,i(6931964,"beam")),r(a,0,-.076,.134,.064,.094,.041,i(1379865,"egg"));for(let e=-1;e<=1;e++){r(f,e*.024,-.067+.025*e,.176,.007,.013,.006,i(4527205,"egg"));const o=[16504172,8973476,15903194][e+1];r(t,e*.195,.306,.137,.064,.084,.053,i(o,"lantern",16+e*8,.12)),r(t,e*.195,.306,.165,.038,.054,.005,i(o,"lantern",16+e*8,.78));for(const w of[-1,1])r(t,e*.195,.306+w*.046,.137,.078,.01,.061,S);r(t,e*.195,.367,.137,.006,.032,.006,S);for(const w of[-1,1])r(a,w*(.56+.054*e),-.28,.151,.029,.036,.026,i([12954257,13532509,16171866][e+1],"metal",e+1))}r(t,0,-.174,.143,.186,.034,.094,i(3263706,"altar"))}r(t,0,-.346,.124,1.36,.051,.178,P);for(let e=-10;e<=10;e++){const o=X?i([15344692,14637130,12790220][Math.abs(e)%3],"circuit"):e%2?B:z;r(t,e*.06,-.346,.217,.017,.017,.009,o,.785),e<10&&r(t,e*.06+.03,-.346,.217,.035,.004,.005,S)}if(X)for(const e of[-1,1]){r(t,.045*e,-.413,.229,.061,.03,.007,V);for(const o of[-1,1])r(f,.045*e+.013*o,-.413,.237,.009,.006,.004,i(4335906,"sill"),-.36*o)}if(l)for(let e=-10;e<=10;e++){const o=(e+12)%3;A=8*(1+o),r(t,e*.064,.411,.225,.036,.034,.009,i([k[2],k[1],k[3]][o]))}A=1,F("Lacquer stage");for(const e of[-1,1]){const o=e*.324,w=i(k[e<0?2:3],"trim",e<0?.18:.62),m=e<0?he:P;for(let x=0;x<4;x++){const g=-.1-x*.051,v=.113+x*.017;r(t,o,g,.179,v,.052,.038,m),r(t,o,g-.019,.2,v,.009,.01,w)}for(const x of[-1,1])r(t,o+.097*x,-.15,.15,.067,.143,.063,m,x*.34),r(t,o+.114*x,-.197,.188,.074,.013,.012,w,x*.34),D(o,.085,o+.073*x,.16,.17,.012,S),r(f,o+.073*x,.16,.17,.023,.034,.01,w,-x*.44);r(t,o,.086,.17,.172,.022,.025,w),r(f,o,.105,.18,.032,.049,.015,S),r(t,o,-.153,.21,.039,.039,.012,S,.785),F(e<0?"Lead costume":"Companion costume")}for(const e of b)e.dispose();return{group:E,inks:p}}const C=s=>Math.max(0,Math.min(s,1)),ee=s=>s*s,W=s=>.55+.25*Math.sin(s)+.19*Math.sin(2.3*s+.65),me=([s,n,l])=>.299*s+.587*n+.114*l,ce=s=>s.map(ee);function le(s,n,l){const E=me(s);return s.map((t,f)=>(t+.88*l*(E-t))*(1+l*(n[f]-1)))}function je(s,n){return s.Relics_EMISSIVE_BLOOD_MOON_FLOWERS&&s.lanternSkyActive&&Fe(s.LanternSky_day,s.LanternSky_BLOOD_MOON,s.LanternSky_phase)?n:0}function He(s,n,l,E){const{type:t,rgb:f,phase:a=0}=l,{t:h,night:b,sun:y,distance:R,below:G,weighted:T,wet:I=0}=E,[u,p,c]=f;let i=f,d=0;if(s==="SOL"){if(n.Relics_GENERATED_EMISSION){const _=Math.min(1,Math.hypot(u,p,c));if(t==="trim"&&n.Relics_EMISSIVE_ARMOR_TRIMS&&(d=.05+.075*_),t==="crystal"&&(d=.4*_**6),t==="flower"&&n.Relics_EMISSIVE_FLOWERS&&u+p+c<2.9&&(c>p||u>p)){const M=.75+C(W(h*.32+a)-.4);d=.175*_*(.25+C(1-R/4))*M*(1-I)}d=C(d)*n.Relics_EMISSION_STRENGTH}return{c:i,e:d}}if(t==="trim"&&n.Relics_GLOWING_ARMOR_TRIM&&(d=n.Relics_SITUATIONAL_GLOWING_TRIMS?ee(C(1-2.9*a*y)):1),s!=="EP")return{c:i,e:d};switch(t){case"circuit":n.Relics_REDSTONE_IPBR&&u*n.Relics_REDSTONE_IPBR_R>.97*Math.max(3.5*p*n.Relics_REDSTONE_IPBR_G,1.15*c*n.Relics_REDSTONE_IPBR_B)&&(i=ce(f),d=.97*(4.5-2.25*p)*n.Relics_REDSTONE_IPBR_I);break;case"flower":u>.95*Math.max(1.15*c,2.5*p)&&(d=je(n,b));break;case"cherry":n.Relics_PINKER_CHERRY_LEAVES&&c>.5&&u>.85&&(i=[u,.86*p,C(c*1.07)]);break;case"crystal":if(n.Relics_ALTERNATIVE_AMETHYST_STYLE){const _=f.map((O,A)=>1.5*O**1.5*(A===1?.6:1)),M=Math.max(..._);i=_.map(O=>.7*O+.3*M)}d=.3*(u*u+p*p+c*c);break;case"lantern":{const _=f.map(M=>M**n.Relics_FROGLIGHT_SATURATION);i=ce(_),d=1.7*(.3+l.center+(.33*(i[0]+i[1]+i[2]))**a);break}case"metal":n.Relics_GLOWING_RAW_BLOCKS&&(d=[1.5*u**1.5,1.5*u*u+1.3*p+.2,1.5*p][a],i=f.map(_=>_**(a===0?1.5:2)));break;case"altar":n.Relics_EMISSIVE_ENCHANTING_TABLE&&p>=u&&(d=c+.4+.8*(1-p*p));break;case"egg":n.Relics_EMISSIVE_DRAGON_EGG&&(d=1.25+(c>.1?10:0));break;case"bark":n.Relics_GLOWING_NETHER_TREES&&(a===0&&u>2.5*c&&(d=6.5*u*u,i=[u,.5*p,.5*c]),a===1&&(u<.37*c||u+3*p<3.4*c)&&(d=4.5*ee(p+.2*c)+.15));break;case"spores":if(n.Relics_GLOWING_WART){const _=a+.005*h*100,M=4*ee(W(_))*W(.5*_)**3;p>.7?d=2.4*M:u>.6&&(d=16*p*M)}break;case"sill":if(n.Relics_EMISSIVE_SOUL_SAND&&R<3&&Math.abs(G)>1.1&&u>.257&&u<.26&&p<.2&&c<.17){const M=(.4+.6*C(1.7*Math.max(W(h*2),W(h*2+1))))*.5*C(4*(3/T-1));i=le(i,[.1725,.8588,.8824].map(O=>80*O*me(i)),M),d=4*M}break;case"fire":if(n.Relics_PURPLE_END_FIRE){const _=1-C(a+.15-1.1*C(Math.sin(W(h*.4))*a));i=le(i,[1.05,.75,3],_)}d=1.5;break;case"beam":{const _=(u*u+p*p+c*c)*n.Relics_BEACON_BEAM_EMISSION;return i=f.map(M=>1.75*M*M+.05),{c:i,e:_}}}return{c:i,e:d*n.Relics_EMISSION_MULTIPLIER}}const qe={EP:[-1.918,1.25,.2,1,1],SOL:[4.4,2.55,6.98,2,1.35],CU:[-3.07,1.59,6.18,2,.82,89],CR:[3.68,1.62,3.34,-1,.9]};function We([s,n,l,E,t,f=68]){const a=new U(s,n,l),h=Math.PI*E/2,b=(y,R,G)=>new U(y,R,G).multiplyScalar(t).applyAxisAngle(new U(0,1,0),h).add(a);return{center:a,angle:h,s:t,eyes:b(0,-.413,.237),shot:{position:b(.035,.245,.99).toArray(),target:b(0,.047,.105).toArray(),fov:f}}}const ue=Object.fromEntries(Object.entries(qe).map(([s,n])=>[s,We(n)])),Xe=Object.fromEntries(Object.entries(ue).map(([s,n])=>[s,n.shot]));function Ye(s,n,l){const{center:E,angle:t,s:f,eyes:a}=ue[n],h=new Le({roughness:.45,metalness:.24}),b=l?Ue(n,f):null,{inks:y,group:R}=Ve(n,h,l),G=Object.fromEntries(Object.entries(Ne[n]).map(([c,[i]])=>["Relics_"+c,i]));R.position.copy(E),R.rotation.y=t,R.scale.setScalar(f);const T=y.length,I=new fe(new Float32Array(T*8),T,2,Ge,Be);h.customProgramCacheKey=()=>l?"brocade":"relics",h.onBeforeCompile=c=>{c.uniforms.relicInk={value:I},c.vertexShader=`attribute float ink; varying float swatch;
`+c.vertexShader.replace("#include <begin_vertex>",`#include <begin_vertex>
 swatch=ink;`),c.fragmentShader=`uniform sampler2D relicInk; varying float swatch;
`+c.fragmentShader.replace("#include <color_fragment>",`#include <color_fragment>
        int pigment=int(swatch+.5);
        diffuseColor.rgb*=texelFetch(relicInk,ivec2(pigment,0),0).rgb;`).replace("#include <emissivemap_fragment>",`#include <emissivemap_fragment>
        totalEmissiveRadiance+=texelFetch(relicInk,ivec2(pigment,1),0).rgb;`),b==null||b.compile(c)},s.add(R);const u=new de;function p(c,i,d,_){b==null||b.update(c),c.relicsActive||(c=G);const{night:M,elevation:O}=Ce(d.profile,d.current.minute),A=Math.max(0,Math.min(1,.5+8*Math.sin(O*Math.PI/180))),F=i.position,r=2*(F.y-a.y),D={night:M,sun:A,t:_,below:r,distance:2*F.distanceTo(E),weighted:Math.hypot(3*(F.x-a.x),r,3*(F.z-a.z))},k={...D,distance:2*F.distanceTo(a)};R.children[1].visible=!c.Relics_HIDE_ARMOR,R.children[2].visible=c.Relics_HIDE_ARMOR!==2;const P=I.image.data;for(let S=0;S<T;S++){const B=y[S],{c:z,e:V}=He(n,c,B,B.type==="sill"?k:D);u.setRGB(...z).convertSRGBToLinear().toArray(P,4*S);const j=B.type==="moon"?.22+.6*M:.085+.065*M;u.multiplyScalar(j+.69*V).toArray(P,4*(T+S))}I.needsUpdate=!0}return{woven:l,update:p,dispose(){b==null||b.dispose(),R.removeFromParent();for(const c of R.children)c.geometry.dispose();I.dispose(),h.dispose()}}}function ut(s,n){let l;function E(){l==null||l.dispose(),l=null}return{shot:Xe[n],dispose:E,prepare(t,f,a,h){const b=!!(t!=null&&t.brocadeActive)&&n!=="SOL";if(!(t!=null&&t.enabled)||!(t.relicsActive||b))return E();l&&l.woven!==b&&E(),l??(l=Ye(s,n,b)),l.update(t,f,a,h)}}}export{Xe as theatreViews,ut as wallTheatre};
