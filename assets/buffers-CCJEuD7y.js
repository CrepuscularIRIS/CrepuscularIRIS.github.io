import{au as O,V as B,aJ as G,w as A,D as J,H as K,as as X,a$ as I,at as $}from"./index-B_hssQgy.js";import{a as Q}from"./offshoreWeather-BJZPjkj0.js";import"./WorldCanvas-CwpRuNoz.js";import"./react-three-fiber.esm-C_nJ8DlZ.js";import"./sceneHours-BmMCDglZ.js";import"./planarWaterReflection-n_MV9PSs.js";import"./tick-dn0V0QhS.js";import"./build-CUt4PMZT.js";import"./kit-Ccdp4Xf3.js";import"./RoundedBoxGeometry-CSm63Oyg.js";import"./texlocal-BlSjU3XT.js";import"./tablePlan-CntqvbXO.js";import"./mats-Dmom_CsZ.js";import"./pbr-CQEwblQd.js";import"./negative-DMrWZThI.js";import"./filmGrade-BDy70Puo.js";import"./surfaces-Dw-a4Hfm.js";import"./decals-DIE3yRkz.js";import"./sound-9-9IkfcM.js";const U=`
varying vec2 uvChart;
void main(){
  uvChart=uv;
  gl_Position=vec4(position.xy,0.,1.);
}
`,Y=`
float surveyMetres(vec3 view,bool sky,bool axial,float whitePoint){
  float metres=axial?-view.z:length(view);
  return sky?1.:clamp(metres/whitePoint,0.,1.);
}
`,Z=Y+`
#include <packing>
varying vec2 uvChart;
uniform sampler2D beauty,normalDepth,layer,lookup,sunDepth;
uniform vec3 sea,mistColour,uFogColor,uCamPos,keyColour;
uniform mat3 uCamRot;
uniform mat4 sunMatrix;
uniform vec4 uProj,uFogP;
uniform float uFogMax,uFogOn,share,whitePoint,lut,axial;
uniform int channel;

float mist(vec3 ray){
  float d=length(ray);
  float slope=max(.0001,uFogP.y);
  float height=slope*ray.y;
  float rho=exp(-slope*(uCamPos.y-uFogP.z));
  float path=abs(height)<.0001?d:d*(1.-exp(-height))/height;
  float extinction=uFogP.x*rho*path*smoothstep(0.,1.,1.-uFogP.w/max(d,.001));
  return uFogOn*min(uFogMax,1.-exp(-extinction));
}
float filtered(vec3 p){
  if(any(greaterThan(abs(p-.5),vec3(.5))))return 1.;
  vec2 texel=1./vec2(textureSize(sunDepth,0));
  float sum=0.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    float depth=unpackRGBAToDepth(texture2D(sunDepth,p.xy+vec2(i,j)*texel));
    sum+=step(p.z-.00024,depth);
  }
  return sum/9.;
}
float occlusion(vec2 uv,float z,vec3 n){
  vec2 texel=1./vec2(textureSize(normalDepth,0));
  float blocked=0.;
  for(int i=0;i<12;i++){
    float a=float(i)*2.4;
    vec2 q=vec2(cos(a),sin(a))*float(i+1)*texel;
    float d=texture2D(normalDepth,uv+q).a;
    if(d<.00001)continue;
    float dz=z-1./d;
    vec3 delta=vec3(q*2.*z/uProj.xy,dz);
    blocked+=max(0.,dot(normalize(delta),n)-.06)*(1.-smoothstep(.03,1.,length(delta)));
  }
  return 1.-blocked/12.;
}
vec3 chartValue(vec2 uv){
  if(lut>.5&&all(lessThan(gl_FragCoord.xy,vec2(textureSize(lookup,0))))){
    vec3 value=texelFetch(lookup,ivec2(gl_FragCoord.xy),0).rgb/30.;
    if(any(greaterThan(value,vec3(0.))))return value;
  }
  vec4 nd=texture2D(normalDepth,uv);
  bool empty=nd.a<.000001;
  float z=1./max(nd.a,.000001);
  vec3 view=vec3((uv*2.-1.+uProj.zw)/uProj.xy,-1.)*z;
  vec3 worldRay=uCamRot*view;
  vec3 n=nd.xyz*2.-1.;
  vec4 probe=texture2D(layer,uv);
  if(channel==0)discard;
  if(channel==1||channel==8){
    if(channel==1&&uv.x<.5)return vec3(unpackRGBAToDepth(texture2D(sunDepth,uv*vec2(2.,1.))));
    vec4 p=sunMatrix*vec4(uCamPos+worldRay,1.);
    float shadow=filtered(p.xyz/p.w);
    return vec3(channel==8?exp(-10.*(1.-shadow)):.035+.965*shadow);
  }
  if(channel==2)return empty?vec3(.015):n*.5+.5;
  if(channel>=3&&channel<=5){
    vec3 light=probe.rgb*(channel==3?6.:channel==5?2.:1.);
    return light/(1.+light);
  }
  if(channel==6)return empty?vec3(0.):.5+.5*view/(abs(view)+vec3(4.));
  if(channel==7){
    if(uv.x>=.47)discard;
    return probe.rgb;
  }
  if(channel==9)return texture2D(beauty,uv).rgb;
  if(channel==30)return vec3(surveyMetres(view,empty,axial>.5,whitePoint));
  if(channel==31){
    vec2 p=gl_FragCoord.xy/vec2(512.,256.);
    if(max(p.x,p.y)>=1.)discard;
    vec2 bar=texture2D(layer,vec2(p.x,.5)).rg;
    return bar.g>.5?vec3(.9,.008,.012):vec3(step(bar.r,p.y));
  }
  if(channel==32){
    vec2 p=gl_FragCoord.xy/vec2(textureSize(layer,0));
    if(max(p.x,p.y)>=1.)discard;
    return texture2D(layer,p).rgb;
  }
  if(channel==10||channel==11){
    vec3 limit=texture2D(beauty,uv).rgb;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
      vec3 tap=texture2D(beauty,uv+vec2(i,j)/vec2(textureSize(beauty,0))).rgb;
      limit=channel==10?min(tap,limit):max(tap,limit);
    }
    return limit;
  }
  if(channel==12||channel==16){
    float fog=empty?0.:mist(worldRay);
    // Sea haze belongs to the surface material even with height fog off.
    float haze=0.;
    if(sea.z>sea.y&&worldRay.y<0.){
      float distanceToSea=(sea.x-uCamPos.y)/normalize(worldRay).y;
      if(distanceToSea<=length(worldRay)+.03*z)
        haze=smoothstep(sea.y,sea.z,distanceToSea);
    }
    return channel==12?vec3(fog+(1.-fog)*haze):fog*uFogColor+(1.-fog)*haze*mistColour;
  }
  if(channel==15||channel==23){
    float ao=empty?1.:occlusion(uv,z,n);
    return channel==15?vec3(ao):vec3(ao,empty?1.:z/(z+10.),0.);
  }
  if(channel==24)return vec3(empty?1.:length(view)/(length(view)+16.));
  if(channel==25||channel==26||channel==27){
    float d=channel==26?nd.a:probe.a;
    return vec3(1./(1.+d*8.));
  }
  if(channel==28||channel==29)return vec3(probe.r);
  if(channel==34)return probe.rgb*keyColour;
  return probe.rgb;
}
void main(){
  if(uvChart.x>share)discard;
  gl_FragColor=vec4(chartValue(uvChart),1.);
  #include <colorspace_fragment>
}
`,ee=`
uniform sampler2D beauty;
void main(){
  float bin=floor(gl_FragCoord.x);
  float count=0.,below=0.;
  for(int y=0;y<18;y++)for(int x=0;x<32;x++){
    vec3 rgb=textureLod(beauty,(vec2(x,y)+.5)/vec2(32.,18.),0.).rgb;
    float logL=log2(max(.00001,dot(rgb,vec3(.2126,.7152,.0722))));
    float id=clamp(floor((logL+12.)*2.),0.,31.);
    below+=float(id<bin);
    count+=float(id==bin);
  }
  gl_FragColor=vec4(count/576.,float(below<=288.&&below+count>288.),0.,1.);
}
`,te=`
uniform sampler2D beauty;
varying vec2 uvChart;
void main(){gl_FragColor=texture2D(beauty,uvChart);}
`;function ae(e){const t=e.fragmentShader,a=t.includes("vec4 phDecks("),r=t.replace("varying vec3 vDir;","vec3 vDir;").replace(/void main\(\s*\)/,"void ordinaryDome()").replace(/\bcameraPosition\b/g,"chartEye"),c=a?`
    if(atlasMode==17){
      float cover=phMode.x>.5?phMaskAt((uvChart-.5)*10000.,.5,0.):phCover((uvChart-.5)*100.);
      gl_FragColor=vec4(vec3(cover),1.);return;
    }
    vec4 cloud=phDecks(d,normalize(bcLight()));
  `:"vec4 cloud=layeredClouds(d);",d=`
    uniform vec3 chartEye;
    `+r+`
    varying vec2 uvChart;
    uniform int atlasMode;
    uniform vec3 cloudRange;
    uniform sampler2D oldCloud;
    void main(){
      vec2 p=uvChart;
      float scale=1.;
      if(atlasMode==0){scale=30.;p.x=fract(2.*p.x);}
      float azimuth=(p.x-.5)*6.283185307;
      float pitch=(atlasMode==0&&uvChart.x<.5?p.y-.5:p.y*.5)*3.14159265;
      vec3 d=vec3(cos(azimuth)*cos(pitch),sin(pitch),sin(azimuth)*cos(pitch));
      if(atlasMode==13||(atlasMode==0&&uvChart.x<.5)){
        gl_FragColor=vec4(scale*skyColor(d)*uExposure,1.);
        return;
      }
      `+c+`
      float range=cloudRange.x/max(.01,d.y);
      float fill=dot(cloud.rgb,vec3(.2126,.7152,.0722))*cloud.a;
      gl_FragColor=vec4(cloud.rgb*cloud.a*scale,cloud.a);
      if(atlasMode==17)gl_FragColor=vec4(vec3(cloud.a),1.);
      if(atlasMode==19)gl_FragColor=vec4(range/(range+5.)*cloud.a,fill,0.,1.);
      if(atlasMode==21){
        vec4 prior=texture2D(oldCloud,uvChart);
        float age=cloudRange.y>.5&&abs(cloud.a-prior.a)<.03?min(1.,prior.r+1./32.):0.;
        gl_FragColor=vec4(age,range/(range+5.)*cloud.a,fill,cloud.a);
      }
    }
  `;return new O({vertexShader:U,fragmentShader:d,defines:{...e.defines},depthTest:!1,depthWrite:!1,uniforms:{...e.uniforms,chartEye:{value:new B},atlasMode:{value:0},cloudRange:{value:new B},oldCloud:{value:null}}})}function re(e,t,a){const r=Q("luxury-house-1",e,t,a);return[["Temperature",r.t],["Humidity",r.humid],["Wind",r.wind],["Climate temp.",r.localTemp],["Climate humidity",r.localHumidity],["Tower blend",e.Squall_CLOUDS_CUMULUS_CONGESTUS?r.blend:0],["Sheet blend",r.sheet],["Cumulus low",r.a],["Cumulus high",r.b],["Middle cover",e.midCover],["Cirrus",e.iceVeil?e.veilCoverage:0],["Cirrocumulus",e.iceVeil?e.tuftCoverage:0]]}function oe(){const e=document.createElement("canvas");e.width=328,e.height=362;const t=e.getContext("2d"),a=new G(e);let r;return{texture:a,update(c,d,n){const o=re(c,d,n).map(([u,s])=>[u,s.toFixed(3)]),p=JSON.stringify([c.squallActive,c.cloudActive,o]);p!==r&&(r=p,t.fillStyle="#030609",t.fillRect(0,0,e.width,e.height),t.textAlign="left",t.fillStyle="#f69b58",t.font="bold 16px monospace",t.fillText(c.squallActive&&c.cloudActive?"OFFSHORE   /   LIVE":"OFFSHORE   /   PREVIEW",18,30),t.font="17px monospace",o.forEach(([u,s],v)=>{t.textAlign="left",t.fillStyle="#97bbd5",t.fillText(u,18,63+v*25),t.textAlign="right",t.fillStyle="#dfecec",t.fillText(s,308,63+v*25)}),a.needsUpdate=!0)}}}function le(e,t){const a=e.clone();return a.defines={...e.defines},a.customProgramCacheKey=()=>e.customProgramCacheKey()+"-surface-"+t,a.onBeforeCompile=function(r,c){e.onBeforeCompile.call(this,r,c);const d=r.fragmentShader.includes("ReflectedLight reflectedLight"),n=r.fragmentShader.includes("vec3 totalSpecular"),o=t===3?n?"totalSpecular":"vec3(0.)":d?t===4?"reflectedLight.indirectDiffuse":"reflectedLight.directDiffuse":"vec3(0.)";r.fragmentShader=r.fragmentShader.replace("#include <opaque_fragment>","outgoingLight="+o+`;
#include <opaque_fragment>`)},a}function ne(){return new O({side:J,vertexShader:`
      varying float zFront;
      void main(){
        vec4 p=vec4(position,1.);
        #ifdef USE_INSTANCING
          p=instanceMatrix*p;
        #endif
        p=modelViewMatrix*p;
        zFront=-p.z;
        gl_Position=projectionMatrix*p;
      }
    `,fragmentShader:`
      varying float zFront;
      void main(){
        gl_FragColor=vec4(vec3(gl_FragCoord.z),1./max(.0001,zFront));
      }
    `})}function ie(e){const t=new Map,a=ne(),r=e===28||e===29||e>=33,c=e>=3&&e<=5,d=e!==7;return{dispose(){a.dispose();for(const n of t.values())n.dispose()},draw(n,o,p,u,s){const v=[],b=[],f=o.background,_=o.overrideMaterial,S=n.getClearAlpha(),z=n.getClearColor(new A),m=n.getRenderTarget(),x=n.shadowMap.enabled;try{n.shadowMap.enabled=c&&x,o.background=null;const y=e===28||e===29||e===33?16777215:0;n.setClearColor(y,0),[25,27,28,29].includes(e)&&(o.overrideMaterial=a),o.traverseVisible(l=>{if(!l.isMesh&&!l.isLine&&!l.isSprite&&!l.isPoints)return;const i=l.material,D=l.name==="water",g=(i==null?void 0:i.transparent)||(i==null?void 0:i.transmission)>0;if(l.name==="skyDome"&&e!==7||D&&!d||(e===22||e===33)&&!g&&!D||e===27&&(l.isSprite||l.isPoints||l.isLine||l.isSkinnedMesh||g)||e===29&&(!l.castShadow||g)||e===28&&!l.castShadow&&!g||e===34&&!l.castShadow||c&&!(i!=null&&i.isMeshStandardMaterial)&&!(i!=null&&i.isMeshLambertMaterial)&&!(i!=null&&i.isMeshPhongMaterial)){b.push(l);return}c&&(t.has(i)||t.set(i,le(i,e)),v.push([l,i]),l.material=t.get(i))});for(const l of b)l.visible=!1;n.setRenderTarget(s),n.clear(),n.render(o,r&&u?u.shadow.camera:p)}finally{for(const y of b)y.visible=!0;for(const[y,l]of v)y.material=l;o.background=f,o.overrideMaterial=_,n.shadowMap.enabled=x,n.setClearColor(z,S),n.setRenderTarget(m)}}}}function ue(e){return e==="BL"?{position:[6.4,1.6,1.6],target:[6.6,.82,-8],fov:71}:{position:[-.4,1.6,8],target:[1.9,1,-3],fov:71}}function ce(e,t){if(!t.enabled||!t.buffersActive||!t.Buffers_share)return-1;if(e==="PH"&&t.Buffers_DISTANCE_VIEW)return 30;const a=t.Buffers_DEBUG_VIEW;if(!a)return t.Buffers_display_LUT?0:-1;if(e==="BL")return a;if(a===2)return 31;if(a===3)return 32;const r=t.Buffers_DEBUG_SAMPLER;return(r<20?10:13)+r}function j(e,t){return new O({vertexShader:U,fragmentShader:e,uniforms:t,depthWrite:!1,depthTest:!1})}function L(e,t,a=!1){return new X(e,t,{type:$,depthBuffer:a,minFilter:I,magFilter:I})}function se(e,t,a,r){var D;const c=t.materials().comp.uniforms,d=[13,17,18,19,20,21].includes(a),n=[14,20,21].includes(a),o=(D=e.getObjectByName("skyDome"))==null?void 0:D.material,p=(r||d)&&o?ae(o):null,u=a===32?oe():null,s=[3,4,5,7,22,25,27,28,29,33,34].includes(a)?ie(a):null,v=a===28||a===29||a===33||a===34,b={channel:a,layer:null,lookup:null,beauty:null,normalDepth:null,sunDepth:null,sunMatrix:new K,keyColour:new A,sea:new B,mistColour:new A,share:1,whitePoint:16,axial:0,lut:+r},f=Object.fromEntries(Object.entries(b).map(([g,M])=>[g,{value:M}]));for(const g of["uCamPos","uCamRot","uProj","uFogColor","uFogP","uFogMax","uFogOn"])f[g]=c[g];const _=j(Z,f),S=a===31?j(ee,{beauty:f.beauty}):a===14?j(te,{beauty:f.beauty}):null,z=d?a===13?[192,108]:a===17?[256,256]:[384,192]:a===31?[32,1]:v?[512,512]:[1,1];let m=s||d||S?L(...z,!!s):null,x=n?L(...z):null;const y=r?L(514,257):null;let l=!1,i;return{source:o,skyCode:o==null?void 0:o.fragmentShader,dispose(){for(const g of[_,S,p,y,u==null?void 0:u.texture,s,m,x])g==null||g.dispose()},draw(g,M,W,C,T){var N,V;const k=t.r,P=(h,w)=>W.call(t,h,w),{width:E,height:R,texture:q}=t.rtColor;if(m&&!d&&a!==31&&!v&&(E!==m.width||R!==m.height)&&(m.setSize(E,R),x==null||x.setSize(E,R),l=!1),T!==i&&(l=!1,i=T),f.beauty.value=a===9?t.rtComp.texture:q,f.normalDepth.value=t.rtND.texture,f.whitePoint.value=C.Buffers_DISTANCE_VIEW_MAX_DISTANCE??16,f.axial.value=C.Buffers_DISTANCE_VIEW_METHOD??0,f.share.value=C.Buffers_share,a===12||a===16){const h=e.getObjectByName("water"),w=h==null?void 0:h.material.uniforms;w!=null&&w.uFogNear&&(f.sea.value.set(h.matrixWorld.elements[13],w.uFogNear.value,w.uFogFar.value),f.mistColour.value.copy(w.uFog.value))}let F;if(e.traverseVisible(h=>{h.isDirectionalLight&&h.castShadow&&h.shadow.map&&(F=h)}),F&&(f.sunDepth.value=F.shadow.map.texture,f.sunMatrix.value.copy(F.shadow.matrix),f.keyColour.value.copy(F.color)),p){const h=p.uniforms;h.chartEye.value.setFromMatrixPosition(M.matrixWorld),h.atlasMode.value=r?0:a,h.cloudRange.value.set((C.low?C.lowFloor:C.mid?C.midFloor:C.iceFloor)*.001||1,+l,0),h.oldCloud.value=(x==null?void 0:x.texture)??null,P(p,r?y:m),f.lookup.value=(y==null?void 0:y.texture)??null}u&&u.update(C,((N=o==null?void 0:o.uniforms.uDeckClock)==null?void 0:N.value)??0,T),S&&P(S,m),s==null||s.draw(k,e,M,F,m),f.layer.value=(u==null?void 0:u.texture)??((V=l&&a!==21?x:m)==null?void 0:V.texture)??null,P(g,null);const H=k.autoClear;try{k.autoClear=!1,P(_,null)}finally{k.autoClear=H}if(n){const h=x;x=m,m=h,l=!0}}}}function Pe(e,t,a){let r,c=-1,d=!1,n;function o(){r==null||r.dispose(),c=-1,r=null}return{dispose:o,shot:ue(a),get active(){return!!r},configure(p){var b;const u=ce(a,p);if(u<0)return o();const s=!!p.Buffers_display_LUT,v=(b=e.getObjectByName("skyDome"))==null?void 0:b.material;(c!==u||s!==d||v!==(r==null?void 0:r.source)||(v==null?void 0:v.fragmentShader)!==(r==null?void 0:r.skyCode))&&(o(),c=u,d=s,r=se(e,t,u,s)),n=p},draw(p,u,s,v){r.draw(p,u,s,n,v)}}}export{ue as buffersView,ce as channelOf,Pe as renderBuffers};
