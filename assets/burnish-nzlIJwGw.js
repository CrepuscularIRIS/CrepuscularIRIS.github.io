import{V as p,a6 as z,a8 as h,a7 as R,a1 as L,a2 as M,a3 as q}from"./index-KLsOy6sE.js";import{l as T}from"./sceneHours-BmMCDglZ.js";const N=`
float coatWeight(float f0,float rough,float facing,bool scatter){
  float f=mix(f0,1.,pow(1.-clamp(facing,0.,1.),5.));
  float polish=1.-rough;
  return scatter?f:f*polish*polish*polish;
}
bool wetStone(float f0,float rough,float limit){
  return limit==1.||f0*(1.-rough*limit)>.01;
}
float traceCount(float budget,float weight,bool dynamicSteps){
  return dynamicSteps?mix(budget,6.,weight):budget;
}
bool glazed(float f0,float shine,float weight,bool force){
  return weight>.001&&(force||13.*f0*shine*shine/(12.*f0+1.)>.05);
}`,I=`
uniform sampler2D sceneColor,depthMap;
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy);
  gl_FragColor=vec4(texelFetch(sceneColor,p,0).rgb,texelFetch(depthMap,p,0).a);
}`,j=N+`
uniform sampler2D sceneColor,depthMap,lastColor;
uniform mat4 world,previous;
uniform vec4 lens,modes,detail;
uniform vec3 topSky,horizon,sun,beam;
uniform bool reuseFrame;
float tileSeed(vec2 p){
  vec3 q=fract(p.xyx*vec3(.123,.135,.16));
  return fract(dot(q,q.yzx+19.3)*21.17);
}
float stoneField(vec2 p){
  vec2 f=smoothstep(vec2(0.),vec2(1.),fract(p)),q=floor(p);
  return mix(mix(tileSeed(q),tileSeed(q+vec2(1,0)),f.x),
             mix(tileSeed(q+vec2(0,1)),tileSeed(q+1.),f.x),f.y);
}
vec2 projectFloor(vec3 p){
  return .5+.5*(lens.xy*p.xy/(-p.z)-lens.zw);
}
float border(vec2 uv){return max(abs(uv.x-.5),abs(uv.y-.5));}
vec3 incident(vec2 uv,vec3 hit,float radius){
  vec2 pixel=radius/vec2(textureSize(sceneColor,0));
  vec3 now=textureLod(sceneColor,uv,0.).rgb;
  if(radius>.25){
    vec3 total=now*2.;
    for(int i=0;i<10;i++){
      float a=float(i)*2.39996;
      vec2 disk=vec2(cos(a),sin(a))*sqrt((float(i)+.5)*.1);
      total+=textureLod(sceneColor,uv+disk*pixel,0.).rgb;
    }
    now=total/12.;
  }
  if(reuseFrame){
    vec4 projected=previous*world*vec4(hit,1.);
    vec2 old=.5+.5*projected.xy/projected.w;
    if(projected.w>.05&&border(old)<.496){
      vec4 history=textureLod(lastColor,old,0.);
      float agreement=1.-smoothstep(.01,.042,abs(history.w*projected.w-1.));
      float motion=smoothstep(.0001,.002,length(uv-old));
      now=mix(now,history.rgb,agreement*motion/(1.+.32*radius));
    }
  }
  return now;
}
vec4 floorRay(vec3 start,vec3 direction,float steps,float rough){
  // Perspective-correct probe with a bounded binary search at each crossing.
  float endDist=direction.z>0.?min(45.,(-start.z-.04)/direction.z):45.;
  if(endDist<=.03)return vec4(0.);
  float low=0.;
  for(int i=1;i<=100;i++){
    if(float(i)>steps)break;
    float u=float(i)/steps;
    float travel=mix(.055,endDist,u*u);
    vec3 pos=start+direction*travel;
    vec2 uv=projectFloor(pos);
    if(border(uv)>=.5)break;
    float z=1./max(textureLod(depthMap,uv,0.).a,1e-6);
    float gap=-pos.z-z;
    if(gap>=0.&&gap<travel-low+.025){
      float hi=travel;
      for(int j=0;j<5;j++){
        float mid=(hi+low)*.5;
        vec3 p=start+direction*mid;
        if(-p.z*textureLod(depthMap,projectFloor(p),0.).a>1.)hi=mid;
        else low=mid;
      }
      vec3 hit=start+direction*hi;
      vec2 xy=projectFloor(hit);
      float err=abs(hit.z+1./max(textureLod(depthMap,xy,0.).a,1e-6));
      float confidence=(1.-smoothstep(.04,.26,err))*(1.-smoothstep(.4,.5,border(xy)));
      float radius=min(15.,float(textureSize(sceneColor,0).y)*.064*rough*hi/max(.15,-hit.z));
      return vec4(incident(xy,hit,radius),confidence);
    }
    low=travel;
  }
  return vec4(0.);
}
// Visible GGX normals in the local x,z tangent plane. Stable spatial samples.
vec3 microfacet(vec3 eye,float rough,vec2 pick){
  vec3 v=normalize(vec3(rough*eye.xz,eye.y));
  vec3 x=v.z>.9999?vec3(1,0,0):normalize(vec3(-v.y,v.x,0.));
  vec3 y=cross(v,x);
  float a=6.2831853*pick.y;
  vec2 p=sqrt(pick.x)*vec2(cos(a),sin(a));
  p.y=mix(sqrt(max(0.,1.-p.x*p.x)),p.y,.5+.5*v.z);
  vec3 h=x*p.x+y*p.y+v*sqrt(max(0.,1.-dot(p,p)));
  return normalize(vec3(h.x*rough,max(.001,h.z),h.y*rough));
}
float highlight(vec3 v,float rough,float f0){
  vec3 h=normalize(v+sun);
  float a=max(.005,rough*rough);
  float d=1.+(a-1.)*h.y*h.y;
  float f=coatWeight(f0,0.,dot(h,v),true);
  float denom=sun.y*sqrt(v.y*v.y*(1.-a)+a)+v.y*sqrt(sun.y*sun.y*(1.-a)+a);
  return min(3.,.159155*a*f*sun.y/(d*d*max(.002,denom)));
}
void main(){
  ivec2 px=ivec2(gl_FragCoord.xy);
  vec4 src=texelFetch(sceneColor,px,0);
  gl_FragColor=src;
  float inv=texelFetch(depthMap,px,0).a;
  if(inv<.025)return;
  vec2 uv=gl_FragCoord.xy/vec2(textureSize(sceneColor,0));
  vec3 ray=vec3((uv*2.-1.+lens.zw)/lens.xy,-1.);
  vec3 dir=mat3(world)*ray;
  if(dir.y>=-.001)return;
  vec3 pos=world[3].xyz+dir/inv;
  if(abs(pos.y)>.006)return;
  vec3 v=-normalize(dir);
  vec3 start=ray/inv+transpose(mat3(world))*vec3(0.,.032,0.);
  vec2 p=world[3].xz-dir.xz*world[3].y/dir.y;
#ifdef SHRINE_COAT
  if(modes.x<.5||p.x< -13.||p.x>11.||p.y< -13.||p.y>7.)return;
  // Wet and porous patches modulate the existing relief without changing it.
  float stone=stoneField((p+13.)/.75);
  float film=smoothstep(-.85,1.3,sin(dot(p,vec2(1.16,3.11)))+.69*cos(p.x*4.-sin(p.y*4.9))+stone*.55);
  float rough=mix(.69-.19*stone,.044,film);
  float f0=mix(.032,.073,film);
  vec3 result=src.rgb;
  if(wetStone(f0,rough,detail.y)&&(modes.z>.5||detail.z>.5)){
    bool scatter=detail.x>.5;
    vec2 pick=vec2(tileSeed(floor(p*127.)),tileSeed(floor(p.yx*133.)));
    vec3 sum=vec3(0.);
    int count=scatter?4:1;
    for(int sampleIndex=0;sampleIndex<count;sampleIndex++){
      result=src.rgb;
      pick=fract(pick+vec2(.25,.618034));
      vec3 n=scatter?microfacet(v,rough,pick):vec3(0.,1.,0.);
      vec3 bounce=reflect(-v,n);
      float weight=coatWeight(f0,rough,dot(n,v),scatter);
      float steps=traceCount(modes.w,weight,detail.w>.5);
      if(bounce.y>0.){
        if(detail.z>.5)result=mix(result,mix(horizon,topSky,smoothstep(.02,.88,bounce.y)),weight);
        if(modes.z>.5){
          vec4 seen=floorRay(start,transpose(mat3(world))*bounce,steps,rough);
          result=mix(result,mix(src.rgb,seen.rgb,weight),seen.a);
        }
      }
      sum+=result;
    }
    result=sum/float(count);
  }
  gl_FragColor.rgb=result+beam*modes.y*highlight(v,rough,f0);
#else
  if(p.x< -5.3||p.x>3.7||p.y< -10.||p.y>4.6)return;
  vec2 tile=(p-vec2(-5.3,4.6))*vec2(1.,-1.)/.6;
  vec2 edge=abs(fract(tile)-.5);
  float seam=max(edge.x,edge.y);
  if(seam>.491)return;
  // Narrow translucent resin set inside the tile edge, separate from ceramic.
  bool glass=seam>.445;
  if(glass?modes.y<.5:modes.z<.5)return;
  float f0=glass?.055:.042;
  float gloss=glass?1.:mix(.47,.98,tileSeed(floor(tile)));
  float shine=gloss*gloss;
  float weight=shine*coatWeight(f0,0.,v.y,true);
  if(!glass&&!glazed(f0,shine,weight,modes.x>.5))return;
  float rough=modes.w>.5?1.-shine:0.;
  vec3 bounce=vec3(-v.x,v.y,-v.z);
  vec4 neon=floorRay(start,transpose(mat3(world))*bounce,30.,rough);
  gl_FragColor.rgb=mix(src.rgb,neon.rgb,weight*neon.a);
#endif
}`;function k(l){return l==="BL"?{position:[1.2,.75,-3.8],target:[.25,0,-6.8],fov:52}:{position:[-1.72,.84,3.54],target:[-1.24,.44,-2.7],fov:63}}function O(l,r,o){const i=e=>Number(r["Burnish_"+e]);return l==="BL"?{modes:["Specular_Reflections","Sun_specular_Strength","Screen_Space_Reflections","reflection_quality"].map(i),detail:["Rough_reflections","Roughness_Threshold","Sky_reflection","Dynamic_SSR_quality"].map(i),remember:!o&&r.Burnish_Specular_Reflections&&r.Burnish_Screen_Space_Reflections}:{modes:["FORCE_REFLECTION","REFLECTION_TRANSLUCENT","REFLECTION_SPECULAR","REFLECTION_ROUGH"].map(i),detail:[0,0,0,0],remember:!o&&r.Burnish_REFLECTION_PREVIOUS&&(r.Burnish_REFLECTION_SPECULAR||r.Burnish_REFLECTION_TRANSLUCENT)}}function B(l,r){const o=()=>new L(1,1,{depthBuffer:!1,type:M}),i=o(),e={sceneColor:{value:null},depthMap:{value:l.rtND.texture},lastColor:{value:null},reuseFrame:{value:!1},previous:{value:new R},world:{value:new R},lens:{value:new h},modes:{value:new h},detail:{value:new h},topSky:{value:new z},horizon:{value:new z},sun:{value:new p},beam:{value:new p}},n=u=>new q({defines:r==="BL"?{SHRINE_COAT:1}:{},uniforms:e,depthTest:!1,depthWrite:!1,toneMapped:!1,vertexShader:"void main(){gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:u}),g=n(j),x=new z,v=new p,S=new p;let a,c,C,y=!1;function _(){y=!1,a==null||a.dispose(),c==null||c.dispose(),a=c=null,e.lastColor.value=null}function E(u,s,w){const{modes:f,detail:d,remember:m}=O(r,u,w),t=T(s.profile,s.current.minute);if((!e.modes.value.equals(new h(...f))||!e.detail.value.equals(new h(...d))||Math.abs(t.minute-C)>1)&&(y=!1),C=t.minute,e.modes.value.fromArray(f),e.detail.value.fromArray(d),m?(a??(a=o()),c??(c=n(I))):a&&_(),r==="BL"){e.topSky.value.set(t.a.top).lerp(x.set(t.b.top),t.t),e.horizon.value.set(t.a.horizon).lerp(x.set(t.b.horizon),t.t);const b=Math.max(.035,Math.sin(t.elevation*Math.PI/180));e.sun.value.set(.85*Math.sin((t.minute-720)*.004),b,-.85).normalize(),e.beam.value.set(1+t.warm,.91,.78-.25*t.warm).multiplyScalar(.48*(1-t.night))}}return{update:E,paint(u,s,w){const{width:f,height:d}=u.image;i.setSize(f,d);const m=s.matrixWorld,t=s.projectionMatrix.elements;e.lens.value.set(t[0],t[5],t[8],t[9]),e.world.value.copy(m),e.sceneColor.value=u;const b=new p().setFromMatrixPosition(m),F=new p().setFromMatrixColumn(m,2);return e.reuseFrame.value=y&&a.width===f&&a.height===d&&b.distanceToSquared(v)<1.44&&F.dot(S)>.96,e.lastColor.value=e.reuseFrame.value?a.texture:null,w.call(l,g,i),a&&(a.setSize(f,d),w.call(l,c,a),e.previous.value.multiplyMatrices(s.projectionMatrix,s.matrixWorldInverse),v.copy(b),S.copy(F),y=!0),i.texture},dispose(){_(),i.dispose(),g.dispose()}}}function D(l,r){let o;function i(){o==null||o.dispose(),o=null}return{shot:k(r),dispose:i,get active(){return!!o},begin(e,...n){if(!e.enabled||!e.burnishActive||!l.params.enabled)return i();o??(o=B(l,r)),o.update(e,...n)},finish(e,n,g,x){const v=e.tComp.value;try{return e.tComp.value=o.paint(v,n,g),x()}finally{e.tComp.value=v}}}}export{O as finishSettings,D as floorReflections,k as floorView};
