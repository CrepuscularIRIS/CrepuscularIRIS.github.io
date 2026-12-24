import{a8 as L,a5 as R,a7 as E,V as N,a3 as H,bY as O,a1 as j,a2 as U}from"./index-CVQZXZsH.js";const D=`
uniform sampler2D sourceFrame, depthFrame;
uniform vec2 outputSize;
uniform float travel;
layout(location=0) out vec4 result;
vec3 resolveFetch(vec2 uv){return max(textureLod(sourceFrame,uv,0.).rgb,vec3(0.));}
float brightness(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
float gray(vec2 uv){
  float y=brightness(resolveFetch(uv));
  #ifdef PH
    return sqrt(y);
  #else
    return y;
  #endif
}
`,V=D+`
uniform vec4 edgeStyle;
uniform float interaction;
const float strides[12]=float[12](1.,1.,1.,1.,1.,1.5,2.,2.,2.,2.,4.,8.);
vec2 endpoint(vec2 p,vec2 stepUV,float mid,float stopAt){
  float distancePx=0.,delta=0.;
  for(int i=0;i<12;i++){
    distancePx+=strides[i];
    delta=gray(p+stepUV*distancePx)-mid;
    if(abs(delta)>=stopAt)break;
  }
  return vec2(distancePx,delta);
}
void main(){
  vec2 p=gl_FragCoord.xy/outputSize,x=vec2(1./outputSize.x,0.),y=vec2(0.,1./outputSize.y);
  result=vec4(resolveFetch(p),1.);
  float c=gray(p),l=gray(p-x),r=gray(p+x),t=gray(p+y),b=gray(p-y);
  float hi=max(c,max(max(l,r),max(t,b))),lo=min(c,min(min(l,r),min(t,b)));
  if(hi-lo<max(edgeStyle.x,hi*edgeStyle.y))return;
  float tl=gray(p+y-x),tr=gray(p+y+x),bl=gray(p-y-x),br=gray(p-y+x);
  float h=abs(tl+bl-2.*l)+abs(tr+br-2.*r)+2.*abs(t+b-2.*c);
  float v=abs(tl+tr-2.*t)+abs(bl+br-2.*b)+2.*abs(l+r-2.*c);
  vec2 along=h>=v?x:y,across=h>=v?y:x;
  float positive=h>=v?t:r,negative=h>=v?b:l;
  if(abs(negative-c)>abs(positive-c)){across=-across;positive=negative;}
  float mid=.5*(positive+c),threshold=.25*abs(positive-c);
  vec2 origin=p+.5*across;
  vec2 left=endpoint(origin,-along,mid,threshold),right=endpoint(origin,along,mid,threshold);
  vec2 closest=left.x<right.x?left:right;
  float shift=closest.y*(c-mid)<0.?.5-closest.x/(left.x+right.x):0.;
  float smoothness=smoothstep(0.,hi-lo,abs((2.*(l+r+t+b)+tl+tr+bl+br)/12.-c));
  shift=max(shift,edgeStyle.z*smoothness*smoothness);
  float amount=edgeStyle.w;
  #ifdef LINKED
    if(interaction>0.&&travel>0.&&c>.001){
      float z=texture(depthFrame,p).a;
      vec4 nearby=vec4(texture(depthFrame,p+x).a,texture(depthFrame,p-x).a,
                       texture(depthFrame,p+y).a,texture(depthFrame,p-y).a);
      vec4 diff=abs(1./max(nearby,vec4(.0001))-1./max(z,.0001));
      if(all(lessThanEqual(diff,vec4(.09))))amount*=1.-min(20.*travel,interaction);
    }
  #endif
  result.rgb=mix(result.rgb,resolveFetch(p+across*shift),amount);
}
`,X=D+`
uniform float strength;
uniform bool limitNoise;
void main(){
  vec2 p=gl_FragCoord.xy/outputSize,x=vec2(1./outputSize.x,0.),y=vec2(0.,1./outputSize.y);
  vec3 c=resolveFetch(p),l=resolveFetch(p-x),r=resolveFetch(p+x),t=resolveFetch(p+y),b=resolveFetch(p-y);
  vec3 w;
  #ifdef PH
    vec3 mn=min(c,min(min(l,r),min(t,b))),mx=max(c,max(max(l,r),max(t,b)));
    vec3 tl=resolveFetch(p+y-x),tr=resolveFetch(p+y+x),bl=resolveFetch(p-y-x),br=resolveFetch(p-y+x);
    mn+=min(mn,min(min(tl,tr),min(bl,br)));
    mx+=max(mx,max(max(tl,tr),max(bl,br)));
    vec3 loss=1.-clamp(min(mn,2.-mx)/max(mx,vec3(.00001)),0.,1.);
    w=(loss*loss-1.)/mix(8.,5.,strength*2.-1.);
  #else
    float mn=min(min(brightness(l),brightness(r)),min(brightness(t),brightness(b)));
    float mx=max(max(brightness(l),brightness(r)),max(brightness(t),brightness(b)));
    float amp=sqrt(clamp(min(mn,2.-mx)/max(mx,.00001),0.,1.));
    if(limitNoise)amp*=1.-.5*clamp(abs(brightness(.25*(l+r+t+b)-c))/max(mx-mn,.00001),0.,1.);
    w=vec3(-(.1+.01*strength)*amp);
  #endif
  result=vec4(max((c+w*(l+r+t+b))/(1.+4.*w),vec3(0.)),1.);
}
`,q=D+`
layout(location=1) out vec4 sampleInfo;
uniform sampler2D previousFrame,previousInfo;
uniform mat4 clipFromEye;
uniform vec2 focal,planes,offsetUV;
uniform vec4 weights,params;
uniform bool valid,upscale,longExposure,twoFrames,selective;

vec4 kernel(float t,float a){
  float s=1.-t;
  return vec4(-a*t*s*s,1.-t*t*(3.-a+(a-2.)*t),1.-s*s*(3.-a+(a-2.)*s),-a*s*t*t);
}
vec3 cubic(sampler2D tex,vec2 uv,float a){
  vec2 size=vec2(textureSize(tex,0)),coord=uv*size-.5,f=fract(coord);
  vec4 x=kernel(f.x,a),y=kernel(f.y,a);
  vec3 sum=vec3(0.);
  for(int j=0;j<4;j++)for(int i=0;i<4;i++)
    sum+=x[i]*y[j]*textureLod(tex,(floor(coord)+vec2(i,j)-.5)/size,0.).rgb;
  return max(sum,vec3(0.));
}
vec3 encode(vec3 c){
  #if defined(PH) || defined(BL)
    c/=1.+brightness(c);
  #endif
  #if defined(ITT) || defined(PH) || defined(LUX)
    c=vec3(dot(c,vec3(.25,.5,.25)),.5*(c.r-c.b),.25*(2.*c.g-c.r-c.b));
  #endif
  return c;
}
vec3 decode(vec3 c){
  #if defined(ITT) || defined(PH) || defined(LUX)
    c=vec3(c.x+c.y-c.z,c.x+c.z,c.x-c.y-c.z);
  #endif
  #if defined(PH) || defined(BL)
    c/=max(1.-brightness(c),.0001);
  #endif
  return max(c,vec3(0.));
}
float clipDepth(float inverseZ){
  return clamp(planes.y*(1.-planes.x*inverseZ)/(planes.y-planes.x),0.,1.);
}
vec3 bounded(vec3 v,vec3 lo,vec3 hi){
  vec3 center=.5*(lo+hi),rel=abs(v-center)/max(vec3(.000001),.5*(hi-lo));
  return center+(v-center)/max(1.,max(rel.x,max(rel.y,rel.z)));
}
void main(){
  vec2 uv=gl_FragCoord.xy/outputSize,texel=1./vec2(textureSize(sourceFrame,0));
  vec2 p=uv+offsetUV;
  vec3 current=upscale?cubic(sourceFrame,p,.5):resolveFetch(p);
  float iz=texture(depthFrame,p).a;
  sampleInfo=vec4(current,iz);
  result=vec4(current,1.);
  if(!valid)return;
  vec3 ray=vec3((2.*uv-1.)/focal,-1.);
  vec4 last=clipFromEye*vec4(ray,iz);
  if(last.w<=.0001)return;
  vec2 back=.5+.5*last.xy/last.w;
  if(any(lessThan(back,vec2(0.)))||any(greaterThan(back,vec2(1.))))return;
  vec2 speed=uv-back,motion=speed*outputSize;
  vec4 old=texture(previousFrame,back);
  if(longExposure){
    result.a=min(1024.,old.a+1.);
    result.rgb=mix(old.rgb,current,1./result.a);
    return;
  }
  vec3 lo=encode(current),hi=lo,loCross=lo,hiCross=hi;
  vec3 sum=vec3(0.),squares=vec3(0.),neighbours=vec3(0.);
  float nearD=iz,farD=iz,minZ=1.,maxZ=0.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
    vec2 d=vec2(i,j),q=p+d*texel;
    vec3 raw=resolveFetch(q),c=encode(raw);
    sum+=c;squares+=c*c;
    lo=min(lo,c);hi=max(hi,c);
    if(i*j==0){
      loCross=min(loCross,c);hiCross=max(hiCross,c);
      if(i!=0||j!=0)neighbours+=raw;
    }
    float depth=texture(depthFrame,q).a;
    nearD=max(nearD,depth);farD=min(farD,depth);
    #ifdef ITT
      float z=clipDepth(texture(previousInfo,back+d/outputSize).a);
      minZ=min(z,minZ);maxZ=max(z,maxZ);
    #endif
  }
  float gap=nearD-farD,dist=length(ray)/max(nearD,.00001);
  vec3 mean=sum/9.,sigma=sqrt(max(squares/9.-mean*mean,vec3(0.)));
  vec3 prior=old.rgb;
  float weight=0.;
  #ifdef LINKED
    if(params.x>.5)prior=cubic(previousFrame,back,.7);
    float edge=gap>.05*nearD?weights.w:0.;
    if(dist<params.z&&current.g>max(current.r,current.b)*1.08)edge*=params.y;
    weight=max(weights.x,weights.z+weights.y*exp(-10.*dot(motion,motion))-min(.05,travel)*edge);
  #elif defined(BSL)
    vec4 rawLast=texture(previousInfo,back);
    if(selective&&(gap>.06*nearD||abs(rawLast.a-iz/last.w)>.03*nearD))return;
    if(twoFrames){result.rgb=.5*(current+rawLast.rgb);return;}
    prior=cubic(previousFrame,back,.5);
    weight=.7+.2*exp(-length(motion));
  #elif defined(SOL)
    weight=.6+.3*exp(-length(motion));
  #elif defined(LUX)
    weight=.3+.6*exp(-280.*length(speed));
  #elif defined(ITT)
    float z=clipDepth(iz/last.w),bias=max(.00001,params.z*(1.-.2*min(1.,dist/planes.y)));
    vec2 center=2.*abs(fract(motion)-.5);
    weight=params.x*(.75+.25*sqrt(center.x*center.y));
    if(z<minZ-bias||z>maxZ+bias){
      result.rgb=mix(current,neighbours*.25,clamp(5.*weight-.5,0.,1.));
      return;
    }
    lo=mean-params.y*sigma;hi=mean+params.y*sigma;
  #elif defined(BL)
    prior=cubic(previousFrame,back,.75);
    lo=.5*(lo+loCross);hi=.5*(hi+hiCross);
    vec3 history=encode(prior);
    float excess=brightness(history-clamp(history,lo,hi))/max(brightness(history),.00001);
    weight=1.-clamp(params.x+max(0.,excess),0.,1.);
  #elif defined(PH)
    prior=cubic(previousFrame,back,.6);
    float distanceFactor=1.-exp2(-.025*dist);
    float spread=mix(.75,1.25,clamp((distanceFactor-.25)/.75,0.,1.));
    lo=max(.5*(lo+loCross),mean-spread*sigma);
    hi=max(lo,min(.5*(hi+hiCross),mean+spread*sigma));
    vec2 center=1.-abs(2.*fract(back*outputSize)-1.);
    float stability=.75+.25*sqrt(center.x*center.y);
    float age=min(1024.,old.a+1.);
    float fresh=max(1./age,mix(.35,.10,distanceFactor));
    if(upscale){
      vec3 h=encode(prior),margin=min(h-lo,hi-h);
      float trust=clamp(5.*min(margin.x,min(margin.y,margin.z)),0.,1.);
      vec2 phase=2.*abs(fract(p/texel)-.5);
      float confidence=clamp(1.-.5*dot(phase,phase),0.,1.);
      fresh*=pow(confidence,5.)*(1.-trust);
    }
    result.a=age*stability;
    weight=(1.-fresh)*stability;
  #endif
  #if defined(PH) || defined(ITT) || defined(LUX)
    vec3 limited=bounded(encode(prior),lo,hi);
  #else
    vec3 limited=clamp(encode(prior),lo,hi);
  #endif
  result.rgb=decode(mix(encode(current),limited,weight));
}
`,M=t=>["CU","CR","EP"].includes(t),B=[[.3,.3,.6,10,2,128],[.35,.2,.7,6,3,112],[.5,.15,.75,4,3.5,96]],G=[[.0625,.25],[.0312,.125],[.0156,.063]],Z=[[1,-3],[-1,3],[5,1],[3,-5],[-5,5],[-7,-1],[3,-7],[7,7]],P=t=>t-Math.floor(t);function W(t,e,m){if(!e.enabled||!e.resolveActive)return null;const a=M(t),i=t==="BSL",r=t==="ITT",x=t==="PH",h=t==="BL",f=a?e.Resolve_TAA_DEFINE!==0:t==="LUX"?e.Resolve_AA===2:e.Resolve_TAA,s=a?e.Resolve_FXAA_DEFINE===1&&e.Resolve_FXAA_STRENGTH>0:t==="LUX"?e.Resolve_AA===1:e.Resolve_FXAA,o=r&&e.Resolve_FSR,v=o?e.Resolve_renderScale:f&&h&&e.Resolve_TAA_UPSCALING?e.Resolve_SCALE_FACTOR:f&&x&&e.Resolve_TAAU?e.Resolve_TAAU_RENDER_SCALE:1,u=x?e.Resolve_CAS:r&&(o||f&&e.Resolve_CAS_SHARPNESS>0);if(!f&&!s&&!u)return null;const l=a?B[e.Resolve_TAA_SMOOTHING-2]:null;return{taa:f,fx:s,cas:u,scale:v,upscale:f&&!o&&v<1,pre:i||t==="SOL",limitNoise:!!(o?e.Resolve_FSR_DENOISE:e.Resolve_CAS_DENOISE),strength:x?e.Resolve_CAS_INTENSITY:o?e.Resolve_FSR_SHARPNESS:e.Resolve_CAS_SHARPNESS,edgeStyle:a?[.03125,.0625,.75,e.Resolve_FXAA_STRENGTH*.01]:i?[...G[e.Resolve_FXAA_EDGE_SENSITIVITY],e.Resolve_FXAA_SUBPIXEL,1]:[.03125,.125,.75,1],interaction:f&&a?e.Resolve_FXAA_TAA_INTERACTION*.1:0,weights:l==null?void 0:l.slice(0,4),params:a?[e.Resolve_TAA_MOVEMENT_IMPROVEMENT_FILTER,l[4],l[5],0]:r?[e.Resolve_TAA_BLENDWEIGHT,e.Resolve_TAA_AGGRESSION,e.Resolve_TAA_DEPTH_COMPARE_THRESHOLD,0]:[e.Resolve_BLEND_FACTOR??0,0,0,0],spread:a?[0,.125,.33,1][e.Resolve_TAA_JITTER]:t==="SOL"?.5:1,twoFrames:i&&e.Resolve_TAA_MODE===1,selective:i&&e.Resolve_TAA_SELECTIVE,longExposure:!!(h&&f&&m&&e.Resolve_SCREENSHOT_MODE)}}function k(t,e,m){if(!m.taa)return[0,0];if(t==="PH")return[1.3247179572,1.7548776662].map(r=>(P(r*e+.5)*2-1)*(m.upscale?1:.66));if(t==="ITT")return[.754877666,.56984029].map(r=>P(r*(e%16))*2-1);if(m.twoFrames)return e%2?[0,1]:[1,0];const a=e%8;return(t==="BL"&&a===3?[-3,-5]:t==="BL"&&a===6?[3,7]:Z[a]).map(r=>r*m.spread/8)}const K="void main(){gl_Position=vec4(position.xy,0.,1.);}",z=(t=1)=>new j(1,1,{count:t,type:U,depthBuffer:!1});function Y(t,e){const m=Object.fromEntries(Object.entries({sourceFrame:null,previousFrame:null,previousInfo:null,depthFrame:t.rtND.texture,clipFromEye:new E,planes:new R,focal:new R,offsetUV:new R,outputSize:new R,weights:new L,params:new L,edgeStyle:new L,travel:0,valid:!1}).map(([n,g])=>[n,{value:g}])),a=n=>new H({vertexShader:K,fragmentShader:n,uniforms:m,glslVersion:O,depthWrite:!1,depthTest:!1,toneMapped:!1,defines:{[M(e)?"LINKED":e]:1}}),i=a(q),r=a(V),x=a(X),h=z(),f=z(),s=[z(2),z(2)],o=new E,v=new N,u=new N,l=new E;let d=0;function I(n,g,F,p,w,b,T){l.multiplyMatrices(T,g.matrixWorldInverse),u.setFromMatrixPosition(g.matrixWorld);const c=m;c.sourceFrame.value=n,c.travel.value=d?u.distanceTo(v):0,c.valid.value=d>0,c.outputSize.value.set(w,b),c.planes.value.set(g.near,g.far),c.focal.value.set(T.elements[0],T.elements[5]),c.clipFromEye.value.multiplyMatrices(o,g.matrixWorld),c.edgeStyle.value.fromArray(p.edgeStyle),c.params.value.fromArray(p.params),p.weights&&c.weights.value.fromArray(p.weights);for(const _ of["strength","limitNoise","upscale","interaction","selective","twoFrames","longExposure"])c[_]={value:p[_]??0};function S(_,A){A.setSize(w,b),F.call(t,_,A),c.sourceFrame.value=A.texture}return p.fx&&p.pre&&S(r,h),p.taa&&(s[0].setSize(w,b),c.previousFrame.value=s[0].texture,c.previousInfo.value=s[0].textures[1],S(i,s[1]),s.reverse()),p.fx&&!p.pre&&S(r,h),p.cas&&S(x,f),o.copy(l),v.copy(u),d++,c.sourceFrame.value}const y=new E,C=new E;return{draw(n,g,F,p){n.updateMatrixWorld(),y.copy(n.projectionMatrix),C.copy(n.projectionMatrixInverse),l.multiplyMatrices(y,n.matrixWorldInverse),(p||u.setFromMatrixPosition(n.matrixWorld).distanceTo(v)>2||F.longExposure&&!o.equals(l))&&(d=0);const w=p&&F.taa?F.longExposure?8:F.twoFrames?2:3:1;try{for(let b=0;b<w;b++){const[T,c]=k(e,d,F),S=T/t.w,_=c/(e==="PH"?t.w:t.h);m.offsetUV.value.set(.5*S,.5*_);const A=n.projectionMatrix.copy(y);A.elements[8]-=S,A.elements[9]-=_,n.projectionMatrixInverse.copy(A).invert(),g(b)}}catch(b){throw d=0,b}finally{n.projectionMatrix.copy(y),n.projectionMatrixInverse.copy(C)}},paint:(...n)=>I(...n,y),reset(){d=0},dispose(){for(const n of[i,r,x,h,f,...s])n.dispose()}}}function Q(t,e){let m=t.w,a=t.h,i=null,r=null,x="",h=!1;function f(s,o){m=s,a=o;const v=(i==null?void 0:i.scale)??1,u=Math.max(2,Math.round(s*v)),l=Math.max(2,Math.round(o*v));(u!==t.w||l!==t.h)&&(t.setSize(u,l),r==null||r.reset())}return{get needsDepth(){return!!(i!=null&&i.taa)},clearHistory(){r==null||r.reset()},get active(){return!!i},resize:f,prepare(s,o,v,u){if(i=t.params.enabled?W(e,s,u):null,!i){r&&(r.dispose(),r=null,f(m,a));return}r??(r=Y(t,e)),h=o;const l=JSON.stringify([i,o,Math.floor(v)]);l!==x&&(r.reset(),x=l),f(m,a)},draw(s,o){r?r.draw(s,o,i,h):o(0)},finish(s,o,v,u){const l=s.tComp.value,d=s.uTexel.value,{x:I,y}=d;try{return s.tComp.value=r.paint(l,o,v,i,m,a),d.set(1/m,1/a),u()}finally{s.tComp.value=l,d.set(I,y)}},dispose(){r==null||r.dispose(),r=null}}}export{Q as frameResolve,k as resolvePhase,W as resolveSettings};
