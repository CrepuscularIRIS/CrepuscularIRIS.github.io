const e=`
vec2 planeAO(vec3 p){return .5+.5*(lens.xy*p.xy/max(.001,-p.z)-lens.zw);}
vec2 tangentAO(vec2 uv,vec3 p,vec3 tangent){
  vec2 offset=planeAO(p+tangent)-uv;
  return offset*min(1.,.05/max(1e-6,length(offset)));
}
vec3 rightAO(vec3 v){return abs(v.y)>.99999?vec3(1.,0.,0.):normalize(vec3(v.z,0.,-v.x));}
float spiralVisibility(vec2 uv,vec3 p,vec3 n,vec2 seed){
  vec3 tangent=rightAO(n);
  mat2 basis=mat2(tangentAO(uv,p,tangent),tangentAO(uv,p,cross(tangent,n)));
  float sum=0.;
  for(int i=0;i<int(settings.y);i++){
    float r=fract(seed.y+.61803399*float(i));
    vec2 axis=polarAO(2.*piAO*(float(i)+seed.x)/settings.y);
    vec2 hit=clamp(uv+settings.w*r*r*(basis*axis),0.,1.);
    float z=axialAO(hit+.5/pixels);
    if(z== -p.z||z>=planes.y)continue;
    vec3 delta=viewAO(hit,z)-p;
    float len=length(delta);
    sum+=satAO(dot(delta,n)/max(.00001,len))/(1.+len/settings.w);
  }
  float v=satAO(1.-sum/settings.y);
  return v*v*v;
}
float acosAO(float v){
  float a=min(1.,abs(v));
  float q=dot(vec3(1.,a,a*a),vec3(1.57018,-.201877,.0464619))*sqrt(1.-a);
  return v>=0.?q:piAO-q;
}
float angleAO(vec2 uv,vec3 p,vec3 eye,vec3 direction,float radius,float seed){
  vec2 stepUV=planeAO(p+direction*(radius/settings.z))-uv;
  float start=seed+max(1./pixels.x,1./pixels.y)/max(1e-6,length(stepUV));
  float highest=-1.;
  for(int j=0;j<int(settings.z);j++){
    vec2 hit=uv+stepUV*(start+float(j));
    float z=axialAO(hit-.5/pixels);
    if(z== -p.z||z>=planes.y)continue;
    vec3 offset=viewAO(hit,z)-p;
    float len=max(.000001,length(offset));
    float weight=satAO(4.*(1.-len/radius));
    highest=max(highest,mix(-1.,dot(offset,eye)/len,weight));
  }
  return acosAO(highest);
}
float integralAO(vec2 h,float n,float cosine){
  return .5*(cosine+(h.x+h.y)*sin(n))-.25*(cos(2.*h.x-n)+cos(2.*h.y-n));
}
vec2 arcVisibility(vec2 uv,vec3 p,vec3 n,vec2 seed,out vec3 bent){
  vec3 eye=normalize(-p),right=rightAO(eye),up=cross(eye,right);
  #ifdef BOUNCE_BLISS
    float radius=settings.w;
  #else
    float radius=settings.w*max(.5,.25+.75*smoothstep(0.,81.,dot(p,p)));
  #endif
  vec2 result=vec2(0.);
  bent=vec3(0.);
  for(int i=0;i<int(settings.y);i++){
    vec2 axis=polarAO(piAO*(float(i)+seed.x)/settings.y);
    vec3 dir=axis.x*right+axis.y*up;
    vec3 slice=vec3(axis,0.);
    vec3 ortho=slice-dot(slice,eye)*eye;
    vec3 across=cross(slice,eye);
    vec3 projected=n-across*dot(across,n);
    float scale=max(.00001,length(projected));
    float cosine=satAO(dot(projected,eye)/scale);
    float gamma=sign(dot(ortho,projected))*acosAO(cosine);
    vec2 h=vec2(-angleAO(uv,p,eye,-dir,radius,seed.y),angleAO(uv,p,eye,dir,radius,seed.y));
    result.y+=max(0.,h.y/piAO-.5);
    h=clamp(h,gamma-.5*piAO,gamma+.5*piAO);
    result.x+=scale*integralAO(h,gamma,cosine);
    float mid=.5*(h.x+h.y);
    bent+=eye*cos(mid)+ortho*sin(mid);
  }
  result/=settings.y;
  #ifdef BOUNCE_BLISS
    result.x*=.5+.5*result.x;
  #else
    result.x/=.8+.2*result.x;
  #endif
  bent=normalize(normalize(bent)-eye*.5);
  return clamp(result,0.,1.);
}
`,t=`
layout(location=0) out vec4 illuminationAO;
layout(location=1) out vec4 confidenceAO;
uniform sampler2D lastAO,lastConfidence;
uniform mat4 lastClip;
uniform mat3 previousEyeToNow;
uniform bool historyAO;
uniform int strata;
${e}
vec3 unpackAO(vec2 v){return vec3(v,sqrt(satAO(1.-dot(v,v))));}
void main(){
  vec2 uv=gl_FragCoord.xy/ceil(.5*pixels);
  vec4 g=geometryAO(uv);
  illuminationAO=vec4(1.,0.,0.,0.);
  confidenceAO=vec4(0.);
  if(g.a<=1./planes.y)return;
  float depth=1./g.a;
  vec3 p=viewAO(uv,depth),n=normalize(g.rgb*2.-1.),bent=n;
  vec2 hash=vec2(grainAO(gl_FragCoord.xy),grainAO(gl_FragCoord.yx+249.));
  vec2 exposure=vec2(0.);
  vec3 estimate=vec3(0.);
  for(int k=0;k<strata;k++){
    vec2 seed=fract(hash+(phase+float(k))*vec2(.754877666,.569840291));
    if(settings.x==1.)exposure.x+=spiralVisibility(uv,p,n,seed);
    else exposure+=arcVisibility(uv,p,n,seed,bent);
    estimate+=bent;
  }
  exposure/=float(strata);
  bent=normalize(estimate);
  vec4 clip=lastClip*vec4(p,1.);
  float age=0.;
  if(historyAO&&clip.w>0.){
    vec2 prev=.5+.5*clip.xy/clip.w;
    if(all(lessThan(abs(prev-.5),vec2(.5)))){
      vec2 info=textureLod(lastConfidence,prev,0.).rg;
      vec2 centred=1.-abs(2.*fract(prev*ceil(pixels*.5))-1.);
      float reliability=.75+.25*sqrt(centred.x*centred.y);
      age=info.x>0.?min(10.,info.y)*reliability*exp2(-16.*abs(clip.w-info.x)*abs(dot(n,p))/dot(p,p)):0.;
      vec4 old=textureLod(lastAO,prev,0.);
      exposure=mix(exposure,old.xy,age/(1.+age));
      vec3 direction=bent+age*(previousEyeToNow*unpackAO(old.zw));
      if(dot(direction,direction)>1e-8)bent=normalize(direction);
    }
  }
  illuminationAO=vec4(exposure,bent.xy);
  confidenceAO=vec4(depth,1.+age,0.,1.);
}
`,a=`
uniform sampler2D rawAO,confidence;
float recessLight(vec2 uv,float z,vec3 n,vec3 colour){
  ivec2 sizeAO=textureSize(rawAO,0);
  vec2 pixel=uv*vec2(sizeAO)-.5,f=fract(pixel);
  vec4 data=vec4(0.);
  float total=0.;
  for(int i=0;i<4;i++){
    ivec2 o=ivec2(i&1,i>>1);
    ivec2 coord=clamp(ivec2(floor(pixel))+o,ivec2(0),sizeAO-1);
    vec2 bilinear=mix(1.-f,f,vec2(o));
    float d=texelFetch(confidence,coord,0).r;
    float w=bilinear.x*bilinear.y*exp2(-10.*abs(z-d));
    data+=w*texelFetch(rawAO,coord,0);
    total+=w;
  }
  if(total<1e-6)return 1.;
  data/=total;
  vec3 bent=vec3(data.zw,sqrt(satAO(1.-dot(data.zw,data.zw))));
  float facing=(mat3(worldFromEye)*(bent-n)).y;
  vec3 point=(worldFromEye*vec4(viewAO(uv,z),1.)).xyz;
  vec3 fabric=abs(point-vec3(4.,1.2,-.965));
  float through=all(lessThan(fabric,vec3(.67,1.065,.048)))?.3*data.y:0.;
  float ao=satAO(data.x+(1.-data.x)*(.25*facing+through));
  float ambient=1.-.65*smoothstep(.55,1.35,max(colour.r,max(colour.g,colour.b)));
  return mix(1.,ao,ambient);
}
`;export{a,e as b,t as h};
