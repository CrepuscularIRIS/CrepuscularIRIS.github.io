const a=`
uniform sampler2D frameND,frameLit;
uniform vec2 pixels,planes;
uniform vec4 lens,settings;
uniform mat4 worldFromEye;
uniform float phase;
const float piAO=3.14159265;
float satAO(float x){return clamp(x,0.,1.);}
vec2 polarAO(float x){return vec2(cos(x),sin(x));}
vec4 geometryAO(vec2 uv){
  return texelFetch(frameND,ivec2(clamp(uv*pixels,vec2(0.),pixels-1.)),0);
}
float axialAO(vec2 uv){return 1./max(1./planes.y,geometryAO(uv).a);}
vec3 viewAO(vec2 uv,float z){return vec3((2.*uv-1.+lens.zw)/lens.xy,-1.)*z;}
float grainAO(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
float layerAO(float z){return 2.*z/(planes.y+z);}
`,e=`
void main(){
  vec4 colour=texelFetch(frameLit,ivec2(gl_FragCoord.xy),0);
  vec2 uv=gl_FragCoord.xy/pixels;
  vec4 g=geometryAO(uv);
  if(g.a>1./planes.y){
    float z=1./g.a;
    vec3 normal=normalize(2.*g.rgb-1.);
    colour.rgb*=recessLight(uv,z,normal,colour.rgb);
  }
  gl_FragColor=colour;
}
`,t=`
float sideAO(vec2 uv,float centre,float slope){
  float diff=(planes.y-planes.x)*(centre-layerAO(axialAO(uv)));
  return satAO(.5-2.*diff)+satAO(slope*diff-1.);
}
float pairedAO(vec2 uv,float z,float seed){
  int count=int(settings.x);
  vec2 span=lens.xy*(count==4?.4:.6)/max(3.,planes.x+z*(planes.y-planes.x));
  float sum=0.;
  for(int i=1;i<=count;i++){
    float t=float(i)+seed;
    vec2 q=polarAO(3.1415*fract(1.414*t))*(t/float(count));
    vec2 offset=q*q*span;
    if((i&1)==0)offset.y=-offset.y;
    sum+=satAO(sideAO(uv-offset,z,1.)+sideAO(uv+offset,z,1.));
  }
  return pow(sum/float(count),settings.y*.004);
}
float distantAO(vec2 uv,float z,vec3 n,float seed,float lamp){
  float sum=0.;
  vec2 span=.8*lens.xy/max(1.,planes.y*z);
  for(int i=0;i<4;i++){
    vec2 delta=span*polarAO(2.*piAO*seed+2.4*float(i))*(float(i)+seed)*.25;
    vec2 s=vec2(layerAO(axialAO(uv+delta)),layerAO(axialAO(uv-delta)));
    vec2 gap=.9*(planes.y-planes.x)*(z-s);
    vec2 v=clamp(.5-gap,0.,1.)+clamp(.25*gap-.5,0.,1.);
    sum+=min(1.,v.x+v.y);
  }
  float weight=clamp(.075*settings.y*(1.-lamp),.0001,3.);
  float v=pow(max(.0001,smoothstep(0.,1.,sum*.25)),weight);
  float farWeight=smoothstep(0.,.3,z);
  float shaded=mix(.5*(1.-farWeight),v,v);
  vec3 face=abs(mat3(worldFromEye)*n);
  return max(face.x,max(face.y,face.z))<.99?mix(1.,shaded,.35+.245*farWeight):shaded;
}
float recessLight(vec2 uv,float distanceZ,vec3 n,vec3 colour){
  float seed=grainAO(gl_FragCoord.xy);
  float z=layerAO(distanceZ);
  float local=0.;
  if(settings.z<0.||distanceZ<18.){
    for(int i=0;i<4;i++)local+=.25*pairedAO(uv,z,(float(i)+seed)*.25);
  }
  if(settings.z<0.||distanceZ<12.)return local;
  float farAO=1.;
  if(settings.z>0.){
    float lamp=satAO(dot(colour,vec3(.213,.715,.072)));
    farAO=0.;
    for(int j=0;j<8;j++)farAO+=.125*distantAO(uv,z,n,(float(j)+seed)*.125,lamp);
  }
  return mix(local,farAO,smoothstep(12.,18.,distanceZ));
}
`,l=`
float spiralSide(vec2 uv,float z){
  float gap=(planes.y-planes.x)*(z-layerAO(axialAO(uv)));
  return satAO(.5-2.*gap)+satAO(.5*gap-1.);
}
float recessLight(vec2 uv,float d,vec3 n,vec3 colour){
  float z=layerAO(d),sum=0.;
  vec2 scale=.25*lens.xy/(1.37*max(6.,planes.x+(planes.y-planes.x)*z));
  float angle=2.*piAO*grainAO(gl_FragCoord.xy);
  for(int i=0;i<int(settings.x);i++){
    float f=float(i);
    vec2 dir=polarAO(piAO*.5-2.39996323*f)*sqrt((f+.5)/settings.x);
    vec2 a=polarAO(angle);
    mat2 rot=mat2(a,vec2(-a.y,a.x));
    sum+=satAO(spiralSide(uv+scale*(rot*dir),z)+spiralSide(uv-rot*(dir*scale),z));
  }
  return .1+.9*sum/settings.x;
}
`;export{e as a,a as f,t as p,l as s};
