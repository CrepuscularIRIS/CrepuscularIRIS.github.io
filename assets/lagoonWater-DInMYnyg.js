const c=`
float coastFresnel(float cosine){
  const float n=1.333;
  float ci=clamp(cosine,0.,1.);
  float ct=sqrt(max(0.,1.-n*n*(1.-ci*ci)));
  vec2 a=vec2(n*ci,ci),b=vec2(ct,n*ct);
  vec2 reflected=(a-b)/max(a+b,vec2(.00001));
  return ct==0.?1.:.5*dot(reflected,reflected);
}
`,t=`
uniform vec4 lagoonWave; // two phases, enable, planar reflection
vec3 crossing(vec2 p){
  vec2 a=vec2(.14,.07)*8.28,b=vec2(.10,.20)*8.28;
  vec2 phase=vec2(dot(a,p),dot(b,p))-lagoonWave.xy;
  vec2 slope=cos(phase);
  return .025*lagoonWave.z*vec3(sin(phase.x)+sin(phase.y),a*slope.x+b*slope.y);
}
`;function i(e){return e.replace("vec3 swellAt(",t+`
  vec3 swellAt(`).replace("float t=time*uSurf.y;",`vec3 extra=crossing(p);
    float t=time*uSurf.y;`).replace("return w*limit*uSurf.x;","return (w+extra)*limit*uSurf.x;")}const n=`
uniform vec4 lagoonInk; // linear pigment and surface opacity
uniform vec4 lagoonBody; // colour mode, intensity squared, underwater visibility, enable
vec3 waterPaint(vec3 body,vec2 xz){
  if(lagoonBody.w<.5)return body;
  float patchLight=.55+.65*vn(xz*.72+uWT*.07);
  float illumination=.12+.88*uTwilight.w;
  vec3 ink=lagoonInk.rgb*lagoonBody.y*illumination;
  vec3 paint=lagoonBody.x<.5?ink:lagoonBody.x<1.5?body*patchLight:ink*(2.*sqrt(3.)*patchLight);
  return mix(body,paint,lagoonInk.w);
}
`;function l(e){return i(e).replace("vec3 waterTransfer(",n+`
  vec3 waterTransfer(`).replace("sky=mix(sky,land.rgb,.92*coverage);","coverage*=lagoonWave.w; sky=mix(sky,land.rgb,.92*coverage);").replace("vec3 col = mix(base * uGain,",`base=waterPaint(base,vWorld.xz);
    vec3 col = mix(base * uGain,`).replace("float bt = clamp(bw * tr,",`if(lagoonBody.w>.5)tr=1.-lagoonInk.w*(1.-tr);
    float bt = clamp(bw * tr,`).replace("float spread=.00032+",`if(coveDiscs.x>.5 && coveDiscs.y>.5)glint*=.43+1.4*pow(min(1.,s),900.);
    float spread=.00032+`)}const s=`
varying vec3 vWorld;
void main(){
  gl_Position=vec4(position.xy,0.,1.);
  vec3 local=vec3((position.x+projectionMatrix[2].x)/projectionMatrix[0].x,
                  (position.y+projectionMatrix[2].y)/projectionMatrix[1].y,-1.);
  vWorld=local*mat3(viewMatrix);
}
`,r=`
vec3 marineFog(vec3 c,float distanceToHit){
  float fade=lagoonBody.z>0.?.9*(1.-exp(-3.*distanceToHit/(lagoonBody.z*1.4))):0.;
  vec3 deep=lagoonInk.rgb*(.23+.77*uTwilight.w);
  return mix(waterTransfer(c,deep,distanceToHit*.38),deep*vec3(.32,.84,1.04),fade);
}
vec3 sandLight(vec3 origin,vec3 dir){
  float t=0.;
  for(int i=0;i<3;i++){
    float level=bedDepth(origin.xz+dir.xz*t);
    t=clamp((origin.y+level)/max(.001,-dir.y),0.,175.);
  }
  vec2 xz=origin.xz+t*dir.xz;
  vec3 sun=normalize(bcLight());
  float phase=21.*xz.x+6.*sin(xz.y*2.+.7)+4.*vn(xz*2.4)+2.*vn(xz*8.);
  float dapple=vn(xz*.62+vn(xz*2.8));
  float pattern=.5+.1*sin(phase)+.31*dapple+.29*vn(xz*1.5)+.26*vn(xz*82.);
  float visibility=(1.-smoothstep(3.,15.,t))*(.04+.96*uTwilight.w);
  if(uLookCaustics>.5 && t<23.){
    float caustic=focusLight(xz,sun,min(.64,bedDepth(xz)));
    pattern*=1.+clamp(caustic*.24*uLookFocus,-.82,3.)*visibility;
  }
  vec3 c=vec3(.35,.39,.35)*pattern*(.18+.82*uTwilight.w);
  return marineFog(c,t);
}
void submerged(){
  vec3 ray=normalize(vWorld);
  float above=smoothstep(-.035,.035,ray.y);
  vec3 floorLight=sandLight(cameraPosition,ray);
  float reach=-cameraPosition.y/max(.005,ray.y);
  vec3 wave=vec3(0.);
  for(int j=0;j<4;j++){
    vec2 q=cameraPosition.xz+ray.xz*reach;
    wave=swellAt(q,q.x-shoreX(q.y),uTime);
    reach=((uLookDisplace>.5?wave.x:0.)-cameraPosition.y)/max(.005,ray.y);
  }
  vec3 hit=cameraPosition+ray*reach;
  vec2 slope=wave.yz;
  #ifdef COVE_WAVES
    if(uCove_WATER_NORMALS>.5)slope+=coveSlope(hit.xz,ray,uCoveClock*uSurf.y)*sqrt(uSurf.x);
  #endif
  vec3 inward=normalize(vec3(slope.x,-1.,slope.y));
  vec3 outgoing=refract(ray,inward,1.333);
  vec3 reflected=reflect(ray,inward);
  vec3 underside=sandLight(hit,reflected);
  float transmitted=smoothstep(.02,.21,outgoing.y);
  vec3 through=normalize(vec3(outgoing.x,max(.01,outgoing.y),outgoing.z));
  vec4 cloud=bcClouds(through);
  vec3 windowLight=mix(skyColor(through),cloud.rgb,cloud.a);
  float alpha=mix(lagoonInk.w,1.,min(1.,reach/abs(lagoonBody.z)));
  vec3 wet=mix(underside,windowLight,transmitted*(1.-.38*alpha));
  wet=marineFog(mix(wet,lagoonInk.rgb,.095*alpha),reach);
  vec3 merged=mix(floorLight,wet,above);
  // Drift in the upper layer catches short bundles of refracted sunlight.
  // Integrate only up to the first hit, excluding the view through the sky.
  vec3 sun=normalize(uSunDir);
  float lengthInWater=min(16.,mix(1.1/max(.03,-ray.y),reach,above));
  float glow=0.;
  if(uTwilight.w>.01){
    vec3 slopeToSun=refract(-sun,vec3(0.,1.,0.),.7502);
    for(int i=0;i<16;i++){
      float stepLen=lengthInWater*(float(i)+.5)/16.;
      vec3 pos=cameraPosition+stepLen*ray;
      vec2 lightPath=pos.xz-pos.y*slopeToSun.xz/min(-.05,slopeToSun.y);
      float band=vn(lightPath*vec2(3.8,.83)+uTime*.11);
      float streak=max(0.,band-.46);
      glow+=streak*streak*exp(-.16*stepLen);
    }
  }
  merged+=vec3(.16,.59,.68)*uTwilight.w*(.8+max(0.,dot(ray,sun)))*glow*lengthInWater*.052;
  gl_FragColor=vec4(merged,1.);
}
`;function v(e){const o=e.indexOf(`void main(){
    vec3 toEye`),a=e.indexOf("#ifndef MARINE_VOLUME",o);if(o<0||a<0)throw Error("Unrecognised cove surface");return e.slice(0,o)+r+`
  void main(){submerged();}
`+e.slice(a)}export{s as a,i as b,c,v as d,l};
