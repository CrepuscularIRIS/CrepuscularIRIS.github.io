const e=`
ivec2 ilIndex(vec2 p,vec2 origin,float res){
  return ivec2(mod(origin+mod(floor(p)-origin,res),512.));
}
float ilHeight(vec2 p,vec2 origin,float res){
  float h=texelFetch(ilSurface,ilIndex(p,origin,res),0).a;
  return h==0.?1.:h;
}
float ilBilinear(vec2 p,vec2 origin,float res,out vec2 tilt){
  vec2 base=floor(p-.5);
  vec2 f=fract(p-.5);
  vec4 h=vec4(ilHeight(base,origin,res),ilHeight(base+vec2(1.,0.),origin,res),
              ilHeight(base+vec2(0.,1.),origin,res),ilHeight(base+1.,origin,res));
  tilt=vec2(mix(h.x-h.y,h.z-h.w,f.y),mix(h.x-h.z,h.y-h.w,f.x));
  return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y);
}
vec2 ilFirst(vec2 p,vec2 velocity,vec2 interval){
  return (.5+sign(velocity)*(.5-fract(p)))*interval;
}
vec2 ilStep(inout vec2 nextEdge,vec2 gap,vec2 velocity){
  vec2 take=step(nextEdge,nextEdge.yx);
  nextEdge+=take*gap;
  return take*sign(velocity);
}
void ilStepped(inout vec2 pixel,vec2 origin,float res,vec2 velocity,vec3 sun,
               out vec3 side,inout float shade){
  vec2 gap=1./max(abs(velocity),vec2(1.e-8));
  vec2 limit=ilFirst(pixel,velocity,gap);
  vec2 wall=vec2(0.),cell=floor(pixel);
  side=vec3(0.,0.,1.);
  float last=0.;
  for(int j=0;j<int(il_PARALLAX_QUALITY);j++){
    float edge=min(limit.x,limit.y);
    float floorDepth=1.-ilHeight(cell,origin,res);
    if(edge>floorDepth){
      if(last>floorDepth)side=vec3(-wall,0.);
      pixel+=velocity*max(last,floorDepth);
      if(il_PARALLAX_SHADOW>.5&&dot(sun,side)>0.){
        vec2 rise=sun.xy/max(.001,sun.z);
        gap=1./max(abs(rise),vec2(1.e-8));
        limit=ilFirst(pixel,rise,gap);
        vec2 testCell=floor(pixel);
        for(int k=0;k<int(il_PARALLAX_SHADOW_QUALITY);k++){
          float left=max(last,floorDepth)-min(limit.x,limit.y);
          if(left<=0.)break;
          testCell+=ilStep(limit,gap,rise);
          if(ilHeight(testCell,origin,res)>1.-left){shade=0.;break;}
        }
      }
      pixel=cell+.5;
      return;
    }
    last=edge;
    wall=ilStep(limit,gap,velocity);
    cell+=wall;
  }
  pixel=cell+.5;
}
void ilSmooth(inout vec2 pixel,vec2 origin,float res,vec2 velocity,vec3 sun,
              out vec2 tilt,inout float shade){
  float travel=0.,stride=0.,h=0.;
  float q=il_PARALLAX_QUALITY;
  for(int i=0;i<int(q);i++){
    stride=2.*float(i+1)/(q*q);
    travel+=stride;
    h=ilBilinear(pixel+velocity*travel,origin,res,tilt);
    if(h+travel>1.)break;
  }
  for(int i=0;i<int(il_PARALLAX_MAX_REFINEMENTS);i++){
    if(h+travel>1.){travel-=stride;stride*=.5;}
    travel+=stride;
    h=ilBilinear(pixel+velocity*travel,origin,res,tilt);
  }
  if(h+travel<=1.)travel+=2.*stride;
  pixel+=velocity*travel;
  ilBilinear(pixel,origin,res,tilt);
  if(il_PARALLAX_SHADOW>.5){
    vec3 strideL=sun/((sun.z*.9+.1)*il_PARALLAX_SHADOW_QUALITY);
    vec3 ray=vec3(pixel,1.-travel);
    vec2 tmp;
    for(int i=0;i<int(il_PARALLAX_SHADOW_QUALITY);i++){
      ray+=strideL;
      if(ray.z>1.)break;
      shade*=saturate(1.+40.*(ray.z-ilBilinear(ray.xy,origin,res,tmp)));
      if(shade<.003)break;
    }
  }
}
// Long and short axes from the eigenvalues of the footprint covariance.
// Coverage is one everywhere on this opaque surface. Alpha holds the lamp.
vec2 ilAxis(vec2 ax,vec2 ay,out float lod){
  vec2 variances=ax*ax+ay*ay;
  float covariance=ax.x*ax.y+ay.x*ay.y;
  float mean=.5*(variances.x+variances.y);
  float span=length(vec2(.5*(variances.x-variances.y),covariance));
  lod=.5*log2(max(1.,mean-span));
  float angle=span<1.e-8?0.:.5*atan(2.*covariance,variances.x-variances.y);
  return vec2(cos(angle),sin(angle))*sqrt(mean+span);
}
`,i=`
  float res=il_TEXTURE_RESOLUTION==0.?float(textureSize(ilSurface,0).x):il_TEXTURE_RESOLUTION;
  vec2 pixel=ilTile*512.;
  vec2 origin=res*floor(pixel/res);
  vec4 ink,finish;
  if(il_PARALLAX_MODE==0.){
    vec4 surface=textureGrad(ilSurface,uv,dx,dy);
    finish=textureGrad(ilFinish,uv,dx,dy);
    ink=textureGrad(ilColour,uv,dx,dy);
    float samples=il_ANISOTROPIC_FILTERING_QUALITY;
    if(samples>0.){
      float lod;
      vec2 stride=ilAxis(dx*512.,dy*512.,lod)/samples;
      ink=vec4(0.);
      bool channels=il_ANISOTROPIC_FILTERING_NORMAL_SPECULAR>.5;
      if(channels){surface=vec4(0.);finish=vec4(0.);}
      for(int i=0;i<int(samples);i++){
        vec2 tap=pixel+stride*(float(i)+.5-.5*samples);
        vec2 st=(origin+mod(tap-origin,res))/512.;
        ink+=textureLod(ilColour,st,lod);
        if(channels){
          surface+=textureLod(ilSurface,st,lod);
          finish+=textureLod(ilFinish,st,lod);
        }
      }
      ink/=samples;
      if(channels){surface/=samples;finish/=samples;}
    }
    if(il_TEXTURE_EMISSIVENESS_MODE>0.)finish=textureLod(ilFinish,uv,0.);
    n=ilDecode(surface);
  }else{
    float scale=res*il_PARALLAX_DEPTH*.25;
    vec3 sun=vec3(lightTS.xy*scale,lightTS.z);
    vec2 rate=max(abs(dx),abs(dy))*512./res;
    float width=max(.000001,max(rate.x,rate.y));
    bool smoothRay=il_PARALLAX_MODE==2.;
    float fade=il_PARALLAX_FADE<.5?1.:saturate(smoothRay?pow(width,-.1)/1.4:.2*pow(width,-.4));
    vec3 face;
    if(smoothRay){
      vec2 tilt;
      ilSmooth(pixel,origin,res,slope*scale,sun,tilt,shadowAmount);
      face=vec3(tilt,2./scale);
      shadowAmount=mix(1.,shadowAmount,fade);
    }else{
      ilStepped(pixel,origin,res,slope*scale,sun,face,shadowAmount);
    }
    ivec2 index=ilIndex(pixel,origin,res);
    ink=texelFetch(ilColour,index,0);
    finish=texelFetch(ilFinish,index,0);
    n=ilDecode(texelFetch(ilSurface,index,0));
    if(il_PARALLAX_BASED_NORMAL==2.)n=normalize(mix(vec3(0.,0.,1.),face,fade));
    else if(!smoothRay&&il_PARALLAX_BASED_NORMAL==1.&&face.z==0.)n=normalize(mix(n,face,fade));
  }
  colour=ink.rgb;
  float emission=ink.a;
  if(il_ENABLE_PBR>.5){
    float wet=il_water;
    bool lab=il_TEXTURE_PBR_FORMAT==0.;
    float pore=lab&&il_TEXTURE_PBR_POROSITY>.5?
      saturate(finish.b*255./63.-step(64./255.,finish.b)):il_TEXTURE_DEFAULT_POROSITY;
    colour*=1.-wet*sqrt(pore)*il_POROSITY_ABSORPTION;
    n=normalize(mix(n,vec3(0.,0.,1.),saturate(wet*(1.6-.6*pore))));
    float gloss=mix(finish.r,1.,saturate(wet*(1.7-.7*pore)));
    rough=(1.-gloss)*(1.-gloss);
    float raw=lab?saturate(finish.g+step(.9,finish.g)):finish.g;
    metal=il_ROUGHNESS_CLAMP>.5?saturate(raw*1.1-.1):raw;
    specPower=saturate(2.-rough*(il_ROUGHNESS_CLAMP>.5?5.:2.)+metal*1.e10+wet*3.);
    f0=vec3(.04+.96*raw);
    float signal=lab?(finish.a<1.?finish.a:0.):finish.b;
    float mapped=pow(signal,il_EMISSIVENESS_GAMMA)*il_EMISSIVENESS_BRIGHTNESS;
    emission=ink.a*il_TEXTURE_BRIGHTNESS;
    if(il_TEXTURE_EMISSIVENESS_MODE==1.)emission=.01*mapped;
    if(il_TEXTURE_EMISSIVENESS_MODE==2.)emission=max(emission,.005*mapped);
  }
  glow+=ink.rgb*emission;
  if(il_TERRAIN_NORMAL_CLAMP>.5)n=normalize(n+vec3(0.,0.,inversesqrt(.001+saturate(dot(n,viewTS)))));
`;export{i as a,e as t};
