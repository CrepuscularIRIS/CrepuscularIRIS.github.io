const e=`
  #ifdef COVE_WAVES
  uniform float uCoveClock, uCove_WATER_NORMALS, uCove_WATER_PARALLAX, uCove_WAVE_SPEED;
  uniform float uCove_GERSTNER_WAVE_LENGTH, uCove_GERSTNER_WAVE_LACUNARITY;
  uniform float uCove_GERSTNER_WAVE_PERSISTANCE, uCove_GERSTNER_WAVE_AMPLITUDE;
  uniform float uCove_GERSTNER_WAVE_DIR_SPREAD, uCove_GERSTNER_WAVE_ITERATIONS;
  uniform float uCove_NOISE_WAVE_SCALE, uCove_NOISE_WAVE_LACUNARITY;
  uniform float uCove_NOISE_WAVE_AMPLITUDE, uCove_NOISE_WAVE_PERSISTANCE;
  uniform float uCove_NOISE_WAVE_ITERATIONS;

  // C1 noise, with both derivatives in lattice units. Centre at
  // zero to keep the parallax intersection on the mean surface.
  vec3 coveCell(vec2 p){
    vec2 cell=floor(p), f=fract(p);
    vec2 u=f*f*(3.-2.*f), du=6.*f*(1.-f);
    float a=h21(cell), b=h21(cell+vec2(1.,0.));
    float c=h21(cell+vec2(0.,1.)), d=h21(cell+1.);
    float crossTerm=a-b-c+d;
    return vec3(a-.5+dot(vec2(b-a,c-a),u)+crossTerm*u.x*u.y,
      du*(vec2(b-a,c-a)+crossTerm*u.yx));
  }
  vec3 coveBands(vec2 p,float t,float footprint){
    // Metres on this shore are larger than the source texture units.
    float k=52.78/uCove_GERSTNER_WAVE_LENGTH;
    float slope=.176*uCove_GERSTNER_WAVE_AMPLITUDE;
    vec3 sea=vec3(0.);
    for(int i=0;i<10;i++){
      if(float(i)>=uCove_GERSTNER_WAVE_ITERATIONS)break;
      float fi=float(i);
      float bearing=.22+uCove_GERSTNER_WAVE_DIR_SPREAD*2.3*sin(2.4*fi+.43);
      vec2 dir=vec2(-cos(bearing),sin(bearing));
      float a=k*dot(dir,p)-3.*t+fi*1.83;
      float phase=a+.65*cos(a);
      float cutoff=1.-smoothstep(.34,2.5,footprint*k);
      sea+=cutoff*slope*vec3(sin(phase)/k,dir*cos(phase)*(1.-.65*sin(a)));
      k/=uCove_GERSTNER_WAVE_LACUNARITY;
      slope*=uCove_GERSTNER_WAVE_PERSISTANCE;
    }
    float scale=uCove_NOISE_WAVE_SCALE*512.;
    float height=.042*uCove_NOISE_WAVE_AMPLITUDE;
    float drift=.7*t;
    for(int j=0;j<10;j++){
      if(float(j)>=uCove_NOISE_WAVE_ITERATIONS)break;
      float cutoff=1.-smoothstep(.14,.84,footprint*scale);
      vec2 pos=(p+vec2(drift,.4*drift))*scale+float(j)*vec2(18.3,-31.2);
      sea+=cutoff*height*coveCell(pos)*vec3(1.,scale,scale);
      drift=-drift;
      scale*=uCove_NOISE_WAVE_LACUNARITY;
      height*=uCove_NOISE_WAVE_PERSISTANCE;
    }
    return sea;
  }
  vec2 coveSlope(vec2 p,vec3 view,float t){
    float footprint=max(length(dFdx(p)),length(dFdy(p)));
    float clock=t*uCove_WAVE_SPEED;
    vec3 water=coveBands(p,clock,footprint);
    if(uCove_WATER_PARALLAX>.5){
      // Refine the intersection without moving the geometric horizon.
      vec2 ray=view.xz/max(.38,view.y);
      for(int j=0;j<3;j++){
        vec2 hit=p+ray*clamp(water.x,-.072,.072);
        water=coveBands(hit,clock,footprint);
      }
    }
    return water.yz*inversesqrt(1.+dot(water.yz,water.yz)*8.);
  }
  #endif
`;export{e as COVE_WAVES};
