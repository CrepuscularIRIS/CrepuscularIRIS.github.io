function r(e,t){if(!(e!=null&&e.outdoor))return[0,0,0];const a=t?.4:e.now.speed;return[e.dir[0],e.dir[1],Math.min(1,a/1.3)]}function n(e,t){return e==="EP"&&t.trellisActive&&t.Trellis_MCWIND_USER&&t.Trellis_MCWIND_RAIN&&t.Downpour_WAVING_RAIN}const i=`
float trellisGust(vec2 p,vec2 axis,float t){
  float phase=1.64*t-.81*dot(p,axis);
  float side=dot(p,vec2(-axis.y,axis.x));
  return .72+.19*sin(phase)+.09*cos(1.61*phase+side);
}
`,o=i+`
attribute vec3 gardenRoot;
uniform vec3 streetFlow;
uniform vec4 linkPlant;
uniform vec2 linkOverhang;
vec3 trellisShift(vec3 p,vec3 root){
  float kind=garden.x, h=garden.y;
  if(h<=0.)return vec3(0.);
  #ifdef GARDEN_DEPTH
    if(gardenAir.w==0.)return vec3(0.);
  #endif
  bool hanging=kind>=7.;
  float linked=kind==1.?linkPlant.x:kind==2.?linkPlant.y:kind==3.?linkPlant.z:
    kind==5.?linkOverhang.x:hanging?linkOverhang.y:linkPlant.w;
  if(linked==0.)return hanging?vec3(0.):gardenShift(p);
  if(kind==1.&&gardenParts.x==0.||kind==2.&&gardenParts.y==0.)return vec3(0.);
  vec2 axis=streetFlow.xy;
  float time=gardenAir.x;
  float force=streetFlow.z*trellisGust(root.xz,axis,time);
  float shelter=mix(1.,smoothstep(.76,1.,garden.z),gardenStyle.x);
  float gain=mix(1.,gardenStyle.y,gardenAir.y);
  float push=force*gain*shelter;
  float phase=gardenHash(floor(2.*root.xz))*gardenTau;
  if(kind==1.)return vec3(0.,.01*sin(1.6*time+phase)*(.4+.6*force)*shelter,0.);
  float range=distance(root,gardenWalker);
  vec2 side=vec2(-axis.y,axis.x);
  float wave=sin(time*2.7+phase);
  vec3 shift=vec3(0.);
  if(hanging){
    // Rotate the entire object and the cord about the same horizontal axis.
    float angle=push*(.27+.19*sin(time*4.35+phase));
    vec3 pivot=vec3(-axis.y,0.,axis.x),r=p-root;
    float bend=1.-cos(angle);
    return (pivot*dot(pivot,r)-r)*bend+cross(pivot,r)*sin(angle);
  }
  if(kind==2.){
    shift.xz=axis*(.17+.04*wave)*push*h*h;
  }else if(kind==3.){
    shift.xz=push*h*(axis*(.155+.083*sin(time*3.-h+phase))+.03*side*wave);
    shift.y=dot(shift.xz,shift.xz)/max(.06,2.*length(p-root));
  }else if(kind==5.){
    float flutter=sin(time*7.3+dot(p.xz,side)*4.);
    shift.xz=(axis*(.092+.035*wave)+side*.026*flutter)*push*h;
    shift.y=.042*flutter*push*h;
  }else{
    shift.xz=axis*push*h*(.115+.036*wave);
    if(gardenStyle.z>.5){
      vec2 away=root.xz-gardenWalker.xz;
      float draft=(1.-smoothstep(.16,.84,length(away)))*(1.-smoothstep(1.4,2.4,range))*h;
      shift.xz+=.15*away/max(.08,length(away))*draft;
      shift.y-=.087*draft;
    }
  }
  return shift;
}
`;function s(e){e.vertexShader=`varying vec2 overhead;
`+e.vertexShader.replace("#include <project_vertex>",`
    overhead=vec2(garden.x,garden.z);
    #include <project_vertex>
  `),e.fragmentShader=`uniform float optimiseLeaf; varying vec2 overhead;
`+e.fragmentShader.replace("#include <opaque_fragment>",`
      if(abs(overhead.x-8.)<.1)outgoingLight+=vec3(1.5,.52,.086);
      #include <opaque_fragment>
    `).replace("#include <lights_fragment_end>",`
      #include <lights_fragment_end>
      if(optimiseLeaf>=0. && (abs(overhead.x-5.)<.1||abs(overhead.x-3.)<.1)){
        float x=clamp(20.*(overhead.y-.95),0.,1.);
        float sky=x*(2.-x);
        float up=clamp((normal*mat3(viewMatrix)).y,0.,1.);
        reflectedLight.directDiffuse*=sky*mix(1.,up,.25+.125*optimiseLeaf*optimiseLeaf);
      }
    `)}export{s as a,i as g,n as r,o as t,r as w};
