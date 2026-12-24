import{a8 as d,a3 as m,a1 as g,a2 as h,a5 as y}from"./index-CVQZXZsH.js";const u=`
vec3 printShoulder(vec3 x,float a,float d,float x0,float y0){
  float b=(pow(8.,a)-pow(x0,a)/y0)/(pow(8.,a*d)-pow(x0,a*d));
  float c=pow(x0,a)/y0-b*pow(x0,a*d);
  return pow(x,vec3(a))/(b*pow(x,vec3(a*d))+c);
}
vec3 printHejl(vec3 x,float slope,float white,float lift){
  vec4 u=vec4(x,white);
  vec4 q=u*(slope*u+.05);
  vec4 y=(q+.004)/(q+.55*u+.0491)-.0821+lift;
  return y.rgb/y.a;
}
vec3 printHable(vec3 x,float a,float d,float e,float white){
  vec4 u=vec4(x*2.,white);
  vec4 y=((a*u+.05)*u+d*e)/((a*u+.5)*u+.3*d)-e/.3;
  return y.rgb/y.a;
}
`,w=`
float printSpline(float x,int start){
  const float knots[28]=float[28](
    -4.,-4.,-3.15737658,-.48525,1.84773247,
    -.71854824,2.08103072,3.66812412,4.,4.,
    -1.69897,-1.69897,-1.4779,-1.2291,-.8648,-.448,.00518,.45110803,.91137444,
    .5154387,.84704378,1.1358,1.3802,1.5197,1.5985,1.6467,1.67460914,1.68787334);
  int i=start+int(floor(x));
  float b=fract(x),a=1.-b;
  return knots[i+1]+.5*(a*a*(knots[i]-knots[i+1])+b*b*(knots[i+2]-knots[i+1]));
}
float printCinema(float channel){
  float stops=clamp(log2(max(channel,1e-10)/.18),-15.,17.99997);
  float l=stops<0.?printSpline(3.+stops*.2,0):printSpline(stops/6.,5);
  if(l<=-2.54062319)return 0.;
  // Exit the finite spline before accessing its end knot. The cinema
  // output transform continues with a straight 0.04 log slope above it.
  float outLog;
  if(l>=3.00247645)outLog=1.68124127+.04*(l-3.00247645);
  else if(l<.68124115)outLog=printSpline(min(6.999999,7.*(l+2.54062319)/3.22186434),10);
  else outLog=printSpline(min(6.999999,7.*(l-.68124115)/2.32123530),19);
  return max(0.,(exp2(outLog*3.321928095)-.02)/47.98);
}
vec3 printAces(vec3 rgb,bool full){
  vec3 p=mat3(.67910224,.04600362,-.00057395,.15770128,.85905799,.02846789,.16319172,.09493083,.9719772)*(1.6*rgb);
  float high=max(max(p.r,p.g),max(p.b,1e-10));
  float saturation=1.-max(1e-10,min(min(p.r,p.g),p.b))/high;
  float z=5.*saturation-2.;
  float s=max(0.,1.-.5*abs(z));
  float yc=(dot(p,vec3(1.))+1.237436867*length(p-p.gbr))/3.;
  float gain=.05*(1.+sign(z)*(1.-s*s))*clamp(.08/max(1e-8,yc)-.5,0.,1.);
  p=mat3(1.45143932,-.07655377,.00831615,-.23651075,1.1762297,-.00603245,-.21492857,-.09967593,.9977163)*max(vec3(0.),p*(1.+gain));
  vec3 y=vec3(.2722,.6741,.0537);
  p=pow(max(vec3(0.),mix(vec3(dot(p,y)),p,.96)),vec3(.96));
  if(full){
    p=vec3(printCinema(p.r),printCinema(p.g),printCinema(p.b));
    p*=pow(max(1e-9,dot(p,vec3(.27222872,.67408177,.05368952))),-.0189);
  }else p=(p*(p+.0245786)-.000090537)/(p*(.983729*p+.432951)+.238081);
  return mat3(1.02579924,-.00223502,-.005014,-.02005251,1.00458264,-.02529339,-.00577137,-.00235231,1.03044015)*p;
}
`,b=u+w+`
vec3 printStationRGB(vec3 x,int op){
  if(op<2)return printAces(x,op==1);
  if(op==2)return printShoulder(x,1.5,.91,.26,.32);
  if(op==3)return printHejl(x,1.425,5.,0.);
  if(op==4){
    x*=1.-.8*exp(-250.*x);
    vec3 y=(6.2*x+.5)*x/((6.2*x+1.7)*x+.06);
    return y*(.012522878+y*(.682171111+.305306011*y));
  }
  if(op==5){
    vec3 y=x*(1.-(1.-x*x)*exp(-x/.038));
    return y/(.6+y);
  }
  if(op==6)return printHable(x,.15,.2,.02,11.2);
  if(op==7){
    x*=1.6;
    vec3 power=(1.+.5*(x+dot(x,vec3(.2722,.6741,.0537))))/.6;
    vec3 v=pow(x/(x+1.),vec3(.46));
    return pow(v*v*(3.-2.*v),power);
  }
  vec3 y=x/(1.+x);
  if(op==8)return y;
  return mix(x/(1.+dot(x,vec3(.2627,.678,.0593))),y,y);
}
vec3 printStation(vec3 src,int op){
  vec3 wide=mat3(.62742569,.06902744,.01636642,.32928911,.91957858,.0880289,.04335024,.01136138,.89568432)*src;
  mat3 display=mat3(1.66034406,-.12437868,-.01811272,-.58757158,1.13283707,-.10058379,-.07288024,-.00835868,1.11862127);
  return clamp(display*printStationRGB(wide,op),0.,1.);
}
`,S=u+`
vec3 printAgx(vec3 x,bool minimal){
  mat3 into=minimal?mat3(.84247906,.04232824,.04237565,.0784336,.87846864,.0784336,.07922375,.07916613,.87914297):
    mat3(.85662715,.13731897,.11189821,.09512124,.76124199,.07679942,.04825161,.10143904,.81130237);
  mat3 back=minimal?mat3(1.19687901,-.05289685,-.05297164,-.09802088,1.15190313,-.09804345,-.09902974,-.09896118,1.15107367):
    mat3(1.12710058,-.14132976,-.14132976,-.11060664,1.1578237,-.11060664,-.01649394,-.01649394,1.25193641);
  vec3 v=clamp((log2(max(into*x,vec3(1e-8)))+12.47393)/16.5,0.,1.);
  vec3 c=(((((15.5*v-40.14)*v+31.96)*v-6.868)*v+.4298)*v+.1191)*v-.00232;
  c=mix(vec3(dot(c,vec3(.2126,.7152,.0722))),c,1.25);
  return pow(clamp(back*c,0.,1.),vec3(2.2));
}
vec3 printBarRGB(vec3 x,int op){
  if(op<2)return printAgx(x,op==0);
  if(op==2)return printHejl(.85*x,1.75,3.,.000633604888);
  if(op==3){vec3 u=pow(x,vec3(1.3));return u/(u+.333);}
  if(op==4)return min(vec3(.3136),x)+.6864*(1.-.6864/(.6864+max(vec3(0.),x-.3136)));
  if(op==5)return printHable(x,.6,.5,.01,11.);
  if(op<8){
    if(op==6)x=pow(x,vec3(1.2));
    return x*(1.+.01*x)/(x+(op==6?.333:.5));
  }
  if(op==8)return x/(x+1./1.66);
  if(op==9)return printShoulder(x,1.6,.977,.23,.267);
  x*=.9;
  return x*(2.51*x+.03)/(x*(2.43*x+.59)+.14);
}
vec3 printBar(vec3 x,int op,bool adapt){
  if(adapt)x=mat3(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777)*x;
  x=printBarRGB(x,op);
  if(adapt)x=mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602)*x;
  return clamp(x,0.,1.);
}
`,P=`
varying vec2 vUv;
uniform sampler2D sourcePhoto;
uniform vec2 stepSize;
void main(){
  vec3 c=vec3(0.);
  for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
    vec2 d=vec2(float(x),float(y));
    c+=texture2D(sourcePhoto,vUv+d*stepSize).rgb*(x==0?.5:.25)*(y==0?.5:.25);
  }
  gl_FragColor=vec4(c,1.);
}
`,v=[1,2,3,5.5,8,10,12],O=`
uniform sampler2D grainLayer[7];
uniform float printExposure;
vec3 printBloom(vec2 st,bool classic,float strength){
  vec3 c=vec3(0.);
  ${v.map((e,o)=>`c+=texture2D(grainLayer[${o}],st).rgb*(classic?1.:${1/e===1?"1.":1/e});`).join(`
  `)}
  float weight=classic?7.:${v.reduce((e,o)=>e+1/o,0)};
  float gain=classic?.05*(strength+3.):.5*strength;
  float vignette=1.-smoothstep(.29,.55,dot(st-.5,st-.5));
  return c*clamp(gain*pow(max(0.,printExposure),.2),0.,1.)*vignette/weight;
}
`;function L(){const e=v.map(()=>new g(1,1,{type:h,depthBuffer:!1})),o={sourcePhoto:{value:null},stepSize:{value:new y}},a=new m({uniforms:o,depthTest:!1,depthWrite:!1,toneMapped:!1,vertexShader:"varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}",fragmentShader:P});return{textures:e.map(t=>t.texture),downsample(t,n,r,c){let i=Math.min(r.image.width,1920)*c/4,p=Math.min(r.image.height,1080)*c/4;for(const s of e){const f=Math.max(1,Math.round(i)),l=Math.max(1,Math.round(p));s.setSize(f,l),o.sourcePhoto.value=r,o.stepSize.value.set(.57/f,.57/l),n.call(t,a,s),r=s.texture,i*=.5,p*=.5}},dispose(){a.dispose();for(const t of e)t.dispose()}}}function _(e,o,a){const t=r=>Number(o["Darkroom_"+r]),n=r=>r<3?r:r+1;return e==="PH"?[t("tonemap"),a?t("TONEMAP_COMPARISON"):0,n(t("tonemap_left")),n(t("tonemap_right"))]:[t("TONEMAP"),t("USE_ACES_COLORSPACE_APPROXIMATION"),t("OLD_BLOOM"),t("BLOOM_STRENGTH")]}function M(e,o){const a=e.indexOf("void main(){"),t=e.lastIndexOf("gl_FragColor = vec4(col, 1.0);"),n=e.lastIndexOf("#include <colorspace_fragment>");if(!(a>=0&&t>a&&n>t))throw Error("Missing print colour transform");const r=o==="PH",c=r?`
    float op=printParams.y>.5?(vUv.x<.5?printParams.z:printParams.w):printParams.x;
    gl_FragColor=vec4(printStation(max(col,vec3(0.)),int(op)),1.);
  `:`
    if(printParams.z>.5||printParams.w>0.)col+=printBloom(vUv,printParams.z>.5,printParams.w);
    gl_FragColor=vec4(printBar(max(col,vec3(0.)),int(printParams.x),printParams.y>.5),1.);
  `;return e.slice(0,a)+`uniform vec4 printParams;
`+(r?b:S+O)+e.slice(a,t)+c+`
`+e.slice(n)}function A(e){let o,a,t;function n(){o==null||o.dispose(),t==null||t.dispose(),o=a=t=null}return{dispose:n,select(r,c,i,p,s,f){if(!p.enabled||!p.darkroomActive)return n(),i;if(i!==a){n();const x={...i.uniforms,printParams:{value:new d}};e==="BL"&&(x.grainLayer={value:Array(7).fill(null)},x.printExposure={value:1}),t=new m({name:"Print "+e,uniforms:x,defines:{...i.defines},vertexShader:i.vertexShader,fragmentShader:M(i.fragmentShader,e),depthTest:!1,depthWrite:!1,toneMapped:!1}),a=i}const l=t.uniforms;return l.printParams.value.fromArray(_(e,p,s)),e==="BL"&&(l.printExposure.value=f??1,p.Darkroom_OLD_BLOOM||p.Darkroom_BLOOM_STRENGTH>0?(o??(o=L()),o.downsample(r,c,l.tComp.value,p.Darkroom_BLOOM_QUALITY),l.grainLayer.value=o.textures):o&&(o.dispose(),o=null,l.grainLayer.value=Array(7).fill(null))),t}}}export{A as darkroom,M as printSource,_ as printState};
