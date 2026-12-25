import{b2 as ce,ab as ue,a1 as I,a9 as T,ae as de,ag as fe,ah as Q,a8 as ve,a7 as te,a4 as ae,v as pe,a6 as me,V as he,a2 as X,aU as Z,a3 as $}from"./index-wv5RTnng.js";const ye=`
uniform float layer,handScale;
uniform mat4 old;
uniform vec4 jitter;
varying vec3 normalEye,positionEye;
varying vec4 beforeClip;
varying vec2 st;
void main(){
  vec4 p=modelViewMatrix*vec4(position,1.);
  normalEye=normalMatrix*normal;
  positionEye=p.xyz;
  st=uv;
  beforeClip=old*vec4(position,1.);
  gl_Position=projectionMatrix*p;
  if(layer!=2.){
    gl_Position.xy*=handScale;
    beforeClip.xy*=handScale;
  }
  gl_Position.xy+=gl_Position.w*(layer==2.?jitter.zw:jitter.xy);
}
`,xe=`
layout(location=1) out vec4 surface;
layout(location=2) out vec4 motion;
uniform mat4 projectionMatrix;
uniform float layer,handScale,gloss,light;
uniform vec3 coat;
uniform bool rounding;
varying vec3 normalEye,positionEye;
varying vec4 beforeClip;
varying vec2 st;
void main(){
  vec3 n=normalize(normalEye);
  vec3 eyeDir=-normalize(positionEye);
  vec3 grain=sin(positionEye*351.)*cos(positionEye.yzx*132.);
  vec3 bump=normalize(n+grain*(gloss>.5?.048:.14));
  if(rounding&&layer==1.){
    float weight=inversesqrt(.001+clamp(dot(bump,eyeDir),0.,1.));
    bump=normalize(bump+n*weight);
  }
  vec4 here=projectionMatrix*vec4(positionEye,1.);
  if(layer!=2.)here.xy*=handScale;
  vec2 delta=.5*(here.xy/here.w-beforeClip.xy/beforeClip.w);
  float stitch=pow(abs(sin(st.x*314.159)*sin(st.y*251.33)),5.);
  gl_FragColor=vec4(coat*(1.+(1.-gloss)*.27*stitch),gloss);
  surface=vec4(bump,-1./positionEye.z);
  motion=vec4(delta,layer,light);
}
`,ge=`
layout(location=1) out vec4 bounceFrame;
layout(location=2) out vec4 focusFrame;
uniform sampler2D room,roomND,paint,faces,tracks,lastColour,lastLight;
uniform vec4 skipHand,skipBody;
uniform vec3 key;
uniform float skipShadow,valid,phase;
uniform vec2 pixel;
varying vec2 screen;
float contact(vec2 uv,float depth){
  vec2 stepUV=normalize(key.xy)*vec2(pixel.x/pixel.y,1.)*.0035;
  float shade=1.;
  for(int i=1;i<=16;i++){
    vec2 p=uv+float(i)*stepUV;
    float z=textureLod(faces,p,0.).w;
    float dz=depth-1./max(.001,z)-float(i)*.0035*key.z;
    if(dz>.011&&dz<.16)shade=min(shade,.28+.04*float(i));
  }
  return shade;
}
vec3 lightAtSurface(vec2 uv,vec4 albedo,vec3 n,float shadow,float shine,float light){
  vec3 eyeDir=normalize(vec3((.5-uv)*vec2(pixel.y/pixel.x,1.),1.));
  float edge=pow(1.-max(dot(n,eyeDir),0.),3.);
  float lambert=max(dot(n,key),0.)*shadow;
  vec3 sky=vec3(.16,.24,.43)*(.95+.6*n.y);
  vec3 sun=vec3(1.,.67,.39);
  float reflection=pow(max(0.,dot(n,normalize(key+eyeDir))),mix(17.,116.,albedo.a));
  vec3 rim=vec3(.34,.76,1.)*(edge+.56*max(0.,dot(n,normalize(vec3(.9,.65,-.5)))));
  return albedo.rgb*(sky+sun*lambert*1.5+light)+shine*albedo.a*(rim+sun*reflection*2.6*shadow);
}
vec3 exchange(vec2 uv,vec3 n,float z){
  vec2 ratio=vec2(pixel.x/pixel.y,1.);
  vec3 sum=vec3(0.);
  for(int i=0;i<12;i++){
    float a=phase+float(i)*2.399963;
    vec2 d=vec2(cos(a),sin(a))*(.014+.012*float(i));
    vec2 p=uv+d*ratio;
    vec4 s=textureLod(faces,p,0.);
    float f=1./max(.001,s.w);
    vec3 ray=vec3(d*z,z-f);
    vec3 axis=normalize(ray);
    float front=max(0.,dot(n,axis));
    vec3 radiant;
    if(s.w>0.){
      vec4 ink=textureLod(paint,p,0.);
      float emit=textureLod(tracks,p,0.).w;
      float toward=max(0.,dot(-axis,s.xyz));
      radiant=ink.rgb*(emit+max(0.,dot(s.xyz,key)))*toward*front/(1.+24.*dot(ray,ray));
    }else{
      vec3 sky=textureLod(room,p,0.).rgb;
      radiant=clamp(sky,0.,2.)*(.38+.32*dot(n.xy,normalize(d)));
    }
    sum+=radiant;
  }
  return sum*.22;
}
bool matchDepth(float a,float b){
  return abs(a-b)<.11*abs(a);
}
void main(){
  vec2 uv=screen;
  vec4 s=textureLod(faces,uv,0.);
  if(s.w<=0.){
    gl_FragColor=textureLod(room,uv,0.);
    bounceFrame=vec4(0.);
    focusFrame=textureLod(roomND,uv,0.);
    return;
  }
  vec4 ink=textureLod(paint,uv,0.),delta=textureLod(tracks,uv,0.);
  bool body=delta.z==2.;
  vec4 skip=body?skipBody:skipHand;
  float z=1./s.w;
  float idDepth=body?-s.w:s.w;
  float shadow=body&&skipShadow<.5?contact(uv,z):1.;
  vec3 direct=lightAtSurface(uv,ink,s.xyz,shadow,1.-skip.w,delta.w);
  vec3 gi=vec3(0.);
  if(skip.y<.5){
    gi=exchange(uv,s.xyz,z);
    if(valid>.5){
      vec2 tap=uv-delta.xy*(1.-skip.z);
      vec4 last=textureLod(lastLight,tap,0.);
      if(matchDepth(idDepth,last.w))gi=mix(gi,last.rgb,.79);
    }
  }
  bounceFrame=vec4(gi,idDepth);
  vec3 col=direct+gi*(.17+.83*ink.rgb);
  if(skip.x<.5&&valid>.5){
    vec2 previous=uv-delta.xy;
    if(matchDepth(idDepth,textureLod(lastLight,previous,0.).a)){
      vec3 past=textureLod(lastColour,previous,0.).rgb;
      vec3 range=.025+.42*col;
      col=mix(col,clamp(past,col-range,col+range),.68);
    }
    if(body){
      vec3 streak=col;
      float count=1.;
      for(int i=1;i<=6;i++){
        vec2 p=uv-delta.xy*(float(i)/7.);
        if(textureLod(tracks,p,0.).z==2.){
          streak+=textureLod(lastColour,p,0.).rgb;
          count+=1.;
        }
      }
      col=mix(col,streak/count,min(.56,18.*length(delta.xy)));
    }
  }
  gl_FragColor=vec4(col,1.);
  focusFrame=vec4(s.xyz*.5+.5,s.w);
}
`;function we(){const d=new ce,l=new ue(60,1,.01,4),i=new I,r=new I,t=new I,s=new I,h=new I;d.add(i,t),i.add(r),t.add(s,h);const C={value:new T},D={value:1},b={value:!0},g=2111319,_=661291,f=5354941,u=16364128,p=11293736,n=new de(1,32,20),z=new fe(1,1,1,32),L=new Q(1,.052,10,56),A=new Q(1,.012,8,64),x=[];function o(e,a,v,S,y,M,E,c=E,H=E,F=.25,k=0){const j=e===h?3:e===t||e===s?1:2,m=new ve,R={old:{value:m},layer:{value:j},handScale:D,jitter:C,rounding:b,coat:{value:new te(v)},gloss:{value:F},light:{value:k}},O=new ae({vertexShader:ye,fragmentShader:xe,uniforms:R}),w=new pe(a,O);return w.frustumCulled=!1,w.position.set(S,y,M),w.scale.set(E,c,H),e.add(w),x.push({mesh:w,old:m}),w}o(i,n,g,0,-.28,0,.29,.38,.194),o(i,n,_,-.178,-.264,-.038,.183,.239,.19),o(i,n,g,.173,-.294,-.075,.114,.203,.138).rotation.z=.39;for(let e=0;e<4;e++){const a=o(i,n,e===2?f:e===1?u:_,0,-.11+.018*e,0,.193,.045,.196);a.rotation.z=-.14}for(const[e,a,v]of[[.052,.19,u],[.043,.198,_],[.026,.208,f]])o(i,n,v,.046,-.133,a,e,e,.011,.82,v===f?.75:0);for(let e=0;e<7;e++)o(i,n,u,.046,-.213-e*.024,.195,.006,.008,.004,.9);r.position.y=.091,o(r,n,g,0,0,0,.179,.192,.173,.28),o(r,n,_,0,.008,-.086,.17,.166,.143,.8),o(r,L,u,0,.008,-.1,.166,.166,.162,.85);for(const e of[-1,1]){o(r,A,f,0,0,0,.18,.194,.18,.66).rotation.y=e*.86;for(const[a,v,S]of[[.077,.16,p],[.063,.175,u],[.053,.187,_],[.027,.195,f]])o(r,n,S,v*e,-.018,0,.017,a,a,.7,S===f?.97:0);o(r,z,u,e*.185,.073,0,.004,.158,.004,.87),o(r,n,f,e*.185,.156,0,.011,.011,.011,.52,2)}for(let e=0;e<16;e++){const a=e*Math.PI/8;o(r,n,u,.07*Math.cos(a),.07*Math.sin(a),.16,.004,.004,.005,.84)}o(r,L,u,0,0,.173,.043,.043,.043,.9),o(r,n,f,0,0,.174,.013,.024,.005,.6,1.1),o(t,z,_,.232,-.641,.054,.065,1.016,.067).rotation.z=.43;for(const[e,a]of[[u,-.213],[g,-.203],[f,-.191]])o(t,z,e,.04,a,.045,.066,.011,.068,.76).rotation.z=.43;o(t,n,g,.016,-.15,.022,.055,.069,.043).rotation.z=.32,o(t,z,u,0,-.152,0,.011,.162,.011,.92);for(let e=0;e<4;e++){const a=-.115-.018*e;o(t,n,g,-.015,a,.023,.034-.002*e,.012,.018).rotation.z=-.14,o(t,n,_,-.036+.002*e,a,-.001,.012,.011,.029)}o(t,n,f,-.014,-.133,.044,.003,.012,.003,.6),o(t,n,g,.015,-.106,.035,.042,.019,.018).rotation.z=-.61,o(t,z,p,0,-.094,0,.024,.015,.024,.85),o(t,L,u,0,0,0,.089,.089,.089,.95),o(t,A,f,0,0,0,.096,.096,.096,.92,.7);for(let e=0;e<12;e++){const a=e*Math.PI/6;o(t,n,u,.095*Math.cos(a),.095*Math.sin(a),0,.003,.003,.003,.9)}o(s,n,5679038,0,0,0,.046,.044,.046,.81,.19);for(let e=-3;e<=3;e++){const a=.009*e,v=Math.sqrt(.046**2-a*a);o(s,z,e===0?u:f,0,a,0,v,.002,v,.64,.22)}for(const e of[.058,.066,.071,.08])o(s,e===.066?L:A,e===.08?f:u,0,0,0,e,e,e,.91,.48).rotation.x=Math.PI/2;for(let e=0;e<8;e++)o(h,n,e%2?u:f,0,0,0,.0025,.0025,.0025,.4,2);function P(){for(const{mesh:e,old:a}of x)a.multiplyMatrices(l.projectionMatrix,e.matrixWorld)}return{world:d,eye:l,remember:P,pose(e,a,v,S,y,M,E){l.aspect=a,l.updateProjectionMatrix(),C.value.copy(M),D.value=v,b.value=y;const c=Math.min(1,a/1.55);i.scale.setScalar(c),i.position.set(-.379*a+.012*Math.sin(1.4*e),-.197+.009*Math.cos(e*1.91),-1),i.rotation.y=-.32+.053*Math.sin(e*1.53),r.rotation.y=-.34+.24*Math.sin(.97*e),r.rotation.z=.12,t.scale.setScalar(c),t.position.set(S?0:.151*a/Math.max(1,v/1.15),S?0:-.064/Math.max(1,v/1.15),-.478),t.position.x+=c*.009*Math.cos(e*2.17),t.position.y+=c*.009*Math.sin(e*2.37),t.rotation.z=.13+.08*Math.sin(e*1.8),s.rotation.set(.31,-.24+.36*Math.sin(e),.26),h.children.forEach((H,F)=>{const k=e*(1+F%2)+F*2.4;H.position.set(.123*Math.cos(k),.11*Math.sin(k),.064*Math.cos(F+2*e))}),d.updateMatrixWorld(),E&&P()},dispose(){for(const{mesh:e}of x)e.material.dispose();for(const e of[n,z,L,A])e.dispose()}}}function be(d,l){const i=d.Orrery_HAND_FOV_MODE;return(i===1?l.projectionMatrix.elements[5]:1/Math.tan((i===2?d.Orrery_HAND_FOV:70)*Math.PI/360))/Math.sqrt(3)}function ee(d,l){const i="Orrery_DISABLE_"+l+"_";return[l==="HAND"?"TAA":"TAA_MOTION_BLUR","GI","GI_VELOCITY","SPECULAR"].map(r=>+d[i+r])}const ze="varying vec2 screen;void main(){screen=uv;gl_Position=vec4(position.xy,0.,1.);}",Me=`
uniform sampler2D actors,track,previous,roomND;
uniform float weight;
uniform bool first,hold;
void main(){
  vec2 p=vec2(.5);
  float scene=max(.0005,textureLod(roomND,p,0.).w);
  float layer=textureLod(track,p,0.).z;
  float now=layer==0.?scene:textureLod(actors,p,0.).w;
  bool skip=hold&&(layer==1.||layer==3.);
  float old=first?scene:textureLod(previous,p,0.).r;
  gl_FragColor=vec4(skip?old:mix(now,old,first?0.:weight),0.,0.,1.);
}
`,oe=d=>Object.fromEntries(Object.entries(d).map(([l,i])=>[l,{value:i}]));function ke(d){const l=(y=!1)=>new X(1,1,{count:3,type:$,depthBuffer:y,...y?{minFilter:Z,magFilter:Z}:{}}),i=l(!0),r=we();let t=l(),s=l(),h=0,C,D,b,g=!1;const[_,f,u]=i.textures,p=oe({paint:_,faces:f,tracks:u,room:null,roomND:null,lastLight:null,lastColour:null,phase:0,skipHand:new T,skipBody:new T,key:new he,skipShadow:0,pixel:new me,valid:0}),n=(y,M)=>new ae({vertexShader:ze,fragmentShader:y,uniforms:M,depthTest:!1,depthWrite:!1}),z=n(ge,p),L=n(Me,oe({actors:f,track:u,roomND:null,previous:null,weight:0,first:!0,hold:!0})),A=()=>new X(1,1,{type:$,depthBuffer:!1});let x,o,P=!1;function e(){x==null||x.dispose(),o==null||o.dispose(),x=o=null,P=!1}const a=new te,v=new T;function S(y,M,E,c,H,F,k,j){const m=d.r,R=y.tComp.value,{width:O,height:w}=R.image,V=be(c,M),G=c.Orrery_pose,B=!g||k||t.width!==O||t.height!==w||V!==C||D!==G||b!==M;B&&(h=0);for(const N of[i,t,s])N.setSize(O,w);const U=p.skipHand.value.fromArray(ee(c,"HAND")),W=p.skipBody.value.fromArray(ee(c,"PLAYER")),q=k?0:2*((.5+h*.754877666)%1-.5)/O,Y=k?0:2*((.5+h*.56984029)%1-.5)/w;v.set(U.x?0:q,U.x?0:Y,W.x?0:q,W.x?0:Y),r.pose(H,O/w,V,G,c.Orrery_HAND_NORMAL_CLAMP,v,B);const re=m.getRenderTarget(),ie=m.getClearAlpha(),se=m.autoClear;m.getClearColor(a);try{m.autoClear=!1,m.setRenderTarget(i),m.setClearColor(0,0),m.clear(),m.render(r.world,r.eye)}finally{m.setClearColor(a,ie),m.autoClear=se,m.setRenderTarget(re)}const J=F*Math.PI/720;p.key.value.set(.78*Math.sin(J)+.22,.8,.57-.45*Math.cos(J)).normalize(),p.pixel.value.set(1/O,1/w),p.valid.value=+!B,p.phase.value=h*2.399963,p.skipShadow.value=+c.Orrery_DISABLE_PLAYER_SCREEN_SPACE_SHADOWS,p.lastColour.value=t.texture,p.lastLight.value=t.textures[1],p.room.value=R,p.roomND.value=y.tND.value,E.call(d,z,s);let K=null;if(c.focusActive&&c.Focus_DOF&&!c.Focus_CAMERA_FOCUS_MODE){x??(x=A()),o??(o=A());const N=L.uniforms;N.roomND.value=y.tND.value,N.hold.value=c.Orrery_DOF_FOCUS_IGNORE_HAND_PARTICLE,N.weight.value=2**(-j*10/c.Focus_DOF_DEPTH_SMMOOTH_HALFLIFE),N.first.value=!P||k||b!==M,N.previous.value=x.texture,E.call(d,L,o);const le=x;x=o,o=le,P=!0,K=x.texture}else e();const ne=t;return t=s,s=ne,r.remember(),C=V,D=G,b=M,g=!k,h++,{colour:t.texture,nd:t.textures[2],plane:K,settings:c}}return{render:S,dispose(){e();for(const y of[z,L,t,s,i,r])y.dispose()}}}function De(d){let l,i,r;function t(){l==null||l.dispose(),l=i=r=null}return{begin(s,h,C,D,b){if(!s.enabled||!s.orreryActive||!d.params.enabled)return t();l??(l=ke(d)),i=[s,h,C,D,b]},get active(){return!!l},get lens(){return r},finish(s,h,C,D){const b=s.tComp.value,g=s.tND.value;r=l.render(s,h,C,...i);try{return s.tComp.value=r.colour,s.tND.value=r.nd,D()}finally{s.tComp.value=b,s.tND.value=g,r=null}},dispose:t}}export{be as handProjection,ee as omissions,De as orrery};
