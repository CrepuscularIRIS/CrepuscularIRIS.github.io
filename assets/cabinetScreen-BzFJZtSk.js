import{Y as h,Z as b}from"./WorldCanvas-qLRqJGGg.js";import{aZ as k,a6 as x,V as p,a4 as S,v as F,w as M}from"./index-uakagQcP.js";import{gameScreen as T}from"./paint-fcBlfyEE.js";import"./react-three-fiber.esm-BHMV26Aa.js";import"./sceneHours-BmMCDglZ.js";import"./tick-BhLE0ifq.js";import"./filmGrade-C1JPi61_.js";import"./mats-CASEOOan.js";import"./RoundedBoxGeometry-BaviPh0Z.js";import"./surfaces-DGYyMNWg.js";import"./pbr-Boo_EEch.js";import"./texlocal-C_MLik4W.js";import"./decals-ByTVZ_BE.js";import"./sound-9-9IkfcM.js";import"./screens-B95SAzjM.js";function w(c,l){const{keys:t,declarations:u}=b({film:{Screen:c.film.Screen}}),e=T({seed:14,sky:["#3a2a24","#b05a3c"],service:!l}).clone(),r={uFilmTime:{value:0},uFilmCrouch:{value:0},uTexel:{value:new x(1/384,1/288)},tComp:{value:e}};r.uFaults={value:new p(-1,-1,-1)},r.uMarked={value:new p(-1,-1,-1)};for(const m of t)r[m]={value:0};const n=new S({uniforms:r,vertexShader:`varying vec2 vUv;
      void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,fragmentShader:`uniform sampler2D tComp;
      uniform vec2 uTexel;
      varying vec2 vUv;
      uniform vec3 uFaults,uMarked;
      ${u}
      vec3 grid(vec2 uv){
        vec2 cell=vec2(uv.x,1.-uv.y)*vec2(6.,3.);
        float site=floor(cell.x)+6.*floor(cell.y);
        bool fault=any(equal(uFaults,vec3(site)));
        bool picked=any(equal(uMarked,vec3(site)));
        vec2 p=abs(fract(cell)-.5);
        float edge=max(p.x,p.y);
        float bar=min(abs(p.y-.22),fault&&p.x<.16?1.:p.y);
        vec3 ink=picked?vec3(1.,.55,.1):vec3(.21,.91,.95);
        float line=(1.-smoothstep(.021,.042,bar))*(1.-smoothstep(.38,.4,p.x));
        if(edge>.46)return picked?ink:vec3(.021,.072,.11);
        return mix(vec3(.006,.017,.035),ink,line);
      }
      void main(){
        vec2 lens=screenLens(vUv);
        vec2 signal=screenSignal(lens);
        vec3 c=Screen_PIXELATED_SCREEN_SIZE>.5?screenCells(signal):filmTap(signal);
        if(uFaults.x>=0.)c=grid(vUv);
        c=screenRaster(c,vUv,signal);
        if(any(lessThan(lens,vec2(0.)))||any(greaterThan(lens,vec2(1.))))c=vec3(0.);
        gl_FragColor=vec4(c,1.);
      }`}),s=new F(new M(1.08,.32),n);return s.name="Winter tube",s.position.set(-3.85-.02,1.3,-1.15),s.rotation.set(-.35,Math.PI/2,0,"YXZ"),s.translateZ(.0035),{mesh:s,keys:t,uniforms:r,image:e}}function R(c,l,t,u){let e,r;const n=h();function s(d){const a=t.current??k.getState().looks["game-room-1"];if(a!==r&&n.apply(a),!(a!=null&&a.enabled)||!a.screenActive&&!n.uniforms.pressGain.value){r=null,e&&(e.mesh.visible=!1);return}e||(e=w(l,u),Object.assign(e.uniforms,n.uniforms),c.add(e.mesh)),e.mesh.visible=!0,e.uniforms.uFilmTime.value=d;const o=t.pixels,{uFaults:v,uMarked:g}=e.uniforms;o?v.value.fromArray(o.faults):v.value.setScalar(-1);const i=o==null?void 0:o.selected;if(g.value.set((i==null?void 0:i[0])??-1,(i==null?void 0:i[1])??-1,(i==null?void 0:i[2])??-1),r!==a){const y=a.screenActive?a:l.defaults;for(const f of e.keys)e.uniforms[f].value=Number(y[f]);r=a}}function m(){n.dispose(),e&&(e.mesh.removeFromParent(),e.mesh.geometry.dispose(),e.mesh.material.dispose(),e.image.dispose(),e=null,r=null)}return{tick:s,dispose:m}}export{R as cabinetScreen};
