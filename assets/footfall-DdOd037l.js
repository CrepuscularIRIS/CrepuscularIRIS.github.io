import{V as w,E as k,as as A,I as P,J as E}from"./index-CyMtLJRv.js";import{latticeCaster as W,walker as F}from"./lattice-CB7Bq9yk.js";import"./receiverVariants-Cn4CmRew.js";import"./directionalFootprint-Ep2aUA3I.js";function D(n){return n==="EP"?{position:[-5.53,1.46,-12.45],target:[-3.86,.57,-16.54],fov:58}:{position:[-1.27,2.96,2.75],target:[1.36,.1,-1.74],fov:72}}function I(n,t){if(!t.enabled||!t.footfallActive)return null;if(n==="EP")return t.latticeActive&&t.Lattice_SHADOW_QUALITY!==-1?null:{player:!1,reach:0,ink:t.Footfall_VANILLA_ENTITY_SHADOWS?t.Footfall_ink:0};const l=t.Footfall_RENDER_ENTITY_SHADOWS,c=t.latticeActive?t.Lattice_shadowDistance:128;return{player:l||t.Footfall_RENDER_PLAYER_SHADOWS,reach:l?c*t.Footfall_entityShadowDistanceMul:0,ink:0}}function L(){const n=new A({uniforms:{ink:{value:1}},vertexShader:`
      varying vec2 at;
      void main(){
        at=position.xy*2.;
        vec4 projected=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(position,1.);
        projected.z-=.0005;
        gl_Position=projected;
      }`,fragmentShader:`
      varying vec2 at;
      uniform float ink;
      float footShade(vec2 uv){
        float x=clamp(1.-dot(uv,uv),0.,1.);
        return x*x;
      }
      void main(){gl_FragColor=vec4(.015,.01,.025,footShade(at)*ink);}`,depthWrite:!1,transparent:!0,toneMapped:!1}),t=new P(new E(1.36,1.02),n,64);return t.frustumCulled=!1,t.name="footfall",t.raycast=()=>{},t}function z(n,t,l,c){let o,e,u="";const f=new w,S=new k().makeRotationX(-Math.PI/2),h=[];function v(){o==null||o.removeFromParent(),e==null||e.removeFromParent();for(const s of h)s.castShadow=!0;h.length=0}function x(){v();for(const s of[o,e])s&&(s.geometry.dispose(),s.material.dispose(),s.dispose());o=e=null,u&&c.invalidate(2),u=""}function _(s,g){const r=I(t,s);if(!r)return x();const i=l.pose();r.ink&&(e??(e=L()),e.material.uniforms.ink.value=r.ink,e.count=0);function y(a,m,M){!r.ink||e.count>=64||e.setMatrixAt(e.count++,S.setPosition(a,m+.012,M))}let d="active";n.traverseVisible(a=>{if(a.name.startsWith("npc:")&&r.ink&&(a.getWorldPosition(f),y(f.x,f.y,f.z)),!a.isMesh||!a.castShadow)return;const m=W(t,a);m!==1&&!(m===2&&t==="BL")||r.reach>0&&a.getWorldPosition(f).distanceToSquared(g.position)<=r.reach**2||(h.push(a),a.castShadow=!1,d+=","+a.id)});const p=l.eye;r.ink&&(i&&y(i.x,i.y-p,i.z),e.instanceMatrix.needsUpdate=!0,n.add(e),e.updateMatrixWorld(!0)),r.player&&i&&(o??(o=F()),o.scale.y=p/1.6,o.position.set(i.x,i.y-p,i.z),o.rotation.y=i.yaw,n.add(o),o.updateMatrixWorld(!0),d+="@"+[i.x,i.y,i.z,i.yaw,p].join(",")),u!==d&&c.invalidate(2),u=d}return{shot:D(t),begin:_,end:v,dispose:x}}export{I as casterPlan,z as footfall,D as footfallView};
