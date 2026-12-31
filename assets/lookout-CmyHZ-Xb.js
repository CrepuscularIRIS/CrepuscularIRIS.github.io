import{av as m,$ as x,d6 as b,G as p,o as h,O as g,a8 as w,a7 as G,bs as S,d4 as M}from"./index-B_hssQgy.js";const f="col = mix(col, uFog, f);",R=`
{
  vec2 relayOff=vWorld.xz-uRelaySource.xy;
  float relayDist=relayOff.x;
  float relayBank=smoothstep(.14,1.45,d)*(1.-smoothstep(2.7,7.0,abs(relayDist)));
  if(relayBank>0.0){
    float relayWidth=.097+.021*abs(relayDist);
    float relayFace=clamp(.67+n.x*2.85-.61*abs(n.z),.08,1.);
    float relaySpark=pow(relayFace,5.0);
    float relaySlope=relayOff.y-relayDist*uRelaySource.z+n.z*1.48;
    vec2 relayGap=abs(vec2(relaySlope)+vec2(1.,-1.)*uRelaySource.w);
    vec2 relayCore=exp(-relayGap*relayGap/(relayWidth*relayWidth));
    vec2 relayTail=exp(-relayGap*relayGap/(relayWidth*relayWidth*8.));
    vec2 relayEnergy=(relayCore*(.38+3.8*relaySpark)+relayTail*.20*relayFace)*uRelayGain*relayBank;
    col+=vec3(1.,.50,.13)*relayEnergy.x+vec3(1.,.80,.45)*relayEnergy.y;
  }
}
`;function k(r){if(!(typeof r!="string"||r.includes("uRelaySource")||r.split(f).length!==2||!["vec3 n","float d =","vWorld.xz"].every(a=>r.includes(a))))return`uniform vec4 uRelaySource;
uniform vec2 uRelayGain;
`+r.replace(f,R+f)}function d(r,a){if(r){const e=a<1?1-.81*Math.max(0,a):.19*Math.max(0,2-a);return[e,e]}return b.map(e=>Number(e[a]))}function B(r,a){var i,o;const e=(i=r.scene.getObjectByName("sea"))==null?void 0:i.material;if(!((o=e==null?void 0:e.uniforms)!=null&&o.uShallow))return;const n=e.fragmentShader,s=k(n);if(!s||e.uniforms.uRelaySource||e.uniforms.uRelayGain)return;const l={value:a?new m(-.7,-35.21,.04,.86):new m(7.1,-5.54,.137,.57)},t={value:new x};return e.uniforms.uRelaySource=l,e.uniforms.uRelayGain=t,e.fragmentShader=s,e.needsUpdate=!0,{expose(u){const[c,y]=d(a,u);t.value.x=c,t.value.y=y,e.uniformsNeedUpdate=!0},dispose(){e.uniforms.uRelaySource===l&&(delete e.uniforms.uRelayGain,delete e.uniforms.uRelaySource,e.fragmentShader===s&&(e.fragmentShader=n),e.needsUpdate=!0)}}}function O(r){var n;const a=r.scene.getObjectByName("keeper-lamp-halo"),e=(n=a==null?void 0:a.material)==null?void 0:n.opacity;return s=>{var l;(l=r.lampSpill)==null||l.call(r,s),e!==void 0&&(a.material.opacity=e*s)}}const v=[1.29,1.15,.996];function W(r){const a=r<1?0:1;return S.lerp(v[a],v[a+1],r-a)}function C(r){const a=new p;a.name="Sighting / brass shutter",a.position.set(-10,1.337,-35.3);const e=new h({color:12355672,emissive:11567178,emissiveIntensity:.24,roughness:.36,metalness:.53}),n=new h({color:2240569,emissive:1055009,emissiveIntensity:.26,metalness:.23,roughness:.7}),s=Array.from({length:6},(t,i)=>{const o=new p;o.name="Shutter / collar "+i;const u=.166+.006*(5-i),c=new g(new w(u,u,.074,36,1,!0),n);c.position.y=.037;const y=new g(new G(u,.0035,8,36).rotateX(Math.PI/2),e);return o.add(c,y),a.add(o),o});a.traverse(t=>{t.isMesh&&(t.userData.fieldTrace=t.userData.noCollide=!0,t.raycast=()=>{})});const l=O(r);return r.scene.add(a),{set(t){const i=W(t);s.forEach((u,c)=>{u.position.y=S.lerp(1.3,i,c/5)-a.position.y});const[o]=d(!0,t);l(o)},dispose(){l(1),a.removeFromParent(),a.traverse(t=>{var i;return(i=t.geometry)==null?void 0:i.dispose()}),e.dispose(),n.dispose()}}}function z(r,a){const e=a.kind==="hood",n=B(r,e),s=e?C(r):null;let l=-1;function t(){const o=e?[-11.44,1.56,-35.94]:[-4.73,3.39,-7.41+(l-2)*.201],u=e?[-2,.03,-35.21]:[5,.42,-6.69],c=e?39:36,y=Math.max(.5,Math.min(1,r.camera.aspect/1.38));r.frameLight({position:o,target:u,fov:2*Math.atan(Math.tan(c*Math.PI/360)/y)*180/Math.PI,clearCast:!0})}const i=M(r,t);return{lit:!!n,update(o){l!==o&&(l=o,n==null||n.expose(o),s==null||s.set(o),t())},dispose(){i(),s==null||s.dispose(),n==null||n.dispose(),r.frameLight(null)}}}function E(r,a,e){const n=r==="hood",[s,l]=d(n,a),t=i=>i===1?"▰▰▰":i===0?"▱▱▱":"▰▱▱";return n?[e("Open","全开"),e("Half","半掩"),e("Closed","全遮")][a]+"　A "+t(s)+"　B "+t(l):e("Palm","树干")+" "+(a+1)+"  /  5　A "+t(s)+"　B "+t(l)}export{v as a,C as b,d as c,E as d,W as h,O as l,B as r,z as s};
