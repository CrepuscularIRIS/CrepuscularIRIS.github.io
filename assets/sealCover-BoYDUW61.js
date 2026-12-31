const t=new WeakMap,a=e=>t.has(e);function s(e){t.set(e,(t.get(e)||0)+1);let o=!0;return()=>{if(!o)return;o=!1;const r=t.get(e)-1;r?t.set(e,r):t.delete(e)}}export{a,s as c};
