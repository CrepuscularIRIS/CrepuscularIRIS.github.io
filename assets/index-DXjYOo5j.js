import{G as re,m as A,X as Lt,Z as at,a7 as ht,a5 as ve,a6 as T,ab as Ie,ac as ee,n as Se,U as fe,Q as be,i as Ot,S as Te,N as Nt,al as Bt,L as Kt,k as It,ad as Ue,y as yt,bV as Ut,af as bt,V as ce,h as et,ae as Pe,ag as $t,aq as _t,bg as D,a2 as qt,a3 as We,Y as Le,a8 as Gt,am as jt,aH as we,bW as Ht,bn as Xt,au as Wt,bX as dt,bY as Ve}from"./index-D6plwezN.js";import{r as G,b as Vt,c as Yt,i as vt,d as Zt,e as Qt,S as Jt}from"./tick-CSudgyGe.js";import{R as Z,S as Be,C as St,Z as I,M as Ye,a as Ze,c as ea,d as ta,s as Qe,b as aa,h as oa,e as sa,f as pt}from"./route-CAiWS2HW.js";import{paintCluster as na}from"./ctex-COpcMsSN.js";import"./texlocal-C-nOUxHy.js";import"./mats-DAXzXWmg.js";const ut=(7*Math.PI/6+.45)/(2*Math.PI);function ia(t){const e=new re;e.name="ride-sky";const s=new A(new Lt(900,32,16),G({uniforms:t,side:ht,depthWrite:!1,vertexShader:`
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          float c = cos(uHeading), s = sin(uHeading);
          vec3 p = vec3(c * position.x - s * position.z, position.y, s * position.x + c * position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
          gl_Position.z = gl_Position.w * 0.99999;
        }`,fragmentShader:`
        varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          float h = clamp(d.y, -0.2, 1.);
          // night: zenith navy, a violet band, a pink haze over the city; dusk: violet zenith over an orange afterglow
          vec3 zen = mix(vec3(.30, .22, .42), vec3(.02, .025, .07), uNight);
          // (dusk: the afterglow keeps to a low band; above it a dusky violet, not a sky-wide pink)
          vec3 mid = mix(vec3(.5, .37, .5), vec3(.10, .06, .17), uNight);
          vec3 hor = mix(vec3(1., .55, .32), vec3(.55, .2, .38), uNight);
          vec3 col = mix(hor, mid, smoothstep(0., mix(.1, .16, uNight), h));
          col = mix(col, zen, smoothstep(.12, .6, h));
          // stars (night only), twinkling slowly
          vec2 g = vec2(atan(d.z, d.x) * 120., asin(d.y) * 120.);
          vec2 cell = floor(g);
          float st = hash12(cell);
          vec2 f = fract(g) - .5 - (vec2(hash12(cell + 7.), hash12(cell + 3.)) - .5) * .6;
          float star = step(.985, st) * smoothstep(.12, 0., length(f)) * (.6 + .4 * sin(uT * (1. + st * 3.) + st * 40.));
          col += vec3(.85, .9, 1.) * star * smoothstep(.08, .3, h) * uNight * (1. - uRain * .8);
          // the paper moon: ahead-left and high; a soft disc with a folded-paper crease and a halo
          vec3 md = normalize(vec3(-.42, .38, -.82));
          float a = acos(clamp(dot(d, md), -1., 1.));
          float disc = smoothstep(.062, .056, a);
          vec3 tang = normalize(cross(md, vec3(0., 1., 0.)));
          float crease = abs(dot(d - md, tang));
          vec3 paper = vec3(1., .93, .8) * (.92 + .08 * smoothstep(.0, .012, crease)) * (.85 + .15 * hash12(floor(d.xy * 900.)));
          float halo = exp(-a * 9.) * .35 + exp(-a * 30.) * .4;
          float moonOn = mix(.35, 1., uNight) * (1. - uRain * .6);
          col = mix(col, paper, disc * moonOn) + vec3(.9, .75, .7) * halo * moonOn * .6;
          // clouds lit from below by the city: thin bands drifting (value noise: the raw cells were 24 x 6 degree
          // rectangles, read as pink panels hung in the sky, twice as bright in the rain)
          vec2 cq = vec2(g.x * .02 + uT * .01, g.y * .08), ci = floor(cq), cf = fract(cq);
          cf = cf * cf * (3. - 2. * cf);
          float cn = mix(mix(hash12(ci), hash12(ci + vec2(1., 0.)), cf.x), mix(hash12(ci + vec2(0., 1.)), hash12(ci + vec2(1., 1.)), cf.x), cf.y);
          float cl = smoothstep(.5, .85, cn) * smoothstep(.0, .1, h) * (1. - smoothstep(.25, .5, h));
          col += vec3(.35, .12, .28) * cl * .25 * (1. + uRain);
          gl_FragColor = lin(col);
        }`}));s.renderOrder=-10,e.add(s);const o=new A(new at(650,650,260,96,1,!0),G({uniforms:t,side:ht,transparent:!0,depthWrite:!1,vertexShader:`
        varying vec2 vUv;
        varying float vY;
        void main() {
          vUv = uv;
          vY = position.y + 130. - 40.;
          float c = cos(uHeading), s = sin(uHeading);
          vec3 p = vec3(c * position.x - s * position.z, position.y + 90., s * position.x + c * position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
        }`,fragmentShader:`
        varying vec2 vUv;
        varying float vY;
        void main() {
          float u = vUv.x * 900.;
          float col = floor(u / 3.);
          float wcol = floor(u / 9.);
          // two layers of towers: far (pale) and nearer (darker, taller)
          float h1 = 14. + 42. * pow(hash11(wcol * 1.7), 2.2) + 26. * step(.93, hash11(wcol * 3.1));
          float h2 = 8. + 26. * pow(hash11(floor(u / 6.) * 2.3 + 11.), 2.);
          // the downtown peak ahead-left over the bridge (where Kouka says to look), with open sky either side of it:
          // neon-zenith layout.js's far-shore ridge (MIT), h += ridge^2 * range, on the ring's periodic angle
          float d1 = abs(fract((wcol + .5) / 100. - ${ut.toFixed(4)} + .5) - .5);
          float d2 = abs(fract((floor(u / 6.) + .5) / 150. - ${ut.toFixed(4)} + .5) - .5);
          float r1 = max(0., 1. - d1 / .045), r2 = max(0., 1. - d2 / .05);
          float open1 = smoothstep(.045, .065, d1) * (1. - smoothstep(.08, .14, d1));
          float open2 = smoothstep(.05, .07, d2) * (1. - smoothstep(.085, .14, d2));
          h1 = h1 * (1. - .6 * open1) + r1 * r1 * 120. * (.55 + .45 * hash11(wcol * 5.3));
          h2 = h2 * (1. - .6 * open2) + r2 * r2 * 40. * (.5 + .5 * hash11(floor(u / 6.) * 3.7));
          float y = vY;
          float in1 = step(y, h1);
          float in2 = step(y, h2);
          if (in1 + in2 < .5) {
            // haze above the city glows near the horizon
            float glow = exp(-max(y, 0.) / 35.) * mix(.25, .5, uNight);
            gl_FragColor = vec4(lin(mix(vec3(1., .6, .4), vec3(.75, .3, .55), uNight)).rgb, glow * .55);
            return;
          }
          vec3 body = in2 > .5 ? vec3(.03, .025, .06) : vec3(.07, .05, .11);
          body = mix(body * 2.2 + vec3(.12, .08, .1), body, uNight);
          // windows: a grid, lit at random, warm or cool
          vec2 wg = vec2(u * 1.4, y * .9);
          vec2 cell = floor(wg);
          float lit = step(mix(.9, .72, uNight), hash12(cell + (in2 > .5 ? 50. : 0.)));
          vec2 wf = fract(wg);
          float win = step(.25, wf.x) * step(wf.x, .75) * step(.3, wf.y) * step(wf.y, .7);
          vec3 wc = mix(vec3(1., .78, .5), vec3(.6, .8, 1.), step(.6, hash12(cell * 1.3)));
          vec3 c = body + wc * win * lit * .8 * (in2 > .5 ? .6 : 1.);
          // red beacons blink on the tallest
          float top = in2 > .5 ? h2 : h1;
          float beacon = step(top - 1.2, y) * step(.5, fract(uT * .5 + hash11(wcol))) * step(42., top) * step(abs(fract(u / 9.) - .5), .12);
          c += vec3(1., .1, .08) * beacon * 2.;
          // the haze in front of the far towers
          c = mix(c, mix(vec3(.9, .55, .45), vec3(.42, .2, .38), uNight), .35 * exp(-max(y, 0.) / 60.));
          gl_FragColor = lin(c);
        }`}));return o.renderOrder=-9,e.add(o),e}const ke={mid:-3.6,far:-7.2,oncoming:[-12.2,-15.8,-19.2],parapet:4.6,median:-9.8},ie=32,ye=760,ze=14;function ra(t,e,s=190){const o=new Se(e-t,ye,1,s);return o.rotateX(-Math.PI/2),o.translate((t+e)/2,0,ze-ye/2),o}function la(t){const e=new re;e.name="ride-road";const s=new A(ra(-22,5.2),G({uniforms:t,vertexShader:`
        varying vec3 vP;
        varying float vS;
        void main() {
          vS = uD - position.z;
          vec3 p = bend(position);
          vP = position;
          vec4 mv = modelViewMatrix * vec4(p, 1.);
          gl_Position = projectionMatrix * mv;
        }`,fragmentShader:`
        varying vec3 vP;
        varying float vS;
        float band(float x, float a, float b) { return step(a, x) * step(x, b); }
        void main() {
          float x = vP.x, s = vS, a = max(-vP.z, 0.);
          float tun = inTunnel(s), bri = onBridge(s);
          // asphalt: dark, fine grain, darker in the wheel tracks
          float grain = hash12(floor(vec2(x * 18., s * 18.))) * .05;
          vec3 col = vec3(.055, .05, .07) + grain;
          col *= 1. - .25 * (exp(-pow((x - .8) * 2.2, 2.)) + exp(-pow((x + .8) * 2.2, 2.)));
          // edge lines (solid) and lane dashes (4.5 m in 12 m)
          float line = band(x, -9.15, -8.98) + band(x, 1.8, 1.95) + band(x, -10.9, -10.75) + band(x, -20.9, -20.75);
          float dash = (band(x, -1.88, -1.72) + band(x, -5.48, -5.32) + band(x, -14.08, -13.92) + band(x, -17.58, -17.42)) * step(fract(s / 12.), .38);
          float paint = clamp(line + dash, 0., 1.);
          // the median and the shoulder are rougher concrete
          col *= mix(1., 1.25, band(x, -10.2, -9.4) + band(x, 1.95, 4.4) * .5);
          // light: lamp pools every 32 m (pink-white), the tunnel's sodium bands, our headlights
          float lp = mod(s, ${ie}.), lq = mod(s + 16., ${ie}.);
          float poolR = exp(-pow((lp - 2.) / 9., 2.)) * exp(-pow((x - 1.5) / 6., 2.));
          float poolL = exp(-pow((lq - 2.) / 9., 2.)) * exp(-pow((x + 7.2) / 6.5, 2.));
          vec3 lamp = vec3(1., .72, .8) * (poolR + poolL) * (1. - tun) * .55;
          float sod = exp(-pow((mod(s, 8.) - 4.) / 2.2, 2.)) * tun;
          lamp += vec3(1., .55, .18) * (.25 + .5 * sod) * tun;
          // headlights: a warm fan ahead of the car in our lane
          float fan = smoothstep(2.5, 6., a) * exp(-pow(max(a - 14., 0.) / 26., 2.)) * exp(-pow(x / (1.2 + a * .07), 2.));
          lamp += vec3(1., .93, .8) * fan * uHead * (.55 - .3 * tun);
          col += col * lamp * 6. + lamp * .05;
          // the paint is lit like the asphalt but by a gain that saturates: under a lamp or the headlights a line is a
          // pale stripe, not a white bloom (a straight lit gain on near-white paint blew out to a pink-white halo)
          float gain = 1. + 6. * dot(lamp, vec3(.3, .5, .2));
          col = mix(col, vec3(.8, .75, .76) * (.3 + .45 * gain / (1. + .45 * gain)) + lamp * .03, paint * .85);
          // wet: reflections stretched toward the eye (lamp heads, the tail lamps ahead, the neon of the canyon)
          float wet = .22 + .78 * uRain; // dry road a faint sheen, the rain takes it to full
          float refR = exp(-pow((x - 2.3) / .35, 2.)) * exp(-pow((lp - 1.) / 14., 2.)) * smoothstep(0., 30., a);
          float refL = exp(-pow((x + 7.2) / .35, 2.)) * exp(-pow((lq - 1.) / 14., 2.)) * smoothstep(0., 30., a);
          vec3 refl = vec3(1., .75, .85) * (refR + refL) * (1. - tun);
          float tail = (exp(-pow((x - .75) / .18, 2.)) + exp(-pow((x + .45) / .18, 2.))) * smoothstep(17., 13., a) * smoothstep(2., 9., a);
          refl += vec3(1., .12, .15) * tail * .9;
          refl += vec3(1., .5, .15) * sod * exp(-pow((x + 3.) / 7., 2.)) * .4;
          // the canyon's neon smeared on the wet road near the barriers
          float neon = (1. - tun) * (1. - bri) * (exp(-pow((x + 8.4) / 1.2, 2.)) + exp(-pow((x - 3.6) / 1.2, 2.))) * .3 * step(.45, hash11(floor(s / 18.))) * smoothstep(4., 40., a);
          float hue = hash11(floor(s / 18.));
          vec3 nc = mix(vec3(1., .2, .75), vec3(.2, .85, 1.), step(.5, hue));
          refl += nc * neon;
          col += refl * wet * .9;
          // puddle sparkle under rain
          col += vec3(.7, .7, .9) * step(.995, hash12(floor(vec2(x * 6., s * 3. - uT * 2.)))) * uRain * .5;
          float d = length(vec3(vP.x, 1.2, vP.z));
          col = mix(col, uFogColor, fogOf(d));
          gl_FragColor = lin(col);
        }`}));s.name="ride-road-deck",e.add(s);const o=new ve,r=[],n=[],i=(h,c,m,w)=>{for(let f=0;f<190;f++){const v=ze-ye*f/190,p=ze-ye*(f+1)/190;r.push(h,c,v,h,m,v,h,c,p,h,m,v,h,m,p,h,c,p);for(let g=0;g<6;g++)n.push(w)}},a=(h,c,m,w)=>{for(let f=0;f<190;f++){const v=ze-ye*f/190,p=ze-ye*(f+1)/190;r.push(h,m,v,c,m,v,h,m,p,c,m,v,c,m,p,h,m,p);for(let g=0;g<6;g++)n.push(w)}};i(-9.4,0,.85,0),i(-10.2,0,.85,0),a(-10.2,-9.4,.85,1),i(4.4,0,1.15,2),a(4.4,4.9,1.15,3),i(4.9,-1.2,1.15,2),i(-22,-1.2,.9,2),i(5.2,-1.4,0,4),o.setAttribute("position",new T(r,3)),o.setAttribute("kind",new T(n,1));const l=new A(o,G({uniforms:t,side:fe,vertexShader:`
        attribute float kind;
        varying vec3 vP;
        varying float vS, vK;
        void main() {
          vS = uD - position.z; vK = kind; vP = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(position), 1.);
        }`,fragmentShader:`
        varying vec3 vP;
        varying float vS, vK;
        void main() {
          float tun = inTunnel(vS);
          // by day warm-grey concrete in the low sun (it read as one more violet-grey slab beside the car)
          vec3 c = mix(vec3(.25, .21, .2), vec3(.16, .13, .18), uNight);
          c *= .7 + .3 * hash12(floor(vec2(vS * 2., vP.y * 6.)));
          // pink rim of the lamps along the top
          c += vec3(.5, .25, .4) * smoothstep(.6, .85, vP.y) * (1. - tun) * mix(.2, .5, uNight);
          c = mix(c, vec3(.32, .2, .12), tun * .6);
          // joints every 4 m
          c *= .8 + .2 * step(.04, fract(vS / 4.));
          // blue marker lamps on the median every 12 m, and the parapet's lit rail
          float mk = step(abs(vK) , .5) * smoothstep(.25, 0., length(vec2((fract(vS / 12.) - .5) * 12., vP.y - .55))) ;
          c += vec3(.3, .6, 1.) * mk * 3.;
          float rail = step(2.5, vK) * step(vK, 3.5);
          c = mix(c, vec3(1., .75, .85) * (1. - tun * .5), rail * .6);
          c = mix(c, uFogColor, fogOf(length(vP.xz)));
          gl_FragColor = lin(c);
        }`}));return l.name="ride-barriers",e.add(l),e}function ca(t){const e=[],s=(h,c,m,w,d,f,v)=>{const p=new be(h,c,m);p.translate(w,d,f),p.setAttribute("glow",new T(new Array(p.attributes.position.count).fill(v),1)),p.deleteAttribute("uv"),e.push(p)};s(.22,10,.22,0,5,0,0),s(2.8,.14,.14,-1.4,9.8,0,0),s(.9,.12,.38,-2.6,9.68,0,1);const o=ot(e),r=Math.ceil(760/ie),n=r*2,i=new Ie;i.index=o.index;for(const h of Object.keys(o.attributes))i.setAttribute(h,o.attributes[h]);const a=new Float32Array(n*3);for(let h=0;h<r;h++)a.set([ke.parapet+.2,-h*ie+2,1],h*3),a.set([ke.median,-h*ie-14,-1],(r+h)*3);i.setAttribute("slot",new ee(a,3)),i.instanceCount=n;const l=new A(i,G({uniforms:t,vertexShader:`
        attribute float glow;
        attribute vec3 slot;
        varying float vGlow, vS;
        varying vec3 vP;
        void main() {
          vec3 p = position;
          p.x *= slot.z;
          float z = wrapZ(slot.y, ${r*ie}., 14.);
          float s = uD - z;
          float hide = nearTunnel(s, 6.);
          p.y -= hide * 40.;
          p.x += slot.x; p.z += z;
          vGlow = glow; vS = s; vP = p;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
        }`,fragmentShader:`
        varying float vGlow, vS;
        varying vec3 vP;
        void main() {
          vec3 c = mix(vec3(.08, .07, .1), vec3(1., .85, .9) * 2.2, vGlow);
          c += vec3(.4, .2, .35) * smoothstep(8., 10., vP.y) * (1. - vGlow) * .3;
          c = mix(c, uFogColor, fogOf(length(vP)) * (1. - vGlow * .5));
          gl_FragColor = lin(c);
        }`}));return l.name="ride-lamps",l}function ot(t){const e=Object.keys(t[0].attributes),s=new ve;let o=0;const r=[],n=Object.fromEntries(e.map(i=>[i,[]]));for(const i of t){const a=i;for(const l of e)n[l].push(...a.attributes[l].array);if(a.index)for(const l of a.index.array)r.push(l+o);else for(let l=0;l<a.attributes.position.count;l++)r.push(l+o);o+=a.attributes.position.count}for(const i of e)s.setAttribute(i,new T(n[i],t[0].attributes[i].itemSize));return s.setIndex(r),s}const ge={GLASS:1,OFFICE:3};function fa(t){let e=t>>>0;return function(){e=e+1831565813>>>0;let o=e;return o=Math.imul(o^o>>>15,o|1),o^=o+Math.imul(o^o>>>7,o|61),((o^o>>>14)>>>0)/4294967296}}const b=(t,e,s)=>e+(s-e)*t();function ha(t,e){for(let s=e.length-1;s>0;s--){const o=Math.floor(t()*(s+1));[e[s],e[o]]=[e[o],e[s]]}return e}const da=(t,e=0)=>fa(Math.floor(t*2**31)^e*2654435761),Q=(t,e,s,o,r,n,i={})=>({x:t,z:e,w:s,d:o,y0:r,y1:n,...i}),O=(t,e,s,o,r,n,i,a={})=>({x:t,z:e,w:s,d:o,y0:r,y1:n,kind:i,feat:!0,...a});function Ke(t,e=.6,s=.7){return O(t.x,t.z,t.w+e*2,t.d+e*2,t.y1-s,t.y1,"clad")}function xe(t,e,s,o){const r=t(),n=e.y1;if(r<.3){const i=b(t,9,o?26:16),a=Math.min(1.6,e.w*.08);for(const[l,h]of[[-1,-1],[1,-1],[-1,1],[1,1]])s.push(O(e.x+l*(e.w/2-a/2),e.z+h*(e.d/2-a/2),a,a,n,n+i,"clad"));s.push(O(e.x,e.z-e.d/2+a/2,e.w,a,n+i-1.4,n+i,"led")),s.push(O(e.x,e.z+e.d/2-a/2,e.w,a,n+i-1.4,n+i,"led")),s.push(O(e.x-e.w/2+a/2,e.z,a,e.d-2*a,n+i-1.4,n+i,"led")),s.push(O(e.x+e.w/2-a/2,e.z,a,e.d-2*a,n+i-1.4,n+i,"led")),s.push(O(e.x,e.z,e.w*.45,e.d*.45,n,n+b(t,4,7),"plant"))}else if(r<.55){const i=b(t,6,9);s.push(O(e.x,e.z,e.w-1.2,e.d-1.2,n,n+i,"louvre"));const a=b(t,.62,.8);s.push(O(e.x,e.z,e.w*a,e.d*a,n+i,n+i+b(t,8,o?22:12),"led"))}else if(r<.8){let i=e.w,a=e.d,l=n;const h=2+Math.floor(t()*2);for(let c=0;c<h;c++){i*=b(t,.68,.82),a*=b(t,.68,.82);const m=b(t,5,10);s.push(O(e.x,e.z,i,a,l,l+m,c===h-1?"led":"louvre")),l+=m}}else s.push(Ke(e,.5,.9)),s.push(O(e.x+b(t,-.15,.15)*e.w,e.z+b(t,-.15,.15)*e.d,e.w*b(t,.3,.5),e.d*b(t,.3,.5),n,n+b(t,4,8),"plant"));o&&t()<.75&&s.push(O(e.x,e.z,1.6,1.6,n,n+b(t,24,70),"clad",{mast:!0}))}function va(t,e,s,o){const{x:r,z:n,w:i,d:a}=e,l=[Q(r,n,i,a,0,o)],h=t(),c=s>300,m=Math.max(i,a)>46,w=i>=a;if(h<.24||h<.4&&!m){const d=Math.min(i,a)*b(t,.55,.8);let f=Math.min(i-4,d*b(t,.9,1.3)),v=Math.min(a-4,d),p=o;const g=s>400?3:s>200?2:1,S=b(t,-.12,.12)*(i-f),z=b(t,-.12,.12)*(a-v);for(let y=0;y<g;y++){const u=y===g-1?s:p+(s-p)*b(t,.45,.65),M=Q(r+S,n+z,f,v,p,u);l.push(M),y<g-1?(t()<.6&&(M.y1=u-b(t,4,7),l.push(O(M.x,M.z,f-.8,v-.8,M.y1,u,"louvre"))),l.push(Ke({...M,y1:u},.8,.9))):xe(t,M,l,c),p=u,f*=b(t,.7,.86),v*=b(t,.7,.86)}}else if(h<.5){const d=s>380?5:s>200?4:3;let f=o;const v=s-o;for(let p=0;p<d;p++){const g=p===d-1?s-f:v/d*b(t,.8,1.2),S=Math.min(i-2,i*b(t,.5,.82)),z=Math.min(a-2,a*b(t,.5,.82)),y=b(t,-1,1)*Math.max(0,(i-S)/2-1),u=b(t,-1,1)*Math.max(0,(a-z)/2-1),M=Q(r+y,n+u,S,z,f,f+g,{style:p%2?ge.OFFICE:ge.GLASS});if(l.push(M),p<d-1&&t()<.55){const F=b(t,4.5,8);M.y1-=F,l.push(O(M.x,M.z,S*.55,z*.55,M.y1,M.y1+F,t()<.5?"louvre":void 0,{style:ge.GLASS}))}l.push(Ke(M,.4,.8)),p===d-1&&xe(t,M,l,c),f+=g}}else if(h<.7&&m){const d=w?i:a,f=w?a:i,v=Math.max(9,d*b(t,.14,.22)),p=(d-v)/2-2,g=Math.min(f-4,p*b(t,.8,1.2)),S=s*b(t,.78,.95),z=B=>w?[r+B*(v/2+p/2),n]:[r,n+B*(v/2+p/2)],[y,u]=z(-1),[M,F]=z(1),U=Q(y,u,w?p:g,w?g:p,o,s),q=Q(M,F,w?g:p,w?g:p,o,S,{style:ge.GLASS});l.push(U,q);const $=1+Math.floor(t()*3);for(let B=0;B<$;B++){const j=o+(S-o)*b(t,.3,.85),se=b(t,7,11),ne=b(t,5,8);l.push(O(r,n,w?v+2:se,w?se:v+2,j,j+ne,void 0,{style:ge.GLASS})),l.push(O(r,n,w?v+2.4:se+.8,w?se+.8:v+2.4,j-.8,j,"clad"))}xe(t,U,l,c),xe(t,q,l,c&&S>300)}else if(h<.85){const d=w?i-6:a-6,f=Math.min((w?a:i)-6,b(t,18,28)),v=Q(r,n,w?d:f,w?f:d,o,s);l.push(v);const p=b(t,3.6,6.2),g=b(t,.7,1.4),S=Math.floor(d/p);for(let z=0;z<=S;z++){const y=-d/2+(d-S*p)/2+z*p;for(const u of[-1,1])w?l.push(O(r+y,n+u*(f/2+g/2),.45,g,o+2,s-1.5,"clad")):l.push(O(r+u*(f/2+g/2),n+y,g,.45,o+2,s-1.5,"clad"))}xe(t,v,l,c)}else{const d=Math.min(i,a)*b(t,.42,.55),f=Q(r,n,d,d,o,s);l.push(f);const v=ha(t,[[1,0],[-1,0],[0,1],[0,-1]]).slice(0,2+Math.floor(t()*3));for(const[p,g]of v){const S=(p?i:a)/2-2,z=S-d/2;if(z<6)continue;const y=d*b(t,.55,.8),u=o+(s-o)*b(t,.3,.7),M=Q(r+p*(d/2+z/2),n+g*(d/2+z/2),p?z:y,g?z:y,o,u,{feat:!0,style:ge.OFFICE});l.push(M,Ke(M,.4,.8))}xe(t,f,l,c)}return l}function pa(t,e,s,o,r,n,i){const a=[Q(e,s,o,r,0,n)],l=t();return l<.35&&n>60?(a[0].y1=n*b(t,.55,.75),a.push(Q(e+b(t,-.15,.15)*o,s+b(t,-.15,.15)*r,o*b(t,.55,.8),r*b(t,.55,.8),a[0].y1,n))):l<.5&&n>80&&a.push(Q(e,s,o*.7,r*.7,n,n+b(t,8,30),{feat:!0,kind:"led"})),a}function ua(t,e=-46){const s=t.h-e,o=da(t.seed,71+t.row),n=(t.row>=2?pa(o,0,0,t.w,t.d,s):va(o,{x:0,z:0,w:t.w,d:t.d},s,Math.min(12,s*.12))).filter(c=>[c.x,c.z,c.w,c.d,c.y0,c.y1].every(Number.isFinite)&&c.w>.05&&c.d>.05&&c.y1-c.y0>.05),i=n.filter(c=>!c.feat),a=n.filter(c=>c.feat),l=t.row>=2?2:t.row===1?10:12,h=a.length<=l?a:[...a.slice(0,Math.floor(l/2)),...a.slice(-Math.ceil(l/2))];return[...i,...h]}function ma(t,e=-46){return t.flatMap(s=>ua(s,e).map(o=>({parent:s,block:o})))}const st=720,Mt=40,J=-46,oe=170,wa=150,ga=.6,he=5;function xa(t){let e=t>>>0;return()=>{e=e+1831565813>>>0;let s=e;return s=Math.imul(s^s>>>15,s|1),s^=s+Math.imul(s^s>>>7,s|61),((s^s>>>14)>>>0)/4294967296}}const ya=[{face:9.5,side:1,w:[9,18],d:[10,22],h:[22,95],row:0},{face:34,side:1,w:[12,26],d:[14,30],h:[45,170],row:1},{face:-25,side:-1,w:[9,18],d:[10,22],h:[22,95],row:0},{face:-52,side:-1,w:[12,26],d:[14,30],h:[45,170],row:1},{face:92,side:1,w:[20,34],d:[18,34],h:[80,205],row:2},{face:-112,side:-1,w:[20,34],d:[18,34],h:[80,205],row:2}];function ba(t){const e=xa(20261020),s=[],o=[];for(const r of ya){if(r.row===1&&!t.midRow||r.row===2&&!t.farRow)continue;let n=0;for(;n<st-8;){const i=r.w[0]+e()*(r.w[1]-r.w[0]),a=r.d[0]+e()*(r.d[1]-r.d[0]),l=r.h[0]+Math.pow(e(),1.6)*(r.h[1]-r.h[0]),h=r.row===2?10+e()*14:1.5+e()*(r.row?10:5),c=r.face+r.side*(a/2+e()*(r.row?14:3)),m=-(n+i/2);if(s.push({x:c,z:m,w:a,d:i,h:l,seed:e(),row:r.row,side:r.side}),r.row===0&&t.signs&&e()<.62){const w=1+(e()<.3?1:0);for(let d=0;d<w;d++){const f=c-r.side*(a/2)-r.side*1.1;o.push({x:f,z:m+i/2-.5-d*(i-1),y:7+e()*14,cell:Math.floor(e()*16),seed:e(),side:r.side})}}n+=i+h}}return{towers:s,signs:o}}function Sa(t){const e={value:0};if(!t)return{a:null,m:null,ready:e,textures:[]};const s=new Ot;let o=2;const r=()=>{--o===0&&(e.value=1)},n=l=>{o=-1,console.warn("ride facade texture failed; procedural fallback retained",l)},i=s.load(new URL("./places/ride/facades_albedo.webp",document.baseURI).href,r,void 0,n),a=s.load(new URL("./places/ride/facades_mask.webp",document.baseURI).href,r,void 0,n);for(const[l,h]of[[i,Te],[a,Nt]])l.colorSpace=h,l.wrapS=l.wrapT=Bt,l.minFilter=Kt,l.magFilter=It,l.anisotropy=4,l.flipY=!1,l.generateMipmaps=!0;return{a:i,m:a,ready:e,textures:[i,a]}}function Ma(t,e,{facades:s=!0}={}){const o=new be(1,1,1);o.translate(0,.5,0);const r=new Ie;r.index=o.index,r.setAttribute("position",o.attributes.position),r.setAttribute("normal",o.attributes.normal);const n=ma(e.towers,J),i=Sa(s),a=n.length,l=new Float32Array(a*4),h=new Float32Array(a*4),c=new Float32Array(a*4),m=new Float32Array(a*4),w={clad:1,louvre:2,led:3,plant:4};n.forEach(({parent:f,block:v},p)=>{l.set([f.x,f.z,f.w,f.d],p*4),h.set([f.h,f.seed,f.row,f.side],p*4),c.set([v.x,v.z,v.y0,v.y1],p*4),m.set([v.w,v.d,w[v.kind]||0,v.feat?1:0],p*4)}),r.setAttribute("aBox",new ee(l,4)),r.setAttribute("aMeta",new ee(h,4)),r.setAttribute("aMass",new ee(c,4)),r.setAttribute("aSize",new ee(m,4)),r.instanceCount=a;const d=new A(r,G({uniforms:{...t,uFacadeA:{value:i.a},uFacadeM:{value:i.m},uFacadeReady:i.ready},vertexShader:`
        attribute vec4 aBox;
        attribute vec4 aMeta;
        attribute vec4 aMass;
        attribute vec4 aSize;
        varying vec3 vP, vN, vL;
        varying float vSeed, vH, vS, vRow, vKind, vTop, vFeat, vShore;
        void main() {
          float h = aMeta.x, seed = aMeta.y, row = aMeta.z, side = aMeta.w;
          float zc = wrapZ(aBox.y, ${st}., ${Mt}.);
          float s = uD - zc;
          float bri = onBridge(s);
          float ms = mainStreet(s);
          // the far-shore district: right-hand back rows step out and sink only partway (their feet under the shore)
          float shore = step(.5, row) * step(0., side) * step(hash11(seed * 61.), ${ga});
          float x = aBox.x - side * ms * (row < .5 ? 2.5 : 10.) + shore * bri * ${wa}.;
          float hh = h * (1. - .25 * ms * max(0., 1. - row));
          float hs = (hh - ${J}.) / (h - ${J}.);
          float bh = aMass.w - aMass.z;
          vec3 p = position * vec3(aSize.x, bh * hs, aSize.y);
          p.y += ${J}. + aMass.z * hs;
          p.y -= bri * mix(hh + 120., hh * .5 + 10., shore); // the terrace (buildShore) hides the feet
          vShore = shore * bri;
          p.x += x + aMass.x;
          p.z += zc + aMass.y;
          vL = vec3(aMass.x + position.x * aSize.x, ${J}. + (aMass.z + position.y * bh) * hs, aMass.y + position.z * aSize.y);
          vN = normal;
          vSeed = floor(seed * 4096.) / 4096.;
          vH = hh;
          vTop = ${J}. + aMass.w * hs;
          vS = s;
          vRow = row;
          vKind = aSize.z;
          vFeat = aSize.w;
          vP = p;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
        }`,fragmentShader:`
        uniform sampler2D uFacadeA;
        uniform sampler2D uFacadeM;
        uniform float uFacadeReady;
        varying vec3 vP, vN, vL;
        varying float vSeed, vH, vS, vRow, vKind, vTop, vFeat, vShore;
        void main() {
          // a per-tower constant arrives through interpolation with a tiny error that the window hashes blow up: a
          // window whose hash sat near the lit threshold came out as per-pixel snow. Snapped back to its grid it is exact.
          float SEED = floor(vSeed * 4096. + .5) / 4096.;
          float side = abs(vN.x) > .5 ? 1. : 0.;
          float top = vN.y > .5 ? 1. : 0.;
          // facade coordinate across (u) and up (v)
          float u = side > .5 ? vL.z : vL.x;
          float v = vL.y;
          vec3 base = mix(vec3(.07, .06, .1), vec3(.13, .1, .15), hash11(SEED * 13.));
          // dusk: the walls take the low afterglow from ahead-left (the right-hand walls and the roofs catch it, the
          // faces toward the car stay in shade), so the near facades read darker than the haze behind them
          // (a low amber sun, strong enough that lit and shaded walls part: the shade keeps a cool sky fill, the lit
          // walls go warm-neutral instead of the shared violet-grey)
          vec3 sunL = normalize(vec3(-.55, .3, -.78));
          float sun = max(dot(vN, sunL), 0.) + .3 * top;
          vec3 dusk = base * .85 + vec3(.02, .025, .045) + vec3(.62, .42, .24) * sun;
          base = mix(dusk, base, uNight);
          // neon-zenith feature blocks: cladding, mechanical louvres, lit crowns and roof plant stay window-free.
          if (vKind > .5) {
            vec3 c = base * .58;
            if (vKind < 1.5) c = base * .52 + vec3(.025, .03, .04) * sun;
            else if (vKind < 2.5) {
              float fw = clamp(1.2 - 2. * fwidth(v / 1.2), 0., 1.);
              float slat = mix(.25, smoothstep(.24, .08, abs(fract(v / 1.2) - .5)), fw);
              c = base * (.32 + .42 * slat);
            } else if (vKind < 3.5) {
              float panel = step(.12, fract(u / 2.4)) * step(.18, fract(v / 1.6));
              vec3 cc = mix(vec3(1., .25, .65), vec3(.25, .8, 1.), step(.5, hash11(SEED * 17.)));
              c = base * .25 + cc * (.12 + .48 * panel) * mix(.4, 1.1, uNight);
            } else {
              c = base * .82 + vec3(.035, .04, .045) * sun;
              c += top * step(.78, hash11(SEED * 53.)) * vec3(1., .08, .03);
            }
            float d = length(vP);
            c = mix(c, uFogColor, fogOf(d));
            float air = (1. - uNight) * (1. - exp(-d / 240.)) * (.5 + .25 * vRow);
            c = mix(c, vec3(.66, .53, .5), air);
            gl_FragColor = lin(c);
            return;
          }
          // floors 3.4 m, bays 1.7 m between piers; windows lit by building, floor and bay, mostly warm
          vec2 g = vec2(u / 1.7, v / 3.4);
          vec2 cell = floor(g);
          vec2 f = fract(g);
          // past a few pixels a bay the panes and their on/off pattern blur to their average (no sparkle in the distance)
          vec2 fw = fwidth(g);
          float aa = clamp(1.6 - 2.4 * max(fw.x, fw.y), 0., 1.);
          float pane = mix(.33, step(.16, f.x) * step(f.x, .84) * step(.3, f.y) * step(f.y, .78), aa);
          float pier = mix(.16, 1. - step(.08, f.x) * step(f.x, .92), aa);
          float ratio = mix(.16, .30, uNight) * (.6 + .8 * hash11(SEED * 7.));
          // whole floors lit or dark together, as offices are
          float floorOn = step(.45, hash12(vec2(cell.y, SEED * 31.)));
          float lit = mix(ratio * .8, step(1. - ratio * (.55 + .7 * floorOn), hash12(cell + SEED * 91.)), aa);
          float tint = hash12(cell * 1.7 + SEED);
          vec3 wc = tint < .70 ? vec3(1., .86, .68) : tint < .95 ? vec3(.72, .82, .94) : tint < .98 ? vec3(1., .66, .82) : vec3(.66, .94, .82);
          // rooms vary a little in brightness (the cubed hash made a few blinding squares among many dim ones), and a
          // lit room is brightest under its ceiling tubes and falls off toward the sill (neon-zenith facadekit.js roomLit's
          // lamp fall-off, MIT, as a gradient on the pane only: no parallax room)
          wc *= mix(.45, .5 + .45 * hash12(cell + 3.), aa);
          float room = mix(1., .6 + .55 * smoothstep(.3, .78, f.y), aa);
          vec3 c = base * (1. + pier * .35);
          // by day a lit office is a faint warm square against glass that holds the sky
          c += wc * room * pane * lit * step(0., v) * 1.15 * mix(1., .48, min(vRow, 1.)) * mix(.45, 1., uNight);
          c += mix(vec3(.17, .17, .22) * (.55 + .6 * sun), vec3(.025, .03, .045), uNight) * pane * (1. - lit);
          // Only near-row, road-facing main-body sides use the licensed atlas. Other rows/low tiers keep the cheap path.
          float usePhoto = uFacadeReady * (1. - step(.5, vRow)) * side * (1. - top) * (1. - vFeat);
          if (usePhoto > .5) {
            float layer = floor(hash11(SEED * 5.) * 4.);
            vec2 dim = vec2(14.834, 14.5), cellId = vec2(0., 0.);
            if (layer > .5 && layer < 1.5) { dim = vec2(14.859, 15.); cellId = vec2(1., 0.); }
            else if (layer > 1.5 && layer < 2.5) { dim = vec2(21.692, 15.5); cellId = vec2(0., 1.); }
            else if (layer > 2.5) { dim = vec2(30.4); cellId = vec2(1., 1.); }
            vec2 tileUv = vec2(fract(u / dim.x), 1. - fract(v / dim.y));
            vec2 inner = (8. + tileUv * 496.) / 512.;
            vec2 auv = (cellId + inner) * .5;
            // SRGB textures arrive linear in WebGL; return to this shader's sRGB working space, then lin() exactly once.
            vec3 pa = pow(max(texture2D(uFacadeA, auv).rgb, vec3(0.)), vec3(1. / 2.2));
            float win = texture2D(uFacadeM, auv).r;
            vec2 pfw = fwidth(vec2(u / dim.x, v / dim.y));
            float paa = clamp(1.5 - 2.4 * max(pfw.x, pfw.y), 0., 1.);
            pa = mix(vec3(.2, .2, .21), pa, paa);
            win = mix(.16, win, paa);
            float rooms = step(1. - ratio * (.75 + .55 * floorOn), hash12(vec2(floor(u / dim.x * 3.), floor(v / dim.y * 5.)) + SEED * 17.));
            float pl = mix(ratio, rooms, paa);
            vec3 photo = pa * mix(.62, .22, uNight) * (.75 + .25 * sun);
            photo += wc * win * pl * mix(.35, .8, uNight);
            photo += vec3(.025, .035, .05) * win * (1. - pl);
            c = photo;
          }
          // neon strip lights along the floor slabs of some towers, every few floors
          float every = 3.4 * (3. + floor(hash11(SEED * 41.) * 4.));
          float dv = abs(fract(v / every + .5) - .5) * every; // metres from the nearest strip
          float strip = step(.6, hash11(SEED * 37.)) * smoothstep(.3, .08, dv) * step(4., v);
          c += mix(vec3(1., .25, .7), vec3(.25, .85, 1.), step(.5, hash11(SEED * 43.))) * strip * mix(.5, 1.2, uNight);
          // a big screen on some road-facing walls: slow colour bands and a scan line
          float screen = step(.82, hash11(SEED * 29.)) * side * step(14., v) * step(v, 14. + min(26., vH * .4)) * step(abs(u), 0.42 * 18.);
          vec3 sc = .5 + .5 * cos(6.28 * (vec3(0., .33, .67) + (v * .03 + uT * .05 + SEED)));
          // the scan line fades out once it is finer than a couple of pixels (it turned into snow on far screens)
          float scan = step(.5, fract(v * .8 - uT * 2.));
          scan = mix(.5, scan, clamp(1.5 - 2. * fwidth(v * .8), 0., 1.));
          sc = mix(sc, vec3(1., .3, .7), .35) * (.85 + .15 * scan);
          c = mix(c, sc * 1.6, screen * mix(.4, 1., uNight));
          // roof edge lamps on some towers
          float edge = smoothstep(vTop - .6, vTop - .1, v) * (1. - top) * step(.5, hash11(SEED * 3.));
          c += mix(vec3(1., .3, .6), vec3(.3, .8, 1.), step(.5, hash11(SEED * 17.))) * edge * 1.4;
          c = mix(c, base * .8, top);
          // city glow from below, haze with distance
          c += vec3(.22, .08, .18) * exp(-(v - ${J}.) / 40.) * .6;
          // on the far-shore terrace: the street at the tower's foot lights its lowest floors (shopfronts, lamps)
          c += vec3(1., .62, .38) * .32 * exp(-max(vP.y - ${he}., 0.) / 7.) * vShore * mix(.4, 1., uNight);
          float d = length(vP);
          c = mix(c, uFogColor, fogOf(d) * (1. - lit * pane * .15));
          // dusk air: the farther towers (and the back row) fade into a lighter haze, the near ones keep their shade
          float air = (1. - uNight) * (1. - exp(-d / 240.)) * (.5 + .25 * vRow);
          c = mix(c, vec3(.66, .53, .5), air);
          gl_FragColor = lin(c);
        }`}));return d.name="ride-towers",d.userData.textures=i.textures,d.userData.stats={parentTowers:e.towers.length,instances:a,draws:1,triangles:a*12},d}const za=["HOTEL","BAR","24H","KTV","NOODLE","CAFE","ARCADE","NOCTILUCA","JINRUI","GOODBOAT","TAXI","BOOKS","DINER","CLUB","LIVE","OPEN"],mt=["#ff4fb8","#4fe3ff","#ffb547","#9a7bff","#ff5a5a","#5affc8","#ff7ae0","#7ad0ff"];function ka(){const t=document.createElement("canvas");t.width=1024,t.height=1024;const e=t.getContext("2d");e.fillStyle="#000",e.fillRect(0,0,1024,1024),za.forEach((o,r)=>{const n=r%8*128,i=Math.floor(r/8)*512,a=mt[r%mt.length];e.fillStyle="#0b0710",e.fillRect(n+10,i+10,108,492),e.strokeStyle=a,e.lineWidth=5,e.shadowColor=a,e.shadowBlur=16,e.strokeRect(n+16,i+16,96,480),e.fillStyle="#fff",e.font='bold 64px "Oxanium", "Big Shoulders Display", sans-serif',e.textAlign="center",e.textBaseline="middle";const l=o.split(""),h=Math.min(78,440/l.length);l.forEach((c,m)=>{e.shadowBlur=22,e.fillStyle=a,e.fillText(c,n+64,i+256-(l.length-1)*h/2+m*h),e.shadowBlur=0,e.fillStyle="#fff8",e.fillText(c,n+64,i+256-(l.length-1)*h/2+m*h)})});const s=new Ue(t);return s.colorSpace=Te,s.anisotropy=4,s}function Pa(t,e){if(!e.signs.length)return null;const s=new Se(1.7,6.8),o=new Ie;o.index=s.index,o.setAttribute("position",s.attributes.position),o.setAttribute("uv",s.attributes.uv);const r=e.signs.length,n=new Float32Array(r*4),i=new Float32Array(r*2);e.signs.forEach((h,c)=>{n.set([h.x,h.z,h.y,h.cell],c*4),i.set([h.seed,h.side],c*2)}),o.setAttribute("aSign",new ee(n,4)),o.setAttribute("aMeta",new ee(i,2)),o.instanceCount=r;const a=ka(),l=new A(o,G({uniforms:{...t,uAtlas:{value:a}},transparent:!0,depthWrite:!1,blending:yt,side:fe,vertexShader:`
        attribute vec4 aSign;
        attribute vec2 aMeta;
        varying vec2 vUv;
        varying float vFl, vFog;
        void main() {
          float zc = wrapZ(aSign.y, ${st}., ${Mt}.);
          float s = uD - zc;
          float hide = onBridge(s) + inTunnel(s);
          float ms = mainStreet(s);
          vec3 p = position;
          p.x += aSign.x - aMeta.y * ms * 2.5;
          p.y += aSign.z - hide * 400.;
          p.z += zc;
          float cell = aSign.w;
          // canvas rows run top-down; the texture's v runs bottom-up (flipY)
          vUv = vec2((mod(cell, 8.) + uv.x) / 8., 1. - (floor(cell / 8.) + 1. - uv.y) / 2.);
          // neon flicker: mostly steady, now and then a stutter
          float k = floor(uT * 12. + aMeta.x * 100.);
          vFl = .82 + .18 * sin(uT * 3. + aMeta.x * 40.);
          vFl *= step(.04, hash11(k * .37 + aMeta.x)) ;
          vFog = fogOf(length(p));
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
        }`,fragmentShader:`
        uniform sampler2D uAtlas;
        varying vec2 vUv;
        varying float vFl, vFog;
        void main() {
          vec3 c = texture2D(uAtlas, vUv).rgb;
          c *= vFl * mix(.55, 1.3, uNight) * (1. - vFog);
          gl_FragColor = vec4(c, 1.);
        }`}));return l.name="ride-signs",l.userData.textures=[a],l}function Aa(t){const e=new Se(2400,2400,1,1);e.rotateX(-Math.PI/2),e.translate(0,J+6,-800);const s=new A(e,G({uniforms:t,vertexShader:`
        varying vec3 vP;
        void main() { vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,fragmentShader:`
        varying vec3 vP;
        void main() {
          float s = uD - vP.z;
          float x = vP.x;
          float bri = onBridge(s);
          // lower city: dark blocks, glowing streets every 60 m across and 45 m along, moving car lights on them
          vec2 q = vec2(x, s);
          vec2 st = abs(fract(q / vec2(45., 60.)) - .5) * vec2(45., 60.);
          float street = exp(-pow(min(st.x, st.y) / 1.6, 2.));
          vec3 city = vec3(.02, .015, .03) + vec3(1., .55, .3) * street * .35;
          float car = step(.93, hash12(floor(vec2(x / 45., (s + uT * 14.) / 3.)))) * exp(-pow(st.x / .6, 2.));
          city += vec3(1., .9, .7) * car * .8;
          // the bay: dark water, slow swell, plankton glowing in drifting patches, the far shore's lights reflected
          float w1 = sin(x * .05 + s * .02 + uT * .4) + sin(x * .013 - s * .041 - uT * .3) + sin(x * .031 + s * .057 + uT * .2);
          // smooth value noise for the plankton patches (no blocks)
          vec2 nq = q / 26.;
          vec2 ni = floor(nq), nf = fract(nq);
          nf = nf * nf * (3. - 2. * nf);
          float n = mix(mix(hash12(ni), hash12(ni + vec2(1., 0.)), nf.x), mix(hash12(ni + vec2(0., 1.)), hash12(ni + vec2(1., 1.)), nf.x), nf.y);
          float patchy = smoothstep(.45, 1.5, w1 * .45 + n * 1.2);
          float sparkle = step(.985, hash12(floor(q / 1.5) + floor(uT * 2.)));
          vec3 sea = vec3(.01, .03, .05) + vec3(.1, .95, .85) * patchy * .22 + vec3(.5, 1., .95) * sparkle * patchy * .8;
          float refl = pow(abs(sin(x * .021 + 1.3)), 40.) * .3;
          sea += vec3(.9, .5, .7) * refl * exp(-abs(s - uD) / 900.);
          // the far shore on the right (the towers kept there stand on it): the lower city's grid behind a lit quay.
          // The towers ahead are bent (glsl bend()), the plane is not: the quay follows the same bend.
          float ahead = max(-vP.z, 0.);
          float xs = x - uCurve * ahead * ahead;
          float land = smoothstep(${oe-1}., ${oe+1}., xs);
          float quay = exp(-pow((xs - ${oe+2}.) / 1.4, 2.)) * (.35 + .65 * smoothstep(.7, .95, fract(s / 11.)));
          sea = mix(sea, city * 1.3 + vec3(1., .8, .58) * quay * .9, land);
          vec3 c = mix(city, sea, bri);
          float d = length(vP - vec3(0., ${J}., 0.));
          c = mix(c, uFogColor, fogOf(d) * .85);
          gl_FragColor = lin(c);
        }`}));return s.name="ride-ground",s.renderOrder=-8,s}function Ta(t){const e=[],s=[],i=he+1.1,a=(c,m,w)=>{for(let d=60;d>-1100;d-=10){const f=d-10,v=[[...c,d],[...m,d],[...m,f],[...c,d],[...m,f],[...c,f]];for(const p of v)e.push(p[0],p[1],p[2]),s.push(w)}};a([oe,J+4],[oe,i],0),a([oe,i],[oe+1.2,i],0),a([oe+1.2,he],[oe+700,he],1);const l=new ve;l.setAttribute("position",new T(e,3)),l.setAttribute("aF",new T(s,1));const h=new A(l,G({uniforms:t,side:fe,vertexShader:`
        attribute float aF;
        varying vec3 vP;
        varying float vF;
        void main() {
          vec3 p = position;
          p.y -= (1. - onBridge(uD - p.z)) * 120.;
          vP = p; vF = aF;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
        }`,fragmentShader:`
        varying vec3 vP;
        varying float vF;
        void main() {
          float s = uD - vP.z;
          vec3 c;
          if (vF < .5) {
            // dark stone in courses; a lamp every 11 m on the parapet (a few out), each throwing a cone down the wall
            float y = vP.y;
            float course = smoothstep(.02, .1, abs(fract(y / 1.6) - .5));
            c = mix(vec3(.15, .12, .13), vec3(.075, .066, .085), uNight) * (.7 + .3 * course); // dusk: the stone holds the sky
            float i = floor(s / 11.), f = fract(s / 11.) - .5;
            float on = step(.18, hash11(i * 7.13));
            float dz = f * 11.;
            float head = exp(-pow(dz / .45, 2.) - pow((y - ${he+.7}) / .3, 2.));
            float below = ${he+.5} - y;
            float cone = exp(-pow(dz / (.8 + below * .35), 2.)) * exp(-max(below, 0.) / 9.) * step(0., below);
            c += on * (vec3(1., .82, .58) * head * 3. + vec3(1., .66, .4) * cone * .9) * mix(.35, 1., uNight);
            // where the wall stands in the bay: the plankton glow laps along its foot
            float lap = .6 + .4 * sin(s * .13 + uT * .7) * sin(s * .041 - uT * .3);
            c += vec3(.1, .95, .85) * .35 * lap * exp(-max(y - ${J+6}., 0.) / 1.5);
            // the parapet itself takes the lamps' light along its face
            c += vec3(.5, .38, .28) * .25 * step(${he}., y) * (.4 + .6 * on * exp(-pow(dz / 3., 2.)));
          } else {
            // the terrace: the lower city's street grid (as buildGround), brighter along the promenade behind the quay
            vec2 q = vec2(vP.x, s);
            vec2 st = abs(fract(q / vec2(45., 60.)) - .5) * vec2(45., 60.);
            float street = exp(-pow(min(st.x, st.y) / 1.6, 2.));
            c = mix(vec3(.17, .14, .15), vec3(.03, .022, .035), uNight) + vec3(1., .55, .3) * street * .35 * mix(.4, 1., uNight);
            c += vec3(1., .7, .45) * .25 * exp(-(vP.x - ${oe+1}.) / 6.);
          }
          float d = length(vP);
          c = mix(c, uFogColor, fogOf(d));
          c = mix(c, vec3(.66, .53, .5), (1. - uNight) * (1. - exp(-d / 240.)) * .5); // the towers' dusk air
          gl_FragColor = lin(c);
        }`}));return h.name="ride-shore",h}const Y=(t,e,s,o,r)=>t.push(...e,...s,...o,...e,...o,...r);function zt(t,e,s={}){return G({uniforms:t,side:fe,...s,vertexShader:`
      attribute float aS;
      attribute float aK;
      varying vec3 vP;
      varying float vS, vK;
      void main() {
        vec3 p = position;
        p.z += -(aS - uD);
        // far behind or beyond the drawn road: folded away
        if (p.z > 60. || p.z < -900.) p.y -= 2000.;
        vP = p; vS = aS; vK = aK;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
      }`,fragmentShader:e})}function Fa(t,[e,s]){const o=[],r=[],n=[];for(let w=e;w<s;w+=4){const d=o.length;Y(o,[-10.3,0,0],[-10.3,6.4,0],[-10.3,6.4,-4],[-10.3,0,-4]),Y(o,[5,0,0],[5,0,-4],[5,6.4,-4],[5,6.4,0]),Y(o,[-10.3,6.4,0],[5,6.4,0],[5,6.4,-4],[-10.3,6.4,-4]);for(let f=d;f<o.length;f+=3)r.push(w),n.push(f-d<36?0:1);if(Math.round((w-e)/4)%2===0)for(const f of[-10.3+.25,5-.25]){const v=o.length,p=6.4-.9,g=6.4-.6,S=-.4,z=-2.8,y=f+(f<0?.18:-.18);Y(o,[y,p,S],[y,g,S],[y,g,z],[y,p,z]),Y(o,[f,p,S],[y,p,S],[y,p,z],[f,p,z]);for(let u=v;u<o.length;u+=3)r.push(w),n.push(2)}}for(const[w,d]of[[e,1],[s,-1]]){const f=o.length,v=0;Y(o,[-34,0,v],[-10.3,0,v],[-10.3,24,v],[-34,24,v]),Y(o,[5,0,v],[30,0,v],[30,24,v],[5,24,v]),Y(o,[-10.3,6.4,v],[5,6.4,v],[5,24,v],[-10.3,24,v]);for(let p=f;p<o.length;p+=3)r.push(w),n.push(3);if(d>0){const p=o.length;Y(o,[-6,6.4+1.2,v+.05],[2.5,6.4+1.2,v+.05],[2.5,6.4+3,v+.05],[-6,6.4+3,v+.05]);for(let g=p;g<o.length;g+=3)r.push(w),n.push(4)}}const c=new ve;c.setAttribute("position",new T(o,3)),c.setAttribute("aS",new T(r,1)),c.setAttribute("aK",new T(n,1));const m=new A(c,zt(t,`
    varying vec3 vP;
    varying float vS, vK;
    void main() {
      float s = uD - vP.z;
      vec3 c;
      if (vK < .5) {
        // tiled walls: cream tiles, a dark dado, grime toward the road
        vec2 t = fract(vec2(s / .6, vP.y / .3));
        float joint = step(.06, t.x) * step(.08, t.y);
        c = mix(vec3(.32, .26, .2), vec3(.62, .52, .38), step(1.4, vP.y)) * (.75 + .25 * joint);
        c *= .55 + .45 * smoothstep(0., 2., vP.y);
        // sodium light falling from the lamps every 8 m
        c *= .45 + .9 * exp(-pow((mod(s, 8.) - 4.6) / 2.6, 2.)) * smoothstep(0., 5.5, vP.y + 1.);
        c *= vec3(1., .78, .5);
      } else if (vK < 1.5) {
        c = vec3(.09, .07, .06) * (.6 + .4 * exp(-pow((mod(s, 8.) - 4.6) / 2., 2.)));
      } else if (vK < 2.5) {
        c = vec3(1., .72, .35) * 3.;
      } else if (vK < 3.5) {
        c = vec3(.2, .18, .22) * (.8 + .2 * hash12(floor(vP.xy * 2.)));
        c += vec3(1., .6, .3) * .25 * exp(-abs(vP.y - 6.6) * 1.5) * step(abs(vP.x + 2.6), 8.);
      } else {
        // the name board over the entrance: white letters drawn as bars
        vec2 q = vec2((vP.x + 6.) / 8.5, (vP.y - 7.6) / 1.8);
        float letters = step(.3, fract(q.x * 9.)) * step(.25, q.y) * step(q.y, .75) * step(.08, q.x) * step(q.x, .92);
        c = mix(vec3(.05, .25, .2), vec3(.95), letters);
      }
      c = mix(c, uFogColor * vec3(1., .8, .6), fogOf(length(vP)) * .8);
      gl_FragColor = lin(c);
    }`));return m.name="ride-tunnel",m}function Ea(t,[e,s]){const o=[],r=(d,f,v,p,g,S,z,y)=>{const u=new be(f-d,p-v,S-g);u.translate((d+f)/2,(v+p)/2,(g+S)/2),u.deleteAttribute("uv"),u.deleteAttribute("normal");const M=u.attributes.position.count;u.setAttribute("aS",new T(new Array(M).fill(z),1)),u.setAttribute("aK",new T(new Array(M).fill(y),1)),o.push(u)},n=e+170,i=s-190,a=92,l=-24,h=8;for(const d of[n,i]){for(const f of[l,h])r(f-1.6,f+1.6,-46,a,-1.6,1.6,d,0),r(f-.5,f+.5,a,a+1.2,-.5,.5,d,2);for(const f of[28,82])r(l,h,f,f+3,-1.2,1.2,d,0)}const c=d=>{if(d<n)return 2+(a-2)*Math.max(0,(d-e)/(n-e))**1.6;if(d>i)return 2+(a-2)*Math.max(0,(s-d)/(s-i))**1.6;const f=(d-n)/(i-n);return a-(a-10)*4*f*(1-f)};for(const d of[l+1,h-1]){for(let f=e;f<s;f+=6){const v=c(f),p=c(f+6),g=new ve,S=[];Y(S,[d-.35,v,0],[d+.35,v,0],[d+.35,p,-6],[d-.35,p,-6]),Y(S,[d,v-.35,0],[d,v+.35,0],[d,p+.35,-6],[d,p-.35,-6]),g.setAttribute("position",new T(S,3)),g.setAttribute("aS",new T(new Array(12).fill(f),1)),g.setAttribute("aK",new T(new Array(12).fill(1),1)),o.push(g)}for(let f=e+12;f<s-6;f+=12){const v=c(f);v<3||r(d-.06,d+.06,1,v,-.06,.06,f,1)}}const m=ot(o.map(d=>d.index?d.toNonIndexed():d)),w=new A(m,zt(t,`
    varying vec3 vP;
    varying float vS, vK;
    void main() {
      vec3 c;
      if (vK < .5) {
        // towers: pale concrete, darker toward the top, floodlit from the deck, a row of lamps along each crossbeam.
        // The light has a source now: a row of small lamp heads at the foot of each face, aimed up the faces along
        // the road; the faces across the road take only their spill (normal from the flat triangles). The leg the car
        // passes 8 m off used to be one evenly glowing slab right at eye level that bloomed into a white block
        // filling the windscreen's top right (t075); close up its face is held under the bloom threshold.
        vec3 n = normalize(cross(dFdx(vP), dFdy(vP)));
        float face = mix(.55, 1., abs(n.z));
        float wash = smoothstep(.3, 4., vP.y) * exp(-max(vP.y - 4., 0.) / 22.);
        c = vec3(.7, .64, .72) * (.4 + .6 * exp(-max(vP.y, 0.) / 70.)) * face;
        c += vec3(1., .78, .86) * .26 * wash * face;
        c *= mix(.68, 1., smoothstep(20., 80., length(vP)));
        c += vec3(1., .9, .78) * 1.6 * step(.72, fract((vP.x + vP.z) * .9)) * step(-.2, vP.y) * step(vP.y, .45);
        c += vec3(1., .9, .75) * step(.82, fract(vP.x * .5)) * (step(abs(vP.y - 29.5), .25) + step(abs(vP.y - 83.5), .25)) * 2.;
      } else if (vK < 1.5) {
        // cables and hangers: lit by small lamps along them
        c = vec3(.75, .8, 1.) * (.35 + .65 * step(.8, fract(vP.y * .2 + vP.z * .05)));
      } else {
        c = vec3(1., .1, .08) * 4. * step(.5, fract(uT * .6));
      }
      c = mix(c, uFogColor, fogOf(length(vP)) * (vK > 1.5 ? .3 : 1.));
      gl_FragColor = lin(c);
    }`));return w.name="ride-bridge",w}const Ra=[["BAY TUNNEL","HARBOUR  2 km"],["BAY BRIDGE","NOCTILUCA BAY"],["EXIT 1 km","MAIN STREET"],["MAIN STREET","KERB  ·  CENTRE"]];function Da(){const t=document.createElement("canvas");t.width=1024,t.height=512;const e=t.getContext("2d");Ra.forEach(([o,r],n)=>{const i=n%2*512,a=Math.floor(n/2)*256;e.fillStyle="#0c5a4a",e.fillRect(i,a,512,256),e.strokeStyle="#e8f4ee",e.lineWidth=8,e.strokeRect(i+14,a+14,484,228),e.fillStyle="#f4faf6",e.textAlign="center",e.font='bold 64px "Oxanium", "Big Shoulders Display", sans-serif',e.fillText(o,i+256,a+110),e.font='44px "Oxanium", "Big Shoulders Display", sans-serif',e.fillText(r,i+256,a+186)});const s=new Ue(t);return s.colorSpace=Te,s.anisotropy=4,s}function Ca(t,e){const s=[],o=[],r=[],n=[],i=(m,w,d,f)=>{s.push(...m),o.push(...w),r.push(d),n.push(f)},a=(m,w,d,f,v,p)=>{for(const g of[v,v-.5]){const S=[[m,d,g],[w,d,g],[w,f,g],[m,d,g],[w,f,g],[m,f,g]];for(const z of S)i(z,[0,0],p,0)}};e.forEach(({s:m,board:w})=>{a(-10,-9.6,0,8.2,0,m),a(4.6,5,0,8.2,0,m),a(-10,5,7.6,8.2,0,m);const d=w%2/2,f=1-(Math.floor(w/2)+1)/2,v=-6.8,p=.6,g=4.8,S=7.5,z=.06,y=[[v,g,z,d,f],[p,g,z,d+.5,f],[p,S,z,d+.5,f+.5],[v,g,z,d,f],[p,S,z,d+.5,f+.5],[v,S,z,d,f+.5]];for(const[u,M,F,U,q]of y)i([u,M,F],[U,q],m,1)});const l=new ve;l.setAttribute("position",new T(s,3)),l.setAttribute("uv",new T(o,2)),l.setAttribute("aS",new T(r,1)),l.setAttribute("aK",new T(n,1));const h=Da(),c=new A(l,G({uniforms:{...t,uBoards:{value:h}},side:fe,vertexShader:`
      attribute float aS;
      attribute float aK;
      varying vec3 vP;
      varying vec2 vUv;
      varying float vK;
      void main() {
        vec3 p = position;
        p.z += -(aS - uD);
        if (p.z > 60. || p.z < -900.) p.y -= 2000.;
        vP = p; vUv = uv; vK = aK;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
      }`,fragmentShader:`
      uniform sampler2D uBoards;
      varying vec3 vP;
      varying vec2 vUv;
      varying float vK;
      void main() {
        vec3 c = vK > .5 ? texture2D(uBoards, vUv).rgb * (.55 + .45 * uHead) * 1.1 : vec3(.12, .11, .14);
        c = mix(c, uFogColor, fogOf(length(vP)));
        gl_FragColor = lin(c);
      }`}));return c.name="ride-gantries",c.userData.textures=[h],c}const de=520,tt=40,La=t=>tt-de+((t+0-(tt-de))%de+de)%de;function Oa(t,e,s){return-La(t.z0+t.dir*t.v*s+e)}function Na(){const t=[],e=(s,o,r,n,i,a)=>{const l=new be(s,o,r);l.translate(0,n,i),l.deleteAttribute("uv"),l.setAttribute("kind",new T(new Array(l.attributes.position.count).fill(a),1)),t.push(l)};return e(1.82,.62,4.4,.62,0,0),e(1.5,.5,2.2,1.18,.25,1),ot(t)}function Ba(){const t=[],e=[],s=[],o=(i,a,l,h,c,m)=>{const w=[[i,l,c],[a,l,c],[a,h,c],[i,l,c],[a,h,c],[i,h,c]],d=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]];w.forEach((f,v)=>{t.push(...f),e.push(...d[v]),s.push(m)})},r=(i,a,l,h,c,m)=>{const w=[[i,l,h],[a,l,h],[a,l,c],[i,l,h],[a,l,c],[i,l,c]],d=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]];w.forEach((f,v)=>{t.push(...f),e.push(...d[v]),s.push(m)})};o(-1.1,1.1,.35,.95,-2.22,0),o(-1.1,1.1,.5,1,2.22,1);for(const i of[-.7,.7]){const a=[[i,.55,-2.2],[i,.85,-2.2],[i,.85,18],[i,.55,-2.2],[i,.85,18],[i,.55,18]],l=[[0,0],[0,1],[1,1],[0,0],[1,1],[1,0]];a.forEach((h,c)=>{t.push(...h),e.push(...l[c]),s.push(2)})}r(-1.6,1.6,.03,-2.2,-14,3);const n=new ve;return n.setAttribute("position",new T(t,3)),n.setAttribute("uv",new T(e,2)),n.setAttribute("kind",new T(s,1)),n}function Ka(t){const e=[];let s=7;const o=()=>(s=s*16807%2147483647)/2147483647,r=Math.round(t*.4);for(let n=0;n<t;n++){const i=n>=r,a=i?ke.oncoming:[ke.mid,ke.far];e.push({x:a[Math.floor(o()*a.length)]+(o()-.5)*.4,z0:-o()*de,v:i?18+o()*12:16+o()*10,dir:i?1:-1,paint:o()})}return e}const wt=`
  attribute vec4 aCar; // x, z0, speed, dir (+1 oncoming, -1 our way)
  attribute float aPaint;
  attribute float aFlash; // 0..1: this car's headlamps answering a flash (visual r13; one instance of the plan)
  attribute float kind;
  varying vec3 vP, vN, vL;
  varying float vKind, vPaint, vRel, vDir, vS, vFlash;
  varying vec2 vUv;
  void main() {
    float dir = aCar.w;
    // oncoming cars come toward us at their own speed plus ours; our way, they move ahead of us at theirs
    float z = wrapZ(aCar.y + dir * aCar.z * uT, ${de}., ${tt}.);
    vec3 p = position;
    vL = position; // car space (front at -z), for the panels and the glass
    vN = normal;
    if (dir > 0.) { p.x = -p.x; p.z = -p.z; vN.xz = -vN.xz; }
    float s = uD - z;
    p.x += aCar.x; p.z += z;
    vRel = dir > 0. ? aCar.z + uSpeed : abs(uSpeed - aCar.z);
    vKind = kind; vPaint = aPaint; vDir = dir; vS = s; vP = p; vFlash = aFlash;
    #ifdef USE_UV
    vUv = uv;
    #endif
    gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(p), 1.);
  }`;function gt(t,e,s=null){const o=new Ie;t.index&&(o.index=t.index);for(const i of Object.keys(t.attributes))o.setAttribute(i,t.attributes[i]);const r=new Float32Array(e.length*4),n=new Float32Array(e.length);return e.forEach((i,a)=>{r.set([i.x,i.z0,i.v,i.dir],a*4),n[a]=i.paint}),o.setAttribute("aCar",new ee(r,4)),o.setAttribute("aPaint",new ee(n,1)),s&&o.setAttribute("aFlash",s),o.instanceCount=e.length,o}function Ia(t,e,{trails:s=!0}={}){const o=new re;o.name="ride-traffic";const r=new A(gt(Na(),e,new ee(new Float32Array(e.length).fill(0),1)),G({uniforms:t,vertexShader:wt,fragmentShader:`
        varying vec3 vP, vN, vL;
        varying float vKind, vPaint, vRel, vDir, vS;
        void main() {
          vec3 paint = vPaint < .3 ? vec3(.09, .09, .11) : vPaint < .55 ? vec3(.5, .52, .58) : vPaint < .8 ? vec3(.24, .06, .1) : vec3(.05, .1, .2);
          float lamp = exp(-pow((mod(vS, 32.) - 2.) / 8., 2.)) * (1. - inTunnel(vS));
          vec3 n = normalize(vN);
          float up = step(.5, n.y), side = step(.5, abs(n.x)), endF = step(.5, abs(n.z));
          vec3 sky = mix(vec3(.16, .11, .19), vec3(.3, .22, .26), 1. - uNight); // what a roof reflects
          vec3 c;
          if (vKind < .5) {
            // body: roof-facing panels lit from above, sides in shade with a shoulder highlight, ends darkest
            c = paint * (.2 + .55 * lamp) + vec3(.05, .035, .06);
            c += up * (paint * (.25 + .8 * lamp) + sky * .6 + vec3(.25, .2, .28) * lamp * .35);
            float shoulder = exp(-pow((vL.y - .86) / .035, 2.));
            c += side * shoulder * (sky * 1.1 + vec3(.3, .24, .3) * lamp * .5);
            c *= mix(1., .55, side * (1. - smoothstep(.34, .55, vL.y))); // the sill falls into shadow
            c *= mix(1., .75, endF);
            // wheels in their arches on the sides
            float wz = abs(abs(vL.z) - 1.35);
            float wr = length(vec2(wz, vL.y - .33));
            float wheel = side * (1. - smoothstep(.31, .34, wr));
            vec3 tyre = mix(vec3(.025, .025, .03), vec3(.16, .16, .19) + .2 * lamp, smoothstep(.13, .11, wr) * step(.06, wr));
            c = mix(c, tyre, wheel);
          } else {
            // glasshouse: the roof is paint, the rest pillars and glass
            float glass = side * step(.98, vL.y) * step(vL.y, 1.36)
              * (step(-.78, vL.z) * step(vL.z, .2) + step(.3, vL.z) * step(vL.z, 1.22))
              + endF * step(abs(vL.x), .64) * step(.98, vL.y) * step(vL.y, 1.38);
            vec3 pillar = paint * (.22 + .5 * lamp) + vec3(.04, .03, .05);
            float gy = clamp((vL.y - .98) / .4, 0., 1.);
            // the glass holds the sky above and a dim band of the city's lights at the horizon line
            vec3 g = mix(vec3(.025, .025, .04), sky * .8, gy * gy) + vec3(.35, .25, .35) * lamp * .18;
            g += vec3(.22, .16, .2) * exp(-pow((gy - .42) / .08, 2.)) * (side + .5 * endF);
            c = mix(pillar, g, clamp(glass, 0., 1.));
            c = mix(c, paint * (.3 + .9 * lamp) + sky * .6 + vec3(.25, .2, .28) * lamp * .35, up);
          }
          c *= mix(vec3(1.), vec3(1.2, .85, .55), inTunnel(vS));
          c = mix(c, uFogColor, fogOf(length(vP)));
          gl_FragColor = lin(c);
        }`}));r.name="ride-traffic-bodies",o.add(r);const n=Ba(),i=new ee(new Float32Array(e.length).fill(0),1);i.setUsage(Ut);const a=new A(gt(n,e,i),G({uniforms:{...t,uTrails:{value:s?1:0}},transparent:!0,depthWrite:!1,blending:yt,side:fe,defines:{USE_UV:""},vertexShader:wt,fragmentShader:`
        uniform float uTrails;
        varying vec3 vP;
        varying float vKind, vPaint, vRel, vDir, vS, vFlash;
        varying vec2 vUv;
        void main() {
          vec3 c = vec3(0.);
          float fog = 1. - fogOf(length(vP)) * .9;
          if (vKind < .5) {
            // headlamps: two hot dots with a soft halo (seen from the front, i.e. oncoming)
            vec2 q = vec2(abs(vUv.x - .5) * 2.2 - .62, (vUv.y - .5) * .6);
            float d = length(q * vec2(1., 2.2));
            c = vec3(.92, .95, 1.) * (exp(-d * d * 120.) * 3. + exp(-d * 9.) * .35) * (1. + 1.2 * vFlash); // answered: the pair brightens, not a flare
          } else if (vKind < 1.5) {
            vec2 q = vec2(abs(vUv.x - .5) * 2.2 - .7, (vUv.y - .5) * .5);
            float d = length(q * vec2(1., 2.4));
            c = vec3(1., .1, .12) * (exp(-d * d * 160.) * 2.6 + exp(-d * 10.) * .3);
          } else if (vKind < 2.5) {
            // trails: fade along their length and with relative speed; white-blue toward us, red away
            float a = (1. - vUv.x) * smoothstep(0., .08, vUv.x) * exp(-pow((vUv.y - .5) * 3.2, 2.));
            vec3 tc = vDir > 0. ? vec3(.55, .7, 1.) : vec3(1., .12, .18);
            c = tc * a * smoothstep(4., 30., vRel) * .55 * uTrails * (1. + .5 * vFlash);
          } else {
            // the oncoming cars' headlamp pools on the road
            float a = exp(-pow((vUv.x - .5) * 2.6, 2.)) * (1. - vUv.y) * smoothstep(0., .1, vUv.y);
            c = vec3(.6, .65, .75) * a * .12 * step(0., vDir) * (1. + 1. * vFlash);
          }
          gl_FragColor = lin(c * fog);
        }`}));return a.name="ride-traffic-lamps",a.renderOrder=3,o.add(a),o.userData.plan=e,o.userData.flashTo=-1,o.userData.flash=i,o.userData.setFlash=l=>{l!==o.userData.flashTo&&(o.userData.flashTo=l,i.array.fill(0),l>=0&&l<e.length&&(i.array[l]=1),i.needsUpdate=!0)},o}const Ae=Object.freeze({on:.14,off:.12,pause:.4,near:60,reach:200});function Ua(t,e,s=Ae){const o=t-e,{on:r,off:n,pause:i}=s,a=r+n+r;return o<0||o>=a+n+i?null:o<a&&(o<r||o>=r+n)?1:0}function $a(t,e=Ae){const{on:s,off:o,pause:r}=e,n=t,i=n+s,a=i+o,l=a+s,h=l+o+r,c=h+s,m=c+o,w=m+s;return[{from:n,to:i,lit:1,whose:"ours"},{from:i,to:a,lit:0,whose:"ours"},{from:a,to:l,lit:1,whose:"ours"},{from:l,to:h,lit:0,whose:"between"},{from:h,to:c,lit:1,whose:"theirs"},{from:c,to:m,lit:0,whose:"theirs"},{from:m,to:w,lit:1,whose:"theirs"}]}const Je=(t,e=Ae)=>t+4*e.on+3*e.off+e.pause;function _a(t,e,s=Ae.reach,o=Ae.near){let r=null;return t.forEach((n,i)=>{if(n.dir<=0)return;const a=e(n,i);a<o||a>s||(!r||a<r.gap)&&(r={index:i,car:n,gap:a})}),r}const N={x:.36,z0:-.36,z1:.38,y:1.33};function qa(t){t.updateMatrixWorld(!0);const e=new bt,s=new ce,o=new ce;t.traverse(r=>{if(!r.isMesh||r.name)return;const n=r.material;n!=null&&n.isMeshBasicMaterial&&n.transparent&&(e.setFromObject(r).getSize(s),e.getCenter(o),s.x<.05&&s.z>2.4&&s.z<2.8&&Math.abs(o.x)>.7&&o.y>1&&o.y<1.4&&(r.name=o.x>0?"glass-right":"glass-left"))})}function Ga(t,e,s){let o=null,r=1/0;const n=new ce;return t.traverse(i=>{if(i.name!==e)return;i.getWorldPosition(n);const a=s?n.distanceTo(s):0;a<r&&(r=a,o=i)}),o}function ja(t,e){const s=[],o=new Map,r=new bt;return t.updateMatrixWorld(!0),t.traverse(n=>{if(!n.isMesh||n.userData.ride||n.userData.noCollide||[].concat(n.material).some(a=>a==null?void 0:a.isShaderMaterial)||(r.setFromObject(n),r.max.y<N.y||r.min.x>N.x||r.max.x<-.36||r.min.z>N.z1||r.max.z<N.z0))return;const i=a=>{if(!a||a.transparent)return a;if(!o.has(a)){const l=a.clone();l.onBeforeCompile=h=>{h.uniforms.uRoofOpen=e,h.vertexShader=h.vertexShader.replace("void main() {",`varying vec3 vRoofW;
void main() {`).replace("#include <project_vertex>",`#include <project_vertex>
  vRoofW = (modelMatrix * vec4(transformed, 1.0)).xyz;`),h.fragmentShader=h.fragmentShader.replace("void main() {",`uniform float uRoofOpen;
varying vec3 vRoofW;
void main() {
  if (uRoofOpen > 0.001 && vRoofW.y > ${N.y.toFixed(3)} && abs(vRoofW.x) < ${N.x.toFixed(3)} && vRoofW.z > ${N.z0.toFixed(3)} && vRoofW.z < ${N.z0.toFixed(3)} + ${(N.z1-N.z0).toFixed(3)} * uRoofOpen) discard;`)},l.customProgramCacheKey=()=>"ride-roof",o.set(a,l),s.push(l)}return o.get(a)};n.material=Array.isArray(n.material)?n.material.map(i):i(n.material)}),s}function Ha(){const t=document.createElement("canvas");t.width=512,t.height=224;const e=new Ue(t);e.colorSpace=Te;const s=new A(new Se(.31,.13),new Pe({map:e,toneMapped:!1}));s.position.set(-.012,.983,-.9115),s.rotation.x=-.08,s.name="ride-screen";let o="";return{mesh:s,draw:n=>{const i=JSON.stringify(n);if(i===o)return;o=i;const a=t.getContext("2d");a.fillStyle="#050b14",a.fillRect(0,0,512,224),a.fillStyle="rgba(120,170,230,0.5)",a.fillRect(12,11,488,1),a.font="11px sans-serif",a.fillStyle="#7fa8d8",a.fillText(n.clock,15,25),a.fillText("MEDIA   ROUTE   CAR",190,25);const l=n.station>0;if(a.fillStyle=l?"#13243a":"#0b1420",a.fillRect(14,38,200,172),a.fillStyle=l?"#ff9ab8":"#4a6a8a",a.font="bold 15px sans-serif",a.fillText(Be[n.station].name,24,62),a.font="12px sans-serif",a.fillStyle="#9cc4ee",l){a.fillText(Be[n.station].track,24,84),a.fillText(Be[n.station].artist,24,102);for(let h=0;h<14;h++){const c=8+(h*37+n.beat*13)%40;a.fillStyle="#4aa8ff",a.fillRect(24+h*13,190-c,8,c)}}else a.fillText("F at the screen: tune in",24,84);a.strokeStyle="#2a4a6a",a.lineWidth=4,a.beginPath(),a.moveTo(250,120),a.lineTo(490,120),a.stroke(),a.strokeStyle="#4aa8ff",a.beginPath(),a.moveTo(250,120),a.lineTo(250+240*n.progress,120),a.stroke(),St.forEach((h,c)=>{const m=250+240*h.t/Z;a.fillStyle=n.chapter>=h.n?"#ff9ab8":"#2a4a6a",a.beginPath(),a.arc(m,120,6,0,Math.PI*2),a.fill(),a.fillStyle="#7fa8d8",a.font="10px sans-serif",a.fillText(String(c+1),m-3,142)}),a.fillStyle="#ffffff",a.beginPath(),a.arc(250+240*n.progress,120,8,0,Math.PI*2),a.fill(),n.done?(a.strokeStyle="#ff9ab8",a.lineWidth=3,a.beginPath(),a.moveTo(252,72),a.lineTo(259,80),a.lineTo(273,62),a.stroke(),a.fillStyle="#ff9ab8",a.font="bold 22px sans-serif",a.fillText(n.title,282,80,216)):(a.fillStyle="#9cc4ee",a.font="bold 16px sans-serif",a.fillText(n.title,250,80,248)),a.fillStyle="#9cc4ee",a.font="14px sans-serif",a.fillText(n.eta,250,178,248),e.needsUpdate=!0},tex:e}}function Xa(){const t=document.createElement("canvas");t.width=512,t.height=224;const e=new Ue(t);e.colorSpace=Te;const s=new A(new Se(.33,.13),new Pe({map:e,toneMapped:!1}));s.position.set(-.39,.985,-.9115),s.rotation.x=-.08,s.name="ride-cluster";let o="";return{mesh:s,draw:(n,i)=>{const a=`${Math.round(n)}${i}`;if(a===o)return;o=a;const l=t.getContext("2d");l.setTransform(.5,0,0,.5,0,0),na(l,1024,448,Math.round(n),i),e.needsUpdate=!0},tex:e}}function Wa(){const t=new re;t.name="ride-charm";const e=new A(new at(.0012,.0012,.11,4),new Pe({color:10127984}));e.position.y=-.055;const s=new Gt;s.absarc(0,0,.032,Math.PI*.15,Math.PI*1.85,!1),s.absarc(.014,0,.026,Math.PI*1.75,Math.PI*.25,!0);const o=new A(new jt(s,{depth:.003,bevelEnabled:!1,curveSegments:18}),new et({color:15918792,emissive:9069624,emissiveIntensity:.5,roughness:.9,side:fe}));return o.position.set(0,-.14,-.0015),o.rotation.z=.25,t.add(e,o),t.position.set(.09,1.262,-.63),t}const Va=[{rough:.38,set:{roughness:.74,color:4605003}},{rough:.48,set:{roughness:.64,color:3420986}},{rough:.5,set:{roughness:.7,color:2763055}}];function Ya(t){const e=new Map;return t.traverse(s=>{const o=s.material;if(!s.isMesh||!(o!=null&&o.isMeshStandardMaterial)||o.metalness>.05)return;const r=Va.find(n=>Math.abs((o.userData.authorRough??o.roughness)-n.rough)<.015);if(r){if(!e.has(o)){const n=o.clone();o.userData.finish||(n.roughness=r.set.roughness),n.color.setHex(r.set.color),e.set(o,n)}s.material=e.get(o)}}),[...e.values()]}function Za({practicals:t=!0}={}){const e=new re;e.name="ride-lights";const s=new qt(4868704,2102296,.34),o=new We(16758984,1.3);o.position.set(20,31,-30),o.target.position.set(0,1,0),o.castShadow=!0,o.shadow.mapSize.set(2048,2048),Object.assign(o.shadow.camera,{left:-4,right:4,top:4,bottom:-4,near:38,far:56}),o.shadow.bias=-4e-4,o.shadow.normalBias=.006;const r=new Le(16761032,60,16,1.4);r.position.set(1.5,7,-20);const n=new Le(16730832,30,9,1.6);n.position.set(-7,2,-12);const i=new We(10131104,.52);i.position.set(-.2,1.7,1),i.target.position.set(.1,.85,-1);const a=new We(16042144,0);a.position.set(-1.6,2.1,-.9),a.target.position.set(.5,.95,.2);const l=new Le(8688832,.1,.8,2);l.position.set(-.2,.95,-.6),e.add(s,o,o.target,r,n,i,i.target,a,a.target,l);const h=[];if(t){for(const[c,m,w,d,f]of[[.655,.688,-.42,.018,.34],[.655,.688,-.08,.018,.34],[.655,.688,.26,.015,.34],[.6,.672,-.815,.014,.3]]){const v=new Le(16754786,d,f,2);v.position.set(c,m,w),h.push(v)}e.add(...h)}return{group:e,hemi:s,key:o,pool:r,mag:n,fill:i,win:a,disp:l,amber:h}}function Qa(t,e){const s=new re;s.name="ride-cabin";const o={value:0},r=ja(t,o),n=t.getObjectByName("sunroof");n&&(n.visible=!1);const i=new et({color:11845078,roughness:.32,metalness:.35,emissive:1316900}),a=new re;a.name="ride-sunroof";const l=N.x*2,h=N.z1-N.z0,c=(N.z0+N.z1)/2;for(const[k,_,le,E]of[[l+.06,.03,0,N.z0-.015],[l+.06,.03,0,N.z1+.015],[.03,h,-.36-.015,c],[.03,h,N.x+.015,c]]){const Fe=new A(new be(k,.012,_),i);Fe.position.set(le,1.392,E),a.add(Fe)}const m=new Pe({color:3816026,transparent:!0,opacity:.35,depthWrite:!1,side:fe}),w=new A(new Se(l,h),m);w.rotation.x=Math.PI/2,w.position.set(0,1.455,c),s.add(a,w);const d=Wa();s.add(d);const f=Ha();s.add(f.mesh);const v=Xa();s.add(v.mesh);const p=new Pe({color:3866522,toneMapped:!1}),g=new et({color:2764344,roughness:.45,metalness:.5}),S=new re;S.name="ride-lightswitch",S.position.set(-.72,.79,-.858);const z=new A(new at(.024,.026,.022,20).rotateX(Math.PI/2),g);z.position.z=.011;const y=new A(new be(.004,.018,.004),p);y.position.set(0,.01,.023),z.add(y);const u=new A(new $t(.005,12),p);u.position.set(.04,.012,.002),S.add(z,u),s.add(S),r.push(i,m,p,g,f.mesh.material,f.tex,v.mesh.material,v.tex);for(const k of[d,a,w,f.mesh,v.mesh,S])k.traverse(_=>{_.userData.ride=!0,_.raycast=()=>{}});s.traverse(k=>{k.userData.noCollide=!0});const M=t.getObjectByName("wheel"),F=M==null?void 0:M.quaternion.clone();M&&r.push(...Ya(M));const U=Ga(t,"glass-right",new ce(1,1.2,0)),q=(U==null?void 0:U.position.y)??0,$=t.getObjectByName("leadcar"),B=$==null?void 0:$.position.clone(),j=new ce(0,0,1),se=new _t,ne={t0:-99,amp:0};return{group:s,owned:r,uniforms:{uRoofOpen:o},flick(k){ne.t0=k,ne.amp=.75},screen:f,update(k,_){o.value=k.roof,v.draw(k.speed*3.6,k.t>Z-.5?"P":"D"),w.position.z=c+h*k.roof*.98,w.visible=k.roof>.01,U&&(U.position.y=q-.44*k.window),M&&M.quaternion.copy(F).multiply(se.setFromAxisAngle(j,D.clamp(-k.curve*900,-.5,.5)));const le=_-ne.t0,E=ne.amp*Math.exp(-le/2.2)*Math.sin(le*5.2);d.rotation.x=E+k.accel*.03+Math.sin(_*1.7)*.015*Math.min(1,k.speed/10),d.rotation.z=D.clamp(k.curve*k.speed*k.speed*.5,-.4,.4)+E*.2,p.color.setHex(k.head?3866522:1058330),z.rotation.z=k.head?-.9:0,$&&($.position.x=B.x-1+Math.sin(_*.31)*.12,$.position.z=B.z-Math.max(0,k.t-(Z-14))**2*.9,$.visible=$.position.z>-400)},dispose(){var k;for(const _ of r)(k=_.dispose)==null||k.call(_)}}}const xt={high:{traffic:46,rain:1400,signs:!0,midRow:!0,farRow:!0,facades:!0,trails:!0,practicals:!0},medium:{traffic:34,rain:800,signs:!0,midRow:!0,farRow:!0,facades:!0,trails:!0,practicals:!0},low:{traffic:24,rain:360,signs:!0,midRow:!1,farRow:!1,facades:!1,trails:!1},software:{traffic:14,rain:0,signs:!1,midRow:!1,farRow:!1,facades:!1,trails:!1}},Oe={from:"kouka",title:"Kouka",text:"Saw your car come out of the bay tunnel on the traffic feed. The water is glowing again tonight, the plankton bloom. Look left before the bridge ends."},Ne=t=>{try{return new URLSearchParams(location.search).get(t)}catch{return null}};function Ja(t){var s,o;const e=t.getObjectByName("leadcar");e&&e.parent!==t&&t.attach(e);for(const r of["road","wet","streaks","lights","skyDome"]){const n=t.getObjectByName(r);n&&(n.visible=!1)}t.traverse(r=>{var n;(n=r.userData)!=null&&n.update&&/mist/i.test(r.name||"")&&r.parent===t&&(r.visible=!1)});for(const r of t.children)r.isMesh&&((o=(s=r.material)==null?void 0:s.uniforms)!=null&&o.uSpeed)&&r!==e&&(r.visible=!1)}function io(t,{quality:e}={}){let s=null,o=null,r=!1;const n=we.tier||(e==="low"?"low":"high"),i=xt[n]||xt.high,a=Ne("tod")?Ne("tod")!=="day":Ht(),l=Ne("rain")!=="0",h=t.root;qa(h),Ja(h),t.walk={seated:!0,bounds:[-.3,-.3,.3,.3],eye:1.2,floorY:()=>0,colliders:[],start:{position:[0,1.2,.02],target:[0,1.06,-1]},fov:64},t.env=t.env||{},t.env.fog=a?{color:1709104,density:.0026}:{color:6178386,density:.0024},t.env.background=a?395278:3811908;const c=Vt();c.uTunnel.value.set(...I.tunnel),c.uBridge.value.set(...I.bridge),c.uRamp.value=I.ramp,c.uEnd.value=I.end,c.uNight.value=a?1:0,c.uFogColor.value.setHex(t.env.fog.color,Xt),c.uFogDensity.value=t.env.fog.density;const m=new re;m.name="ride";const w=ba({midRow:i.midRow,farRow:i.farRow,signs:i.signs}),d=[],f=x=>{x&&(m.add(x),d.push(...x.userData.textures||[]))};f(ia(c)),f(Aa(c)),f(Ta(c)),f(la(c)),f(ca(c)),f(Ma(c,w,{facades:i.facades})),f(Pa(c,w)),f(Fa(c,I.tunnel)),f(Ea(c,I.bridge)),f(Ca(c,[{s:420,board:0},{s:I.tunnel[0]-170,board:0},{s:I.bridge[0]+90,board:1},{s:I.bridge[1]-260,board:2},{s:I.ramp+60,board:3}])),f(o=Ia(c,Ka(i.traffic),{trails:i.trails})),f(Yt(c,l?i.rain:0)),vt(m),h.add(m);const v={uniforms:{uWipe:{value:0},uWipeRate:{value:0}}},p=Qa(h),g=vt(Zt(c,v)),S=Qt();S.group.traverse(x=>{x.raycast=()=>{},x.userData.noCollide=!0});const z=Za({practicals:!!i.practicals});h.add(p.group,g,S.group,z.group);const y=ea(),u={t:0,chapter:1,station:0,roof:0,window:0,wipers:0,head:!0,arrived:!1,rain:0},M={roof:0,window:0},F=new Set,U=new Set,q=x=>{for(const R of U)try{R(x)}catch(C){console.error(C)}};let $=performance.now(),B=0,j=!1;const se=()=>{$=performance.now()};document.addEventListener("visibilitychange",se);const ne=(x,R={})=>q({kind:"toast",text:x,...R}),k={"radio:next":()=>{y.arm();const x=y.setStation(y.stationIndex+1===Be.length?0:y.stationIndex+1);return u.station=y.stationIndex,q({kind:"radio",station:u.station}),x.url?`${x.name} · "${x.track}", ${x.artist}`:"The radio clicks off. Just the road now."},"radio:off":()=>(y.arm(),y.setStation(0),u.station=0,q({kind:"radio",station:0}),"The radio clicks off. Just the road now."),"sunroof:toggle":()=>(y.arm(),y.click(),M.roof=M.roof>.5?0:1,M.roof?"The sunroof slides back. Cold air, and the towers leaning in overhead.":"The sunroof slides shut. The city sound drops away."),"window:toggle":()=>(y.arm(),y.click(),M.window=M.window>.5?0:1,M.window?"The window winds down. The wind comes in loud, smelling of rain and the sea.":"The window winds up. Quiet again."),"wipers:cycle":()=>(y.arm(),y.click("wiper"),u.wipers=(u.wipers+1)%3,u.wipers===0&&(j=!0),["Wipers off.","Wipers on.","Wipers fast."][u.wipers]+(u.rain<.05&&u.wipers?" The glass is dry; they squeak once and keep time.":"")),"lights:toggle":()=>(y.arm(),y.click(u.head?"off":"switch"),u.head=!u.head,u.head?"Headlamps on. The lane comes back out of the dark.":"Headlamps off. Between the street lamps the road goes dark; the car does not mind."),"charm:flick":()=>(p.flick(_()),"You flick the paper moon. It spins on its thread, and the dashboard light runs around its edge."),"route:show":()=>{const x=pt(u.t),R=Math.max(0,Math.round(Z-u.t));return u.arrived?"Main street, at the kerb. The route screen says: you have arrived.":`Chapter ${x.n} of 3, ${x.title}. Main street in ${Math.floor(R/60)}:${String(R%60).padStart(2,"0")}.`},"ride:restart":()=>(le.seek(0),F.clear(),"The car pulls away from the kerb again."),"lights:flash":()=>{if(y.arm(),y.click("switch"),s&&u.t<Je(s.t0))return"Wait for the last flash to finish.";const x=c.uD.value,R=c.uT.value,C=o?_a(o.userData.plan,L=>Oa(L,x,R)):null;s={t0:u.t,answer:C?C.index:null,said:!1};const H=!r;return r=!0,C?H?"The headlamps flash twice, quick, at the oncoming lane.":null:"The headlamps flash twice. Nothing near answers; the next car is too far down the road to see it."},horn:()=>(y.arm(),y.click(),null)},_=()=>performance.now()/1e3,le={get state(){return{...u,length:Ze,end:Z}},message:Oe,subscribe(x){return U.add(x),()=>U.delete(x)},use(x){var L,K,te,P;const R=(te=(K=(L=x==null?void 0:x.interactable)==null?void 0:L.primary)==null?void 0:K.effect)==null?void 0:te.device;if(!R||!k[R])return!1;const H=k[R]()||((P=x.lines)==null?void 0:P[0])||null;return H&&ne(H,{device:R}),!0},seek(x){u.t=Math.max(0,Math.min(Ze,x)),$=performance.now(),s=null,x<Ye.mid&&F.delete("mid"),x<Z&&(F.delete("arrive"),u.arrived=!1)},audio:y};t.ride=le;const E={pos:new ce,rx:0,ry:0,rz:0,on:!1,p0:new ce,r0:new Wt},Fe=(x,R,C,H)=>{const L=performance.now(),K=Math.min(1,(L-$)/1e3);$=L;const te=document.hidden||!!we.hold||!!we.settling;te||(u.t=Math.min(Ze,u.t+K));const P=u.t,W=ta(P),ae=Qe(P),pe=aa(P),ue=(Qe(P+.25)-Qe(P-.25))/.5;c.uT.value=L/1e3%3600,c.uD.value=W,c.uSpeed.value=ae,c.uCurve.value=pe,c.uHill.value=oa(P),c.uHeading.value=sa(P),u.rain=l?D.clamp((P-Ye.rain)/10,0,1)*(P>Z+2?.8:1):0,c.uRain.value=u.rain;const _e=s?Ua(P,s.t0):null,qe=_e===null?u.head:_e===1;s&&u.t>Je(s.t0)+.5&&(!s.said&&s.answer===null&&dt("car-lights",{answered:!1}),s=null),c.uHead.value=D.lerp(c.uHead.value,qe?1:0,Math.min(1,K*(_e===null?6:30))),u.roof+=D.clamp(M.roof-u.roof,-K*.7,K*.7),u.window+=D.clamp(M.window-u.window,-K*.6,K*.6);const Ge=[0,.75,1.35][u.wipers];if(Ge)B+=K*Ge,j=!1;else if(j){const V=Math.ceil(B);B=Math.min(V,B+K*.75),B>=V&&(j=!1)}v.uniforms.uWipe.value=B,v.uniforms.uWipeRate.value=Ge||(j?.75:0);const je=B%1,Tt=je<.5?je*2:2-je*2;for(const V of S.blades)V.rotation.z=Tt*Jt;if(p.update({t:P,roof:u.roof,window:u.window,curve:pe,speed:ae,accel:ue,head:qe},L/1e3),o!=null&&o.userData.setFlash){const V=!!s&&s.answer!==null&&P<Je(s.t0)&&$a(s.t0).some(Ce=>Ce.whose==="theirs"&&Ce.lit&&P>=Ce.from&&P<Ce.to);o.userData.setFlash(V?s.answer:-1),V&&!s.said&&(s.said=!0,dt("car-lights",{answered:!0}),ne("Across the median an oncoming car flashes back, twice.",{device:"lights:flash"}))}const me=pt(P),He=Math.max(0,Math.round(Z-P)),Re=u.arrived||He===0;p.screen.draw({station:u.station,beat:u.station?Math.floor(L/500):0,chapter:me.n,done:Re,title:Re?"Arrived":`${me.n} · ${me.title}`,progress:Re?1:Math.min(1,P/Z),eta:Re?"Main street, at the kerb":`Main street ${Math.floor(He/60)}:${String(He%60).padStart(2,"0")}`,clock:new Date().toTimeString().slice(0,5)});const X=W>I.tunnel[0]&&W<I.tunnel[1]?1:0,Me=W>I.bridge[0]+40&&W<I.bridge[1]-40?1:0,Ft=W%ie/ie,De=Math.exp(-(((Ft-.5)*ie/7)**2)),rt=Math.exp(-(((W%8-4)/2.2)**2)),{key:lt,hemi:Xe,pool:Et,mag:ct,fill:ft,win:Rt}=z;lt.intensity=X?.6+.9*rt:(Me?.95:1.1)+.35*De,lt.color.setHex(X?16754768:Me?12110079:a?16758984:16765620),Xe.intensity=X?.2+.35*rt:a?Me?.42:.3+.22*De:.5+.1*De,Xe.color.setHex(X?16752736:a?4999256:8813700),Rt.intensity=a||X?0:.95,Xe.groundColor.setHex(Me?932410:X?3810320:2102296),Et.intensity=(X?25:60)*(qe?1:.35);const Dt=Math.floor(W/18)%3;ct.color.setHex(X?16748608:Me?4247776:[16730832,4905215,16742970][Dt]),ct.intensity=X?10:30;const Ct=(a?.52:.85)*(X?.85:we.still?1:.94+.16*De);if(ft.intensity=D.lerp(ft.intensity,Ct,Math.min(1,K*8)),y.update({speed:ae,wind:Math.max(u.window,u.roof*.6),rain:u.rain,tunnel:X,paused:te}),H!=null&&H.warp&&Pt(H.warp,{v:ae,accel:ue,tun:X,D:W,camera:C}),(me.n!==u.chapter||!F.has("chapter1"))&&(u.chapter=me.n,F.add("chapter1"),q({kind:"chapter",chapter:me})),!F.has("start")&&P>2.5&&(F.add("start"),Ve("ride:start",{place:"car-1",chapters:St.length,length:Z})),!F.has("mid")&&P>=Ye.mid&&(F.add("mid"),Ve("ride:mid",{place:"car-1",where:"bay-bridge",hie:Oe.from,message:Oe.text}),q({kind:"message",message:Oe})),!F.has("arrive")&&P>=Z&&(F.add("arrive"),u.arrived=!0,Ve("ride:arrive",{place:"car-1",to:"street-1"}),q({kind:"arrive"})),C&&!we.still){const V=Math.min(1,ae/20);E.pos.set(Math.sin(L*.0021)*.002*V,(Math.sin(L*.0083)*.0022+Math.sin(L*.0191)*.0011)*V+(At(L)-.5)*6e-4*V,0),E.rz=D.clamp(-pe*ae*ae*.035,-.035,.035),E.ry=D.clamp(pe*18,-.03,.03),E.rx=D.clamp(-ue*.004,-.02,.02),E.p0.copy(C.position),E.r0.copy(C.rotation),C.position.add(E.pos),C.rotation.x+=E.rx,C.rotation.y+=E.ry,C.rotation.z+=E.rz,E.on=!0}},kt=Number(Ne("warpBridge")??.2),[nt,it]=I.bridge,Ee=new ce,Pt=(x,{v:R,accel:C,tun:H,D:L,camera:K})=>{const te=we.still||n==="software"||!K,P=D.smoothstep(R,17,25),W=D.clamp(C/3,0,1),ae=L-I.tunnel[1],pe=D.smoothstep(L,nt+40,nt+140)*(1-D.smoothstep(L,it-120,it-40));if(x.amount=te?0:Math.min(.85,D.lerp(.5,kt,pe)*P+.3*W+.25*H),x.lines=te?0:Math.min(.6,D.smoothstep(C,.3,1)*P+.35*H),x.flash=te||ae<0?0:.8*Math.exp(-ae/10),x.near=2.5,!te){const ue=D.smoothstep(-K.getWorldDirection(Ee).z,.35,.75);x.amount*=ue,x.lines*=ue,Ee.set(0,1.2,-100).project(K),x.center[0]=D.clamp(Ee.x*.5+.5,0,1),x.center[1]=D.clamp(Ee.y*.5+.5,0,1)}},At=x=>{const R=Math.sin(x*12.9898)*43758.5453;return R-Math.floor(R)};t.update=Fe,t.afterRender=x=>{E.on&&(x.position.copy(E.p0),x.rotation.copy(E.r0),E.on=!1)};const $e=t.dispose;return t.dispose=()=>{$e==null||$e(),document.removeEventListener("visibilitychange",se),y.dispose(),p.dispose(),U.clear(),m.traverse(x=>{x.isMesh&&(x.geometry.dispose(),x.material.dispose())});for(const x of d)x.dispose();g.geometry.dispose(),g.material.dispose(),S.material.dispose()},le}export{io as attachRide};
