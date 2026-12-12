import{G as re,m as T,Y as Ct,J as Nt,$ as at,a8 as ht,a6 as ve,a7 as A,bU as Ke,bm as ee,n as Se,X as he,U as be,i as Lt,S as Ae,N as Bt,aj as qt,L as Kt,k as It,ac as Ie,z as yt,bV as $t,ae as bt,V as fe,h as et,ad as Pe,af as Ut,ao as _t,be as O,a3 as Xt,a4 as We,Z as Ce,a9 as Gt,ak as jt,aG as we,bW as Ht,bl as Wt,as as Vt,bX as dt,bY as Ve}from"./index-D79zaLiM.js";import{r as X,b as Yt,c as Zt,i as vt,d as Jt,e as Qt,f as ea,S as ta}from"./tick-B7sVxmQ2.js";import{R as Z,S as Be,C as St,Z as K,M as Ye,a as Ze,c as aa,d as oa,s as Je,b as sa,h as na,e as ia,f as ut}from"./route-CAiWS2HW.js";import{Y as ra,Z as la}from"./WorldCanvas-pHO2sizu.js";import{paintCluster as ca}from"./ctex-CbIcvROu.js";import"./react-three-fiber.esm-oSoGSIzJ.js";import"./mats-C1viMzhe.js";import"./surfaces-B0G7vtkQ.js";import"./pbr-BSquljPI.js";import"./texlocal-B1jR-nsK.js";import"./decals-CJeELJCS.js";const pt=(7*Math.PI/6+.45)/(2*Math.PI);function fa(t,e=!1){const s=new re;s.name="ride-sky";const o=e&&ra();o&&(s.userData.textures=[o]);const r=new T(new Ct(900,32,16),X({uniforms:e?{...t,uCloudField:{value:o},uCloudShape:{value:new Nt(1.1,.68,1.24,12)}}:t,side:ht,depthWrite:!1,vertexShader:`
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          float c = cos(uHeading), s = sin(uHeading);
          vec3 p = vec3(c * position.x - s * position.z, position.y, s * position.x + c * position.z);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.);
          gl_Position.z = gl_Position.w * 0.99999;
        }`,fragmentShader:`
        varying vec3 vDir;
        ${e?`
        #define uTime uT
        #define uBcCover (.006+.066*uRain)
        #define uBcShade mix(vec3(.36,.19,.34),vec3(.122,.058,.165),uNight)
        #define uBcAlpha (.84+.13*uRain)
        #define uBcLit mix(vec3(.82,.43,.42),vec3(.252,.218,.412),uNight)
        #define uBcWarm mix(vec3(1.,.68,.4),vec3(.632,.686,.837),uNight)
        #define uSunDir vec3(-.42,.38,-.82)
        vec3 bcLight(){ return uSunDir; }
        ${la}
        `:""}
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
          ${e?`
          vec4 bank=bcClouds(d);
          col=mix(col,bank.rgb,bank.a);
          `:`
          // clouds lit from below by the city: thin bands drifting (value noise: the raw cells were 24 x 6 degree
          // rectangles, read as pink panels hung in the sky, twice as bright in the rain)
          vec2 cq = vec2(g.x * .02 + uT * .01, g.y * .08), ci = floor(cq), cf = fract(cq);
          cf = cf * cf * (3. - 2. * cf);
          float cn = mix(mix(hash12(ci), hash12(ci + vec2(1., 0.)), cf.x), mix(hash12(ci + vec2(0., 1.)), hash12(ci + vec2(1., 1.)), cf.x), cf.y);
          float cl = smoothstep(.5, .85, cn) * smoothstep(.0, .1, h) * (1. - smoothstep(.25, .5, h));
          col += vec3(.35, .12, .28) * cl * .25 * (1. + uRain);
          `}
          gl_FragColor = lin(col);
        }`}));r.renderOrder=-10,s.add(r);const n=new T(new at(650,650,260,96,1,!0),X({uniforms:t,side:ht,transparent:!0,depthWrite:!1,vertexShader:`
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
          float d1 = abs(fract((wcol + .5) / 100. - ${pt.toFixed(4)} + .5) - .5);
          float d2 = abs(fract((floor(u / 6.) + .5) / 150. - ${pt.toFixed(4)} + .5) - .5);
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
        }`}));return n.renderOrder=-9,s.add(n),s}const Me={mid:-3.6,far:-7.2,oncoming:[-12.2,-15.8,-19.2],parapet:4.6,median:-9.8},ie=32,ye=760,ze=14;function ha(t,e,s=190){const o=new Se(e-t,ye,1,s);return o.rotateX(-Math.PI/2),o.translate((t+e)/2,0,ze-ye/2),o}function da(t){const e=new re;e.name="ride-road";const s=new T(ha(-22,5.2),X({uniforms:t,vertexShader:`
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
        float squareOf(float x){return x*x;}
        float band(float x, float a, float b) {
          float w=min(.23,.5*fwidth(x)+.002);
          return smoothstep(a-w,a+w,x)-smoothstep(b-w,b+w,x);
        }
        float grit(vec2 q){
          vec2 c=floor(q),f=fract(q);
          f=f*f*(3.-2.*f);
          float v=mix(mix(hash12(c),hash12(c+vec2(1.,0.)),f.x),
                      mix(hash12(c+vec2(0.,1.)),hash12(c+1.),f.x),f.y);
          return (v-.5)*(1.-smoothstep(.43,2.,length(fwidth(q))));
        }
        void main() {
          float x = vP.x, s = vS, a = max(-vP.z, 0.);
          float tun = inTunnel(s), bri = onBridge(s);
          // asphalt: dark, fine grain, darker in the wheel tracks
          vec2 track=vec2(x,s);
          float aggregate=grit(track*18.);
          float grain=.025+.057*aggregate;
          float film=grit(track*vec2(3.6,1.42))+.65*grit(track*vec2(13.,6.2));
          vec3 col = vec3(.055, .05, .07) + grain;
          col *= 1. - .25 * (exp(-squareOf((x - .8) * 2.2)) + exp(-squareOf((x + .8) * 2.2)));
          // edge lines (solid) and lane dashes (4.5 m in 12 m)
          float line = band(x, -9.15, -8.98) + band(x, 1.8, 1.95) + band(x, -10.9, -10.75) + band(x, -20.9, -20.75);
          float dash = (band(x, -1.88, -1.72) + band(x, -5.48, -5.32) + band(x, -14.08, -13.92) + band(x, -17.58, -17.42)) * step(fract(s / 12.), .38);
          float paint = clamp(line + dash, 0., 1.);
          // the median and the shoulder are rougher concrete
          col *= mix(1., 1.25, band(x, -10.2, -9.4) + band(x, 1.95, 4.4) * .5);
          // light: lamp pools every 32 m (pink-white), the tunnel's sodium bands, our headlights
          float lp = mod(s + 18., ${ie}.) - 16., lq = mod(s + 2., ${ie}.) - 16.;
          float poolR = exp(-squareOf(lp / 9.)) * exp(-squareOf((x - 1.5) / 6.));
          float poolL = exp(-squareOf(lq / 9.)) * exp(-squareOf((x + 7.2) / 6.5));
          vec3 lamp = vec3(1., .72, .8) * (poolR + poolL) * (1. - tun) * .55;
          float sod = exp(-squareOf((mod(s, 8.) - 4.) / 2.2)) * tun;
          lamp += vec3(1., .55, .18) * (.25 + .5 * sod) * tun;
          // headlights: a warm fan ahead of the car in our lane
          float fan = smoothstep(2.5, 6., a) * exp(-squareOf(max(a - 14., 0.) / 26.)) * exp(-squareOf(x / (1.2 + a * .07)));
          lamp += vec3(1., .93, .8) * fan * uHead * (.55 - .3 * tun);
          col += col * lamp * 6. + lamp * .05;
          // the paint is lit like the asphalt but by a gain that saturates: under a lamp or the headlights a line is a
          // pale stripe, not a white bloom (a straight lit gain on near-white paint blew out to a pink-white halo)
          float gain = 1. + 6. * dot(lamp, vec3(.3, .5, .2));
          col = mix(col, vec3(.8, .75, .76) * (.3 + .45 * gain / (1. + .45 * gain)) + lamp * .03, paint * .85);
          // wet: reflections stretched toward the eye (lamp heads, the tail lamps ahead, the neon of the canyon)
          float wet = .22 + .78 * uRain; // dry road a faint sheen, the rain takes it to full
          float wetX=x+film*.35+aggregate*.43;
          float refR = exp(-squareOf((wetX - 2.3) / .35)) * exp(-squareOf(lp / 14.)) * smoothstep(0., 30., a);
          float refL = exp(-squareOf((wetX + 7.2) / .35)) * exp(-squareOf(lq / 14.)) * smoothstep(0., 30., a);
          vec3 refl = vec3(1., .75, .85) * (refR + refL) * (1. - tun);
          float tail = (exp(-squareOf((wetX - .75) / .26)) + exp(-squareOf((wetX + .45) / .26))) * (1.-smoothstep(12., 19., a)) * smoothstep(2., 9., a);
          refl += vec3(1., .12, .15) * tail * .71;
          refl += vec3(1., .5, .15) * sod * exp(-squareOf((wetX + 3.) / 7.)) * .4;
          // the canyon's neon smeared on the wet road near the barriers
          float neon = (1. - tun) * (1. - bri) * (exp(-squareOf((wetX + 8.4) / 1.2)) + exp(-squareOf((wetX - 3.6) / 1.2))) * .3 * step(.45, hash11(floor(s / 18.))) * smoothstep(4., 40., a);
          float hue = hash11(floor(s / 18.));
          vec3 nc = mix(vec3(1., .2, .75), vec3(.2, .85, 1.), step(.5, hue));
          refl += nc * neon;
          float sheen=clamp(.83+film*.91+aggregate*1.28,.14,1.5);
          col += refl*wet*sheen*(1.-paint*.47);
          col += vec3(.43,.55,.68)*uRain*smoothstep(.41,.54,aggregate)*max(film,.0);
          float d = length(vec3(vP.x, 1.2, vP.z));
          col = mix(col, uFogColor, fogOf(d));
          gl_FragColor = lin(col);
        }`}));s.name="ride-road-deck",e.add(s);const o=new ve,r=[],n=[],i=(h,c,m,w)=>{for(let f=0;f<190;f++){const v=ze-ye*f/190,u=ze-ye*(f+1)/190;r.push(h,c,v,h,m,v,h,c,u,h,m,v,h,m,u,h,c,u);for(let g=0;g<6;g++)n.push(w)}},a=(h,c,m,w)=>{for(let f=0;f<190;f++){const v=ze-ye*f/190,u=ze-ye*(f+1)/190;r.push(h,m,v,c,m,v,h,m,u,c,m,v,c,m,u,h,m,u);for(let g=0;g<6;g++)n.push(w)}};i(-9.4,0,.85,0),i(-10.2,0,.85,0),a(-10.2,-9.4,.85,1),i(4.4,0,1.15,2),a(4.4,4.9,1.15,3),i(4.9,-1.2,1.15,2),i(-22,-1.2,.9,2),i(5.2,-1.4,0,4),o.setAttribute("position",new A(r,3)),o.setAttribute("kind",new A(n,1));const l=new T(o,X({uniforms:t,side:he,vertexShader:`
        attribute float kind;
        varying vec3 vP;
        varying float vS, vK;
        void main() {
          vS = uD - position.z; vK = kind; vP = position;
          vec3 rail=position;
          if(kind<1.5)rail.y*=1.-.235*onBridge(vS);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(bend(rail), 1.);
        }`,fragmentShader:`
        varying vec3 vP;
        varying float vS, vK;
        void main() {
          float tun = inTunnel(vS);
          // Open rail sections reveal the bay but retain the deck, coping and posts.
          if(onBridge(vS)>.94 && (vK<.5 || abs(vK-2.)<.5)){
            float lip=vK<.5?.74:(vP.x>0.?1.03:.8);
            float post=abs(fract(vS/4.)-.5);
            if(vP.y>.17 && vP.y<lip && post>.027) discard;
          }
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
        }`}));return l.name="ride-barriers",e.add(l),e}function va(t){const e=[],s=(h,c,m,w,d,f,v)=>{const u=new be(h,c,m);u.translate(w,d,f),u.setAttribute("glow",new A(new Array(u.attributes.position.count).fill(v),1)),u.deleteAttribute("uv"),e.push(u)};s(.22,10,.22,0,5,0,0),s(2.8,.14,.14,-1.4,9.8,0,0),s(.9,.12,.38,-2.6,9.68,0,1);const o=ot(e),r=Math.ceil(760/ie),n=r*2,i=new Ke;i.index=o.index;for(const h of Object.keys(o.attributes))i.setAttribute(h,o.attributes[h]);const a=new Float32Array(n*3);for(let h=0;h<r;h++)a.set([Me.parapet+.2,-h*ie+2,1],h*3),a.set([Me.median,-h*ie-14,-1],(r+h)*3);i.setAttribute("slot",new ee(a,3)),i.instanceCount=n;const l=new T(i,X({uniforms:t,vertexShader:`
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
        }`}));return l.name="ride-lamps",l}function ot(t){const e=Object.keys(t[0].attributes),s=new ve;let o=0;const r=[],n=Object.fromEntries(e.map(i=>[i,[]]));for(const i of t){const a=i;for(const l of e)n[l].push(...a.attributes[l].array);if(a.index)for(const l of a.index.array)r.push(l+o);else for(let l=0;l<a.attributes.position.count;l++)r.push(l+o);o+=a.attributes.position.count}for(const i of e)s.setAttribute(i,new A(n[i],t[0].attributes[i].itemSize));return s.setIndex(r),s}const ge={GLASS:1,OFFICE:3};function ua(t){let e=t>>>0;return function(){e=e+1831565813>>>0;let o=e;return o=Math.imul(o^o>>>15,o|1),o^=o+Math.imul(o^o>>>7,o|61),((o^o>>>14)>>>0)/4294967296}}const b=(t,e,s)=>e+(s-e)*t();function pa(t,e){for(let s=e.length-1;s>0;s--){const o=Math.floor(t()*(s+1));[e[s],e[o]]=[e[o],e[s]]}return e}const ma=(t,e=0)=>ua(Math.floor(t*2**31)^e*2654435761),J=(t,e,s,o,r,n,i={})=>({x:t,z:e,w:s,d:o,y0:r,y1:n,...i}),N=(t,e,s,o,r,n,i,a={})=>({x:t,z:e,w:s,d:o,y0:r,y1:n,kind:i,feat:!0,...a});function qe(t,e=.6,s=.7){return N(t.x,t.z,t.w+e*2,t.d+e*2,t.y1-s,t.y1,"clad")}function xe(t,e,s,o){const r=t(),n=e.y1;if(r<.3){const i=b(t,9,o?26:16),a=Math.min(1.6,e.w*.08);for(const[l,h]of[[-1,-1],[1,-1],[-1,1],[1,1]])s.push(N(e.x+l*(e.w/2-a/2),e.z+h*(e.d/2-a/2),a,a,n,n+i,"clad"));s.push(N(e.x,e.z-e.d/2+a/2,e.w,a,n+i-1.4,n+i,"led")),s.push(N(e.x,e.z+e.d/2-a/2,e.w,a,n+i-1.4,n+i,"led")),s.push(N(e.x-e.w/2+a/2,e.z,a,e.d-2*a,n+i-1.4,n+i,"led")),s.push(N(e.x+e.w/2-a/2,e.z,a,e.d-2*a,n+i-1.4,n+i,"led")),s.push(N(e.x,e.z,e.w*.45,e.d*.45,n,n+b(t,4,7),"plant"))}else if(r<.55){const i=b(t,6,9);s.push(N(e.x,e.z,e.w-1.2,e.d-1.2,n,n+i,"louvre"));const a=b(t,.62,.8);s.push(N(e.x,e.z,e.w*a,e.d*a,n+i,n+i+b(t,8,o?22:12),"led"))}else if(r<.8){let i=e.w,a=e.d,l=n;const h=2+Math.floor(t()*2);for(let c=0;c<h;c++){i*=b(t,.68,.82),a*=b(t,.68,.82);const m=b(t,5,10);s.push(N(e.x,e.z,i,a,l,l+m,c===h-1?"led":"louvre")),l+=m}}else s.push(qe(e,.5,.9)),s.push(N(e.x+b(t,-.15,.15)*e.w,e.z+b(t,-.15,.15)*e.d,e.w*b(t,.3,.5),e.d*b(t,.3,.5),n,n+b(t,4,8),"plant"));o&&t()<.75&&s.push(N(e.x,e.z,1.6,1.6,n,n+b(t,24,70),"clad",{mast:!0}))}function wa(t,e,s,o){const{x:r,z:n,w:i,d:a}=e,l=[J(r,n,i,a,0,o)],h=t(),c=s>300,m=Math.max(i,a)>46,w=i>=a;if(h<.24||h<.4&&!m){const d=Math.min(i,a)*b(t,.55,.8);let f=Math.min(i-4,d*b(t,.9,1.3)),v=Math.min(a-4,d),u=o;const g=s>400?3:s>200?2:1,S=b(t,-.12,.12)*(i-f),z=b(t,-.12,.12)*(a-v);for(let y=0;y<g;y++){const p=y===g-1?s:u+(s-u)*b(t,.45,.65),k=J(r+S,n+z,f,v,u,p);l.push(k),y<g-1?(t()<.6&&(k.y1=p-b(t,4,7),l.push(N(k.x,k.z,f-.8,v-.8,k.y1,p,"louvre"))),l.push(qe({...k,y1:p},.8,.9))):xe(t,k,l,c),u=p,f*=b(t,.7,.86),v*=b(t,.7,.86)}}else if(h<.5){const d=s>380?5:s>200?4:3;let f=o;const v=s-o;for(let u=0;u<d;u++){const g=u===d-1?s-f:v/d*b(t,.8,1.2),S=Math.min(i-2,i*b(t,.5,.82)),z=Math.min(a-2,a*b(t,.5,.82)),y=b(t,-1,1)*Math.max(0,(i-S)/2-1),p=b(t,-1,1)*Math.max(0,(a-z)/2-1),k=J(r+y,n+p,S,z,f,f+g,{style:u%2?ge.OFFICE:ge.GLASS});if(l.push(k),u<d-1&&t()<.55){const F=b(t,4.5,8);k.y1-=F,l.push(N(k.x,k.z,S*.55,z*.55,k.y1,k.y1+F,t()<.5?"louvre":void 0,{style:ge.GLASS}))}l.push(qe(k,.4,.8)),u===d-1&&xe(t,k,l,c),f+=g}}else if(h<.7&&m){const d=w?i:a,f=w?a:i,v=Math.max(9,d*b(t,.14,.22)),u=(d-v)/2-2,g=Math.min(f-4,u*b(t,.8,1.2)),S=s*b(t,.78,.95),z=B=>w?[r+B*(v/2+u/2),n]:[r,n+B*(v/2+u/2)],[y,p]=z(-1),[k,F]=z(1),I=J(y,p,w?u:g,w?g:u,o,s),_=J(k,F,w?g:u,w?g:u,o,S,{style:ge.GLASS});l.push(I,_);const $=1+Math.floor(t()*3);for(let B=0;B<$;B++){const G=o+(S-o)*b(t,.3,.85),se=b(t,7,11),ne=b(t,5,8);l.push(N(r,n,w?v+2:se,w?se:v+2,G,G+ne,void 0,{style:ge.GLASS})),l.push(N(r,n,w?v+2.4:se+.8,w?se+.8:v+2.4,G-.8,G,"clad"))}xe(t,I,l,c),xe(t,_,l,c&&S>300)}else if(h<.85){const d=w?i-6:a-6,f=Math.min((w?a:i)-6,b(t,18,28)),v=J(r,n,w?d:f,w?f:d,o,s);l.push(v);const u=b(t,3.6,6.2),g=b(t,.7,1.4),S=Math.floor(d/u);for(let z=0;z<=S;z++){const y=-d/2+(d-S*u)/2+z*u;for(const p of[-1,1])w?l.push(N(r+y,n+p*(f/2+g/2),.45,g,o+2,s-1.5,"clad")):l.push(N(r+p*(f/2+g/2),n+y,g,.45,o+2,s-1.5,"clad"))}xe(t,v,l,c)}else{const d=Math.min(i,a)*b(t,.42,.55),f=J(r,n,d,d,o,s);l.push(f);const v=pa(t,[[1,0],[-1,0],[0,1],[0,-1]]).slice(0,2+Math.floor(t()*3));for(const[u,g]of v){const S=(u?i:a)/2-2,z=S-d/2;if(z<6)continue;const y=d*b(t,.55,.8),p=o+(s-o)*b(t,.3,.7),k=J(r+u*(d/2+z/2),n+g*(d/2+z/2),u?z:y,g?z:y,o,p,{feat:!0,style:ge.OFFICE});l.push(k,qe(k,.4,.8))}xe(t,f,l,c)}return l}function ga(t,e,s,o,r,n,i){const a=[J(e,s,o,r,0,n)],l=t();return l<.35&&n>60?(a[0].y1=n*b(t,.55,.75),a.push(J(e+b(t,-.15,.15)*o,s+b(t,-.15,.15)*r,o*b(t,.55,.8),r*b(t,.55,.8),a[0].y1,n))):l<.5&&n>80&&a.push(J(e,s,o*.7,r*.7,n,n+b(t,8,30),{feat:!0,kind:"led"})),a}function xa(t,e=-46){const s=t.h-e,o=ma(t.seed,71+t.row),n=(t.row>=2?ga(o,0,0,t.w,t.d,s):wa(o,{x:0,z:0,w:t.w,d:t.d},s,Math.min(12,s*.12))).filter(c=>[c.x,c.z,c.w,c.d,c.y0,c.y1].every(Number.isFinite)&&c.w>.05&&c.d>.05&&c.y1-c.y0>.05),i=n.filter(c=>!c.feat),a=n.filter(c=>c.feat),l=t.row>=2?2:t.row===1?10:12,h=a.length<=l?a:[...a.slice(0,Math.floor(l/2)),...a.slice(-Math.ceil(l/2))];return[...i,...h]}function ya(t,e=-46){return t.flatMap(s=>xa(s,e).map(o=>({parent:s,block:o})))}const st=720,kt=40,oe=-46,Q=170,ba=150,Sa=.6,ce=5;function ka(t){let e=t>>>0;return()=>{e=e+1831565813>>>0;let s=e;return s=Math.imul(s^s>>>15,s|1),s^=s+Math.imul(s^s>>>7,s|61),((s^s>>>14)>>>0)/4294967296}}const za=[{face:9.5,side:1,w:[9,18],d:[10,22],h:[22,95],row:0},{face:34,side:1,w:[12,26],d:[14,30],h:[45,170],row:1},{face:-25,side:-1,w:[9,18],d:[10,22],h:[22,95],row:0},{face:-52,side:-1,w:[12,26],d:[14,30],h:[45,170],row:1},{face:92,side:1,w:[20,34],d:[18,34],h:[80,205],row:2},{face:-112,side:-1,w:[20,34],d:[18,34],h:[80,205],row:2}];function Ma(t){const e=ka(20261020),s=[],o=[];for(const r of za){if(r.row===1&&!t.midRow||r.row===2&&!t.farRow)continue;let n=0;for(;n<st-8;){const i=r.w[0]+e()*(r.w[1]-r.w[0]),a=r.d[0]+e()*(r.d[1]-r.d[0]),l=r.h[0]+Math.pow(e(),1.6)*(r.h[1]-r.h[0]),h=r.row===2?10+e()*14:1.5+e()*(r.row?10:5),c=r.face+r.side*(a/2+e()*(r.row?14:3)),m=-(n+i/2);if(s.push({x:c,z:m,w:a,d:i,h:l,seed:e(),row:r.row,side:r.side}),r.row===0&&t.signs&&e()<.62){const w=1+(e()<.3?1:0);for(let d=0;d<w;d++){const f=c-r.side*(a/2)-r.side*1.1;o.push({x:f,z:m+i/2-.5-d*(i-1),y:7+e()*14,cell:Math.floor(e()*16),seed:e(),side:r.side})}}n+=i+h}}return{towers:s,signs:o}}function Pa(t){const e={value:0};if(!t)return{a:null,m:null,ready:e,textures:[]};const s=new Lt;let o=2;const r=()=>{--o===0&&(e.value=1)},n=l=>{o=-1,console.warn("ride facade texture failed; procedural fallback retained",l)},i=s.load(new URL("./places/ride/facades_albedo.webp",document.baseURI).href,r,void 0,n),a=s.load(new URL("./places/ride/facades_mask.webp",document.baseURI).href,r,void 0,n);for(const[l,h]of[[i,Ae],[a,Bt]])l.colorSpace=h,l.wrapS=l.wrapT=qt,l.minFilter=Kt,l.magFilter=It,l.anisotropy=4,l.flipY=!1,l.generateMipmaps=!0;return{a:i,m:a,ready:e,textures:[i,a]}}function Ta(t,e,{facades:s=!0}={}){const o=new be(1,1,1);o.translate(0,.5,0);const r=new Ke;r.index=o.index,r.setAttribute("position",o.attributes.position),r.setAttribute("normal",o.attributes.normal);const n=ya(e.towers,oe),i=Pa(s),a=n.length,l=new Float32Array(a*4),h=new Float32Array(a*4),c=new Float32Array(a*4),m=new Float32Array(a*4),w={clad:1,louvre:2,led:3,plant:4};n.forEach(({parent:f,block:v},u)=>{l.set([f.x,f.z,f.w,f.d],u*4),h.set([f.h,f.seed,f.row,f.side],u*4),c.set([v.x,v.z,v.y0,v.y1],u*4),m.set([v.w,v.d,w[v.kind]||0,v.feat?1:0],u*4)}),r.setAttribute("aBox",new ee(l,4)),r.setAttribute("aMeta",new ee(h,4)),r.setAttribute("aMass",new ee(c,4)),r.setAttribute("aSize",new ee(m,4)),r.instanceCount=a;const d=new T(r,X({uniforms:{...t,uFacadeA:{value:i.a},uFacadeM:{value:i.m},uFacadeReady:i.ready},vertexShader:`
        attribute vec4 aBox;
        attribute vec4 aMeta;
        attribute vec4 aMass;
        attribute vec4 aSize;
        varying vec3 vP, vN, vL;
        varying float vSeed, vH, vS, vRow, vKind, vTop, vFeat, vShore;
        void main() {
          float h = aMeta.x, seed = aMeta.y, row = aMeta.z, side = aMeta.w;
          float zc = wrapZ(aBox.y, ${st}., ${kt}.);
          float s = uD - zc;
          float bri = onBridge(s);
          float ms = mainStreet(s);
          // the far-shore district: right-hand back rows step out and sink only partway (their feet under the shore)
          float shore = step(.5, row) * step(0., side) * step(hash11(seed * 61.), ${Sa});
          float x = aBox.x - side * ms * (row < .5 ? 2.5 : 10.) + shore * bri * ${ba}.;
          float hh = h * (1. - .25 * ms * max(0., 1. - row));
          float hs = (hh - ${oe}.) / (h - ${oe}.);
          float bh = aMass.w - aMass.z;
          vec3 p = position * vec3(aSize.x, bh * hs, aSize.y);
          p.y += ${oe}. + aMass.z * hs;
          p.y -= bri * mix(hh + 120., hh * .5 + 10., shore); // the terrace (buildShore) hides the feet
          vShore = shore * bri;
          p.x += x + aMass.x;
          p.z += zc + aMass.y;
          vL = vec3(aMass.x + position.x * aSize.x, ${oe}. + (aMass.z + position.y * bh) * hs, aMass.y + position.z * aSize.y);
          vN = normal;
          vSeed = floor(seed * 4096.) / 4096.;
          vH = hh;
          vTop = ${oe}. + aMass.w * hs;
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
          c += vec3(.22, .08, .18) * exp(-(v - ${oe}.) / 40.) * .6;
          // on the far-shore terrace: the street at the tower's foot lights its lowest floors (shopfronts, lamps)
          c += vec3(1., .62, .38) * .32 * exp(-max(vP.y - ${ce}., 0.) / 7.) * vShore * mix(.4, 1., uNight);
          float d = length(vP);
          c = mix(c, uFogColor, fogOf(d) * (1. - lit * pane * .15));
          // dusk air: the farther towers (and the back row) fade into a lighter haze, the near ones keep their shade
          float air = (1. - uNight) * (1. - exp(-d / 240.)) * (.5 + .25 * vRow);
          c = mix(c, vec3(.66, .53, .5), air);
          gl_FragColor = lin(c);
        }`}));return d.name="ride-towers",d.userData.textures=i.textures,d.userData.stats={parentTowers:e.towers.length,instances:a,draws:1,triangles:a*12},d}const Aa=["HOTEL","BAR","24H","KTV","NOODLE","CAFE","ARCADE","NOCTILUCA","JINRUI","GOODBOAT","TAXI","BOOKS","DINER","CLUB","LIVE","OPEN"],mt=["#ff4fb8","#4fe3ff","#ffb547","#9a7bff","#ff5a5a","#5affc8","#ff7ae0","#7ad0ff"];function Fa(){const t=document.createElement("canvas");t.width=1024,t.height=1024;const e=t.getContext("2d");e.fillStyle="#000",e.fillRect(0,0,1024,1024),Aa.forEach((o,r)=>{const n=r%8*128,i=Math.floor(r/8)*512,a=mt[r%mt.length];e.fillStyle="#0b0710",e.fillRect(n+10,i+10,108,492),e.strokeStyle=a,e.lineWidth=5,e.shadowColor=a,e.shadowBlur=16,e.strokeRect(n+16,i+16,96,480),e.fillStyle="#fff",e.font='bold 64px "Oxanium", "Big Shoulders Display", sans-serif',e.textAlign="center",e.textBaseline="middle";const l=o.split(""),h=Math.min(78,440/l.length);l.forEach((c,m)=>{e.shadowBlur=22,e.fillStyle=a,e.fillText(c,n+64,i+256-(l.length-1)*h/2+m*h),e.shadowBlur=0,e.fillStyle="#fff8",e.fillText(c,n+64,i+256-(l.length-1)*h/2+m*h)})});const s=new Ie(t);return s.colorSpace=Ae,s.anisotropy=4,s}function Ra(t,e){if(!e.signs.length)return null;const s=new Se(1.7,6.8),o=new Ke;o.index=s.index,o.setAttribute("position",s.attributes.position),o.setAttribute("uv",s.attributes.uv);const r=e.signs.length,n=new Float32Array(r*4),i=new Float32Array(r*2);e.signs.forEach((h,c)=>{n.set([h.x,h.z,h.y,h.cell],c*4),i.set([h.seed,h.side],c*2)}),o.setAttribute("aSign",new ee(n,4)),o.setAttribute("aMeta",new ee(i,2)),o.instanceCount=r;const a=Fa(),l=new T(o,X({uniforms:{...t,uAtlas:{value:a}},transparent:!0,depthWrite:!1,blending:yt,side:he,vertexShader:`
        attribute vec4 aSign;
        attribute vec2 aMeta;
        varying vec2 vUv;
        varying float vFl, vFog;
        void main() {
          float zc = wrapZ(aSign.y, ${st}., ${kt}.);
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
        }`}));return l.name="ride-signs",l.userData.textures=[a],l}function Ea(t){const e=new Se(2400,2400,1,480);e.rotateX(-Math.PI/2),e.translate(0,oe+6,-800);const s=new T(e,X({uniforms:t,vertexShader:`
        varying vec3 vP;
        void main() {
          vP=position;
          // The bay is six metres below the deck. Ease back to the lower
          // district beneath the two abutments outside the open rails.
          vP.y+=34.*onBridge(uD-position.z);
          gl_Position=projectionMatrix*modelViewMatrix*vec4(vP,1.);
        }`,fragmentShader:`
        varying vec3 vP;
        float chop(vec2 p){
          vec2 i=floor(p), f=fract(p);
          f=f*f*(3.-2.*f);
          return mix(mix(hash12(i),hash12(i+vec2(1.,0.)),f.x),
                     mix(hash12(i+vec2(0.,1.)),hash12(i+1.),f.x),f.y)-.5;
        }
        vec2 swell(vec2 p,vec2 k,float amp){
          float phase=dot(p,k)-sqrt(9.81*length(k))*uT;
          float filterWidth=fwidth(phase);
          return normalize(k)*cos(phase)*amp*(1.-smoothstep(1.,4.5,filterWidth));
        }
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
          vec2 drift=q+vec2(-.58,.22)*uT;
          float n=chop(drift/26.)+.5;
          // The luminous shoal is strongest on the driver's side, where the
          // passenger is asked to look, beyond the opposing carriageway.
          float port=1.-smoothstep(-175.,-55.,x);
          float patchy=smoothstep(.36,1.5,w1*.38+n*1.1+.42*port);
          vec2 eddy=vec2(chop(drift*.28),chop(drift.yx*.42+3.52));
          vec2 p=q+eddy*1.77;
          vec2 tilt=swell(p,vec2(.18,.34),.043)+swell(p,vec2(-.63,.22),.051)
                   +swell(p,vec2(.17,1.72),.032)+swell(p,vec2(4.17,2.14),.031)
                   +swell(p,vec2(-6.3,8.52),.045*uRain);
          vec2 ripple=vec2(chop(drift*2.16),chop(drift.yx*2.53-6.1));
          tilt+=.105*eddy+.126*ripple*(1.-smoothstep(.31,1.6,length(fwidth(q))));
          vec3 N=normalize(vec3(-tilt.x,1.,tilt.y));
          vec3 V=normalize(cameraPosition-vP);
          vec3 R=reflect(-V,N);
          vec3 ray=refract(-V,N,.7502);
          float path=2.4/max(.22,-ray.y);
          vec2 plankton=drift+ray.xz*vec2(1.,-1.)*path+eddy*1.48;
          float glow=(patchy+.47*port)*(.72+.56*chop(plankton*.52)+.44*chop(plankton*.13));
          vec3 sea=vec3(.01,.045,.078)+vec3(.11,1.,.97)*glow*exp(-path*vec3(.8,.32,.3));
          float F=.022+.978*pow(1.-max(.0,dot(V,N)),5.);
          vec3 horizon=mix(vec3(.95,.47,.27),vec3(.55,.2,.37),uNight);
          vec3 sky=mix(horizon,vec3(.08,.11,.24),smoothstep(.0,.29,abs(R.y)));
          sea=mix(sea,sky,.08+(.58-.25*port)*F);
          // At the low seated angle the far bloom is only a few pixels high.
          // Preserve its emitted radiance even along the grazing sightline.
          sea+=vec3(.015,.46,.53)*port*glow;
          // Intersect the reflected ray with the illuminated quay. Match both
          // the pitch and outages of the actual lanterns on the wall.
          float reach=(${Q}.-x)/max(.08,R.x);
          float at=(s-reach*R.z)/11.;
          float lamp=step(.18,hash11(floor(at)*7.13));
          float y=vP.y+reach*R.y-${ce+.7};
          float dz=(fract(at)-.5)*11.;
          sea+=vec3(1.,.64,.36)*lamp*exp(-.22*dz*dz-.022*y*y)*smoothstep(.04,.38,R.x);
          // the far shore on the right (the towers kept there stand on it): the lower city's grid behind a lit quay.
          // The towers ahead are bent (glsl bend()), the plane is not: the quay follows the same bend.
          float ahead = max(-vP.z, 0.);
          float xs = x - uCurve * ahead * ahead;
          float land = smoothstep(${Q-1}., ${Q+1}., xs);
          float quay = exp(-pow((xs - ${Q+2}.) / 1.4, 2.)) * (.35 + .65 * smoothstep(.7, .95, fract(s / 11.)));
          sea = mix(sea, city * 1.3 + vec3(1., .8, .58) * quay * .9, land);
          vec3 c = mix(city, sea, bri);
          float d = length(vP - vec3(0., ${oe}., 0.));
          c = mix(c, uFogColor, fogOf(d) * .85);
          gl_FragColor = lin(c);
        }`}));return s.name="ride-ground",s.renderOrder=-8,s}function Oa(t){const e=[],s=[],i=ce+1.1,a=(c,m,w)=>{for(let d=60;d>-1100;d-=10){const f=d-10,v=[[...c,d],[...m,d],[...m,f],[...c,d],[...m,f],[...c,f]];for(const u of v)e.push(u[0],u[1],u[2]),s.push(w)}};a([Q,oe+4],[Q,i],0),a([Q,i],[Q+1.2,i],0),a([Q+1.2,ce],[Q+700,ce],1);const l=new ve;l.setAttribute("position",new A(e,3)),l.setAttribute("aF",new A(s,1));const h=new T(l,X({uniforms:t,side:he,vertexShader:`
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
            float head = exp(-pow(dz / .45, 2.) - pow((y - ${ce+.7}) / .3, 2.));
            float below = ${ce+.5} - y;
            float cone = exp(-pow(dz / (.8 + below * .35), 2.)) * exp(-max(below, 0.) / 9.) * step(0., below);
            c += on * (vec3(1., .82, .58) * head * 3. + vec3(1., .66, .4) * cone * .9) * mix(.35, 1., uNight);
            // where the wall stands in the bay: the plankton glow laps along its foot
            float lap = .6 + .4 * sin(s * .13 + uT * .7) * sin(s * .041 - uT * .3);
            c += vec3(.1, .95, .85) * .35 * lap * exp(-max(y + 6., 0.) / 1.5);
            // the parapet itself takes the lamps' light along its face
            c += vec3(.5, .38, .28) * .25 * step(${ce}., y) * (.4 + .6 * on * exp(-pow(dz / 3., 2.)));
          } else {
            // the terrace: the lower city's street grid (as buildGround), brighter along the promenade behind the quay
            vec2 q = vec2(vP.x, s);
            vec2 st = abs(fract(q / vec2(45., 60.)) - .5) * vec2(45., 60.);
            float street = exp(-pow(min(st.x, st.y) / 1.6, 2.));
            c = mix(vec3(.17, .14, .15), vec3(.03, .022, .035), uNight) + vec3(1., .55, .3) * street * .35 * mix(.4, 1., uNight);
            c += vec3(1., .7, .45) * .25 * exp(-(vP.x - ${Q+1}.) / 6.);
          }
          float d = length(vP);
          c = mix(c, uFogColor, fogOf(d));
          c = mix(c, vec3(.66, .53, .5), (1. - uNight) * (1. - exp(-d / 240.)) * .5); // the towers' dusk air
          gl_FragColor = lin(c);
        }`}));return h.name="ride-shore",h}const Y=(t,e,s,o,r)=>t.push(...e,...s,...o,...e,...o,...r);function zt(t,e,s={}){return X({uniforms:t,side:he,...s,vertexShader:`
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
      }`,fragmentShader:e})}function Da(t,[e,s]){const o=[],r=[],n=[];for(let w=e;w<s;w+=4){const d=o.length;Y(o,[-10.3,0,0],[-10.3,6.4,0],[-10.3,6.4,-4],[-10.3,0,-4]),Y(o,[5,0,0],[5,0,-4],[5,6.4,-4],[5,6.4,0]),Y(o,[-10.3,6.4,0],[5,6.4,0],[5,6.4,-4],[-10.3,6.4,-4]);for(let f=d;f<o.length;f+=3)r.push(w),n.push(f-d<36?0:1);if(Math.round((w-e)/4)%2===0)for(const f of[-10.3+.25,5-.25]){const v=o.length,u=6.4-.9,g=6.4-.6,S=-.4,z=-2.8,y=f+(f<0?.18:-.18);Y(o,[y,u,S],[y,g,S],[y,g,z],[y,u,z]),Y(o,[f,u,S],[y,u,S],[y,u,z],[f,u,z]);for(let p=v;p<o.length;p+=3)r.push(w),n.push(2)}}for(const[w,d]of[[e,1],[s,-1]]){const f=o.length,v=0;Y(o,[-34,0,v],[-10.3,0,v],[-10.3,24,v],[-34,24,v]),Y(o,[5,0,v],[30,0,v],[30,24,v],[5,24,v]),Y(o,[-10.3,6.4,v],[5,6.4,v],[5,24,v],[-10.3,24,v]);for(let u=f;u<o.length;u+=3)r.push(w),n.push(3);if(d>0){const u=o.length;Y(o,[-6,6.4+1.2,v+.05],[2.5,6.4+1.2,v+.05],[2.5,6.4+3,v+.05],[-6,6.4+3,v+.05]);for(let g=u;g<o.length;g+=3)r.push(w),n.push(4)}}const c=new ve;c.setAttribute("position",new A(o,3)),c.setAttribute("aS",new A(r,1)),c.setAttribute("aK",new A(n,1));const m=new T(c,zt(t,`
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
    }`));return m.name="ride-tunnel",m}function Ca(t,[e,s]){const o=[],r=(d,f,v,u,g,S,z,y)=>{const p=new be(f-d,u-v,S-g);p.translate((d+f)/2,(v+u)/2,(g+S)/2),p.deleteAttribute("uv"),p.deleteAttribute("normal");const k=p.attributes.position.count;p.setAttribute("aS",new A(new Array(k).fill(z),1)),p.setAttribute("aK",new A(new Array(k).fill(y),1)),o.push(p)},n=e+170,i=s-190,a=92,l=-24,h=8;for(const d of[n,i]){for(const f of[l,h])r(f-1.6,f+1.6,-46,a,-1.6,1.6,d,0),r(f-.5,f+.5,a,a+1.2,-.5,.5,d,2);for(const f of[28,82])r(l,h,f,f+3,-1.2,1.2,d,0)}const c=d=>{if(d<n)return 2+(a-2)*Math.max(0,(d-e)/(n-e))**1.6;if(d>i)return 2+(a-2)*Math.max(0,(s-d)/(s-i))**1.6;const f=(d-n)/(i-n);return a-(a-10)*4*f*(1-f)};for(const d of[l+1,h-1]){for(let f=e;f<s;f+=6){const v=c(f),u=c(f+6),g=new ve,S=[];Y(S,[d-.35,v,0],[d+.35,v,0],[d+.35,u,-6],[d-.35,u,-6]),Y(S,[d,v-.35,0],[d,v+.35,0],[d,u+.35,-6],[d,u-.35,-6]),g.setAttribute("position",new A(S,3)),g.setAttribute("aS",new A(new Array(12).fill(f),1)),g.setAttribute("aK",new A(new Array(12).fill(1),1)),o.push(g)}for(let f=e+12;f<s-6;f+=12){const v=c(f);v<3||r(d-.06,d+.06,1,v,-.06,.06,f,1)}}const m=ot(o.map(d=>d.index?d.toNonIndexed():d)),w=new T(m,zt(t,`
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
    }`));return w.name="ride-bridge",w}const Na=[["BAY TUNNEL","HARBOUR  2 km"],["BAY BRIDGE","NOCTILUCA BAY"],["EXIT 1 km","MAIN STREET"],["MAIN STREET","KERB  ·  CENTRE"]];function La(){const t=document.createElement("canvas");t.width=1024,t.height=512;const e=t.getContext("2d");Na.forEach(([o,r],n)=>{const i=n%2*512,a=Math.floor(n/2)*256;e.fillStyle="#0c5a4a",e.fillRect(i,a,512,256),e.strokeStyle="#e8f4ee",e.lineWidth=8,e.strokeRect(i+14,a+14,484,228),e.fillStyle="#f4faf6",e.textAlign="center",e.font='bold 64px "Oxanium", "Big Shoulders Display", sans-serif',e.fillText(o,i+256,a+110),e.font='44px "Oxanium", "Big Shoulders Display", sans-serif',e.fillText(r,i+256,a+186)});const s=new Ie(t);return s.colorSpace=Ae,s.anisotropy=4,s}function Ba(t,e){const s=[],o=[],r=[],n=[],i=(m,w,d,f)=>{s.push(...m),o.push(...w),r.push(d),n.push(f)},a=(m,w,d,f,v,u)=>{for(const g of[v,v-.5]){const S=[[m,d,g],[w,d,g],[w,f,g],[m,d,g],[w,f,g],[m,f,g]];for(const z of S)i(z,[0,0],u,0)}};e.forEach(({s:m,board:w})=>{a(-10,-9.6,0,8.2,0,m),a(4.6,5,0,8.2,0,m),a(-10,5,7.6,8.2,0,m);const d=w%2/2,f=1-(Math.floor(w/2)+1)/2,v=-6.8,u=.6,g=4.8,S=7.5,z=.06,y=[[v,g,z,d,f],[u,g,z,d+.5,f],[u,S,z,d+.5,f+.5],[v,g,z,d,f],[u,S,z,d+.5,f+.5],[v,S,z,d,f+.5]];for(const[p,k,F,I,_]of y)i([p,k,F],[I,_],m,1)});const l=new ve;l.setAttribute("position",new A(s,3)),l.setAttribute("uv",new A(o,2)),l.setAttribute("aS",new A(r,1)),l.setAttribute("aK",new A(n,1));const h=La(),c=new T(l,X({uniforms:{...t,uBoards:{value:h}},side:he,vertexShader:`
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
      }`}));return c.name="ride-gantries",c.userData.textures=[h],c}const de=520,tt=40,qa=t=>tt-de+((t+0-(tt-de))%de+de)%de;function Ka(t,e,s){return-qa(t.z0+t.dir*t.v*s+e)}function Ia(){const t=[],e=(s,o,r,n,i,a)=>{const l=new be(s,o,r);l.translate(0,n,i),l.deleteAttribute("uv"),l.setAttribute("kind",new A(new Array(l.attributes.position.count).fill(a),1)),t.push(l)};return e(1.82,.62,4.4,.62,0,0),e(1.5,.5,2.2,1.18,.25,1),ot(t)}function $a(){const t=[],e=[],s=[],o=(i,a,l,h,c,m)=>{const w=[[i,l,c],[a,l,c],[a,h,c],[i,l,c],[a,h,c],[i,h,c]],d=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]];w.forEach((f,v)=>{t.push(...f),e.push(...d[v]),s.push(m)})},r=(i,a,l,h,c,m)=>{const w=[[i,l,h],[a,l,h],[a,l,c],[i,l,h],[a,l,c],[i,l,c]],d=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]];w.forEach((f,v)=>{t.push(...f),e.push(...d[v]),s.push(m)})};o(-1.1,1.1,.35,.95,-2.22,0),o(-1.1,1.1,.5,1,2.22,1);for(const i of[-.7,.7]){const a=[[i,.55,-2.2],[i,.85,-2.2],[i,.85,18],[i,.55,-2.2],[i,.85,18],[i,.55,18]],l=[[0,0],[0,1],[1,1],[0,0],[1,1],[1,0]];a.forEach((h,c)=>{t.push(...h),e.push(...l[c]),s.push(2)})}r(-1.6,1.6,.03,-2.2,-14,3);const n=new ve;return n.setAttribute("position",new A(t,3)),n.setAttribute("uv",new A(e,2)),n.setAttribute("kind",new A(s,1)),n}function Ua(t){const e=[];let s=7;const o=()=>(s=s*16807%2147483647)/2147483647,r=Math.round(t*.4);for(let n=0;n<t;n++){const i=n>=r,a=i?Me.oncoming:[Me.mid,Me.far];e.push({x:a[Math.floor(o()*a.length)]+(o()-.5)*.4,z0:-o()*de,v:i?18+o()*12:16+o()*10,dir:i?1:-1,paint:o()})}return e}const wt=`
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
  }`;function gt(t,e,s=null){const o=new Ke;t.index&&(o.index=t.index);for(const i of Object.keys(t.attributes))o.setAttribute(i,t.attributes[i]);const r=new Float32Array(e.length*4),n=new Float32Array(e.length);return e.forEach((i,a)=>{r.set([i.x,i.z0,i.v,i.dir],a*4),n[a]=i.paint}),o.setAttribute("aCar",new ee(r,4)),o.setAttribute("aPaint",new ee(n,1)),s&&o.setAttribute("aFlash",s),o.instanceCount=e.length,o}function _a(t,e,{trails:s=!0}={}){const o=new re;o.name="ride-traffic";const r=new T(gt(Ia(),e,new ee(new Float32Array(e.length).fill(0),1)),X({uniforms:t,vertexShader:wt,fragmentShader:`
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
        }`}));r.name="ride-traffic-bodies",o.add(r);const n=$a(),i=new ee(new Float32Array(e.length).fill(0),1);i.setUsage($t);const a=new T(gt(n,e,i),X({uniforms:{...t,uTrails:{value:s?1:0}},transparent:!0,depthWrite:!1,blending:yt,side:he,defines:{USE_UV:""},vertexShader:wt,fragmentShader:`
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
        }`}));return a.name="ride-traffic-lamps",a.renderOrder=3,o.add(a),o.userData.plan=e,o.userData.flashTo=-1,o.userData.flash=i,o.userData.setFlash=l=>{l!==o.userData.flashTo&&(o.userData.flashTo=l,i.array.fill(0),l>=0&&l<e.length&&(i.array[l]=1),i.needsUpdate=!0)},o}const Te=Object.freeze({on:.14,off:.12,pause:.4,near:60,reach:200});function Xa(t,e,s=Te){const o=t-e,{on:r,off:n,pause:i}=s,a=r+n+r;return o<0||o>=a+n+i?null:o<a&&(o<r||o>=r+n)?1:0}function Ga(t,e=Te){const{on:s,off:o,pause:r}=e,n=t,i=n+s,a=i+o,l=a+s,h=l+o+r,c=h+s,m=c+o,w=m+s;return[{from:n,to:i,lit:1,whose:"ours"},{from:i,to:a,lit:0,whose:"ours"},{from:a,to:l,lit:1,whose:"ours"},{from:l,to:h,lit:0,whose:"between"},{from:h,to:c,lit:1,whose:"theirs"},{from:c,to:m,lit:0,whose:"theirs"},{from:m,to:w,lit:1,whose:"theirs"}]}const Qe=(t,e=Te)=>t+4*e.on+3*e.off+e.pause;function ja(t,e,s=Te.reach,o=Te.near){let r=null;return t.forEach((n,i)=>{if(n.dir<=0)return;const a=e(n,i);a<o||a>s||(!r||a<r.gap)&&(r={index:i,car:n,gap:a})}),r}const L={x:.36,z0:-.36,z1:.38,y:1.33};function Ha(t){t.updateMatrixWorld(!0);const e=new bt,s=new fe,o=new fe;t.traverse(r=>{if(!r.isMesh||r.name)return;const n=r.material;n!=null&&n.isMeshBasicMaterial&&n.transparent&&(e.setFromObject(r).getSize(s),e.getCenter(o),s.x<.05&&s.z>2.4&&s.z<2.8&&Math.abs(o.x)>.7&&o.y>1&&o.y<1.4&&(r.name=o.x>0?"glass-right":"glass-left"))})}function Wa(t,e,s){let o=null,r=1/0;const n=new fe;return t.traverse(i=>{if(i.name!==e)return;i.getWorldPosition(n);const a=s?n.distanceTo(s):0;a<r&&(r=a,o=i)}),o}function Va(t,e){const s=[],o=new Map,r=new bt;return t.updateMatrixWorld(!0),t.traverse(n=>{if(!n.isMesh||n.userData.ride||n.userData.noCollide||[].concat(n.material).some(a=>a==null?void 0:a.isShaderMaterial)||(r.setFromObject(n),r.max.y<L.y||r.min.x>L.x||r.max.x<-.36||r.min.z>L.z1||r.max.z<L.z0))return;const i=a=>{if(!a||a.transparent)return a;if(!o.has(a)){const l=a.clone();l.onBeforeCompile=h=>{h.uniforms.uRoofOpen=e,h.vertexShader=h.vertexShader.replace("void main() {",`varying vec3 vRoofW;
void main() {`).replace("#include <project_vertex>",`#include <project_vertex>
  vRoofW = (modelMatrix * vec4(transformed, 1.0)).xyz;`),h.fragmentShader=h.fragmentShader.replace("void main() {",`uniform float uRoofOpen;
varying vec3 vRoofW;
void main() {
  if (uRoofOpen > 0.001 && vRoofW.y > ${L.y.toFixed(3)} && abs(vRoofW.x) < ${L.x.toFixed(3)} && vRoofW.z > ${L.z0.toFixed(3)} && vRoofW.z < ${L.z0.toFixed(3)} + ${(L.z1-L.z0).toFixed(3)} * uRoofOpen) discard;`)},l.customProgramCacheKey=()=>"ride-roof",o.set(a,l),s.push(l)}return o.get(a)};n.material=Array.isArray(n.material)?n.material.map(i):i(n.material)}),s}function Ya(){const t=document.createElement("canvas");t.width=512,t.height=224;const e=new Ie(t);e.colorSpace=Ae;const s=new T(new Se(.31,.13),new Pe({map:e,toneMapped:!1}));s.position.set(-.012,.983,-.9115),s.rotation.x=-.08,s.name="ride-screen";let o="";return{mesh:s,draw:n=>{const i=JSON.stringify(n);if(i===o)return;o=i;const a=t.getContext("2d");a.fillStyle="#050b14",a.fillRect(0,0,512,224),a.fillStyle="rgba(120,170,230,0.5)",a.fillRect(12,11,488,1),a.font="11px sans-serif",a.fillStyle="#7fa8d8",a.fillText(n.clock,15,25),a.fillText("MEDIA   ROUTE   CAR",190,25);const l=n.station>0;if(a.fillStyle=l?"#13243a":"#0b1420",a.fillRect(14,38,200,172),a.fillStyle=l?"#ff9ab8":"#4a6a8a",a.font="bold 15px sans-serif",a.fillText(Be[n.station].name,24,62),a.font="12px sans-serif",a.fillStyle="#9cc4ee",l){a.fillText(Be[n.station].track,24,84),a.fillText(Be[n.station].artist,24,102);for(let h=0;h<14;h++){const c=8+(h*37+n.beat*13)%40;a.fillStyle="#4aa8ff",a.fillRect(24+h*13,190-c,8,c)}}else a.fillText("F at the screen: tune in",24,84);a.strokeStyle="#2a4a6a",a.lineWidth=4,a.beginPath(),a.moveTo(250,120),a.lineTo(490,120),a.stroke(),a.strokeStyle="#4aa8ff",a.beginPath(),a.moveTo(250,120),a.lineTo(250+240*n.progress,120),a.stroke(),St.forEach((h,c)=>{const m=250+240*h.t/Z;a.fillStyle=n.chapter>=h.n?"#ff9ab8":"#2a4a6a",a.beginPath(),a.arc(m,120,6,0,Math.PI*2),a.fill(),a.fillStyle="#7fa8d8",a.font="10px sans-serif",a.fillText(String(c+1),m-3,142)}),a.fillStyle="#ffffff",a.beginPath(),a.arc(250+240*n.progress,120,8,0,Math.PI*2),a.fill(),n.done?(a.strokeStyle="#ff9ab8",a.lineWidth=3,a.beginPath(),a.moveTo(252,72),a.lineTo(259,80),a.lineTo(273,62),a.stroke(),a.fillStyle="#ff9ab8",a.font="bold 22px sans-serif",a.fillText(n.title,282,80,216)):(a.fillStyle="#9cc4ee",a.font="bold 16px sans-serif",a.fillText(n.title,250,80,248)),a.fillStyle="#9cc4ee",a.font="14px sans-serif",a.fillText(n.eta,250,178,248),e.needsUpdate=!0},tex:e}}function Za(){const t=document.createElement("canvas");t.width=512,t.height=224;const e=new Ie(t);e.colorSpace=Ae;const s=new T(new Se(.33,.13),new Pe({map:e,toneMapped:!1}));s.position.set(-.39,.985,-.9115),s.rotation.x=-.08,s.name="ride-cluster";let o="";return{mesh:s,draw:(n,i)=>{const a=`${Math.round(n)}${i}`;if(a===o)return;o=a;const l=t.getContext("2d");l.setTransform(.5,0,0,.5,0,0),ca(l,1024,448,Math.round(n),i),e.needsUpdate=!0},tex:e}}function Ja(){const t=new re;t.name="ride-charm";const e=new T(new at(.0012,.0012,.11,4),new Pe({color:10127984}));e.position.y=-.055;const s=new Gt;s.absarc(0,0,.032,Math.PI*.15,Math.PI*1.85,!1),s.absarc(.014,0,.026,Math.PI*1.75,Math.PI*.25,!0);const o=new T(new jt(s,{depth:.003,bevelEnabled:!1,curveSegments:18}),new et({color:15918792,emissive:9069624,emissiveIntensity:.5,roughness:.9,side:he}));return o.position.set(0,-.14,-.0015),o.rotation.z=.25,t.add(e,o),t.position.set(.09,1.262,-.63),t}const Qa=[{rough:.38,set:{roughness:.74,color:4605003}},{rough:.48,set:{roughness:.64,color:3420986}},{rough:.5,set:{roughness:.7,color:2763055}}];function eo(t){const e=new Map;return t.traverse(s=>{const o=s.material;if(!s.isMesh||!(o!=null&&o.isMeshStandardMaterial)||o.metalness>.05)return;const r=Qa.find(n=>Math.abs((o.userData.authorRough??o.roughness)-n.rough)<.015);if(r){if(!e.has(o)){const n=o.clone();o.userData.finish||(n.roughness=r.set.roughness),n.color.setHex(r.set.color),e.set(o,n)}s.material=e.get(o)}}),[...e.values()]}function to({practicals:t=!0}={}){const e=new re;e.name="ride-lights";const s=new Xt(4868704,2102296,.34),o=new We(16758984,1.3);o.position.set(20,31,-30),o.target.position.set(0,1,0),o.castShadow=!0,o.shadow.mapSize.set(2048,2048),Object.assign(o.shadow.camera,{left:-4,right:4,top:4,bottom:-4,near:38,far:56}),o.shadow.bias=-4e-4,o.shadow.normalBias=.006;const r=new Ce(16761032,60,16,1.4);r.position.set(1.5,7,-20);const n=new Ce(16730832,30,9,1.6);n.position.set(-7,2,-12);const i=new We(10131104,.52);i.position.set(-.2,1.7,1),i.target.position.set(.1,.85,-1);const a=new We(16042144,0);a.position.set(-1.6,2.1,-.9),a.target.position.set(.5,.95,.2);const l=new Ce(8688832,.1,.8,2);l.position.set(-.2,.95,-.6),e.add(s,o,o.target,r,n,i,i.target,a,a.target,l);const h=[];if(t){for(const[c,m,w,d,f]of[[.655,.688,-.42,.018,.34],[.655,.688,-.08,.018,.34],[.655,.688,.26,.015,.34],[.6,.672,-.815,.014,.3]]){const v=new Ce(16754786,d,f,2);v.position.set(c,m,w),h.push(v)}e.add(...h)}return{group:e,hemi:s,key:o,pool:r,mag:n,fill:i,win:a,disp:l,amber:h}}function ao(t,e){const s=new re;s.name="ride-cabin";const o={value:0},r=Va(t,o),n=t.getObjectByName("sunroof");n&&(n.visible=!1);const i=new et({color:11845078,roughness:.32,metalness:.35,emissive:1316900}),a=new re;a.name="ride-sunroof";const l=L.x*2,h=L.z1-L.z0,c=(L.z0+L.z1)/2;for(const[M,U,le,R]of[[l+.06,.03,0,L.z0-.015],[l+.06,.03,0,L.z1+.015],[.03,h,-.36-.015,c],[.03,h,L.x+.015,c]]){const Fe=new T(new be(M,.012,U),i);Fe.position.set(le,1.392,R),a.add(Fe)}const m=new Pe({color:3816026,transparent:!0,opacity:.35,depthWrite:!1,side:he}),w=new T(new Se(l,h),m);w.rotation.x=Math.PI/2,w.position.set(0,1.455,c),s.add(a,w);const d=Ja();s.add(d);const f=Ya();s.add(f.mesh);const v=Za();s.add(v.mesh);const u=new Pe({color:3866522,toneMapped:!1}),g=new et({color:2764344,roughness:.45,metalness:.5}),S=new re;S.name="ride-lightswitch",S.position.set(-.72,.79,-.858);const z=new T(new at(.024,.026,.022,20).rotateX(Math.PI/2),g);z.position.z=.011;const y=new T(new be(.004,.018,.004),u);y.position.set(0,.01,.023),z.add(y);const p=new T(new Ut(.005,12),u);p.position.set(.04,.012,.002),S.add(z,p),s.add(S),r.push(i,m,u,g,f.mesh.material,f.tex,v.mesh.material,v.tex);for(const M of[d,a,w,f.mesh,v.mesh,S])M.traverse(U=>{U.userData.ride=!0,U.raycast=()=>{}});s.traverse(M=>{M.userData.noCollide=!0});const k=t.getObjectByName("wheel"),F=k==null?void 0:k.quaternion.clone();k&&r.push(...eo(k));const I=Wa(t,"glass-right",new fe(1,1.2,0)),_=(I==null?void 0:I.position.y)??0,$=t.getObjectByName("leadcar"),B=$==null?void 0:$.position.clone(),G=new fe(0,0,1),se=new _t,ne={t0:-99,amp:0};return{group:s,owned:r,uniforms:{uRoofOpen:o},flick(M){ne.t0=M,ne.amp=.75},screen:f,update(M,U){o.value=M.roof,v.draw(M.speed*3.6,M.t>Z-.5?"P":"D"),w.position.z=c+h*M.roof*.98,w.visible=M.roof>.01,I&&(I.position.y=_-.44*M.window),k&&k.quaternion.copy(F).multiply(se.setFromAxisAngle(G,O.clamp(-M.curve*900,-.5,.5)));const le=U-ne.t0,R=ne.amp*Math.exp(-le/2.2)*Math.sin(le*5.2);d.rotation.x=R+M.accel*.03+Math.sin(U*1.7)*.015*Math.min(1,M.speed/10),d.rotation.z=O.clamp(M.curve*M.speed*M.speed*.5,-.4,.4)+R*.2,u.color.setHex(M.head?3866522:1058330),z.rotation.z=M.head?-.9:0,$&&($.position.x=B.x-1+Math.sin(U*.31)*.12,$.position.z=B.z-Math.max(0,M.t-(Z-14))**2*.9,$.visible=$.position.z>-400)},dispose(){var M;for(const U of r)(M=U.dispose)==null||M.call(U)}}}const xt={high:{traffic:46,rain:1400,signs:!0,midRow:!0,farRow:!0,facades:!0,trails:!0,practicals:!0},medium:{traffic:34,rain:800,signs:!0,midRow:!0,farRow:!0,facades:!0,trails:!0,practicals:!0},low:{traffic:24,rain:360,signs:!0,midRow:!1,farRow:!1,facades:!1,trails:!1},software:{traffic:14,rain:0,signs:!1,midRow:!1,farRow:!1,facades:!1,trails:!1}},Ne={from:"kouka",title:"Kouka",text:"Saw your car come out of the bay tunnel on the traffic feed. The water is glowing again tonight, the plankton bloom. Look left before the bridge ends."},Le=t=>{try{return new URLSearchParams(location.search).get(t)}catch{return null}};function oo(t){var s,o;const e=t.getObjectByName("leadcar");e&&e.parent!==t&&t.attach(e);for(const r of["road","wet","streaks","lights","skyDome"]){const n=t.getObjectByName(r);n&&(n.visible=!1)}t.traverse(r=>{var n;(n=r.userData)!=null&&n.update&&/mist/i.test(r.name||"")&&r.parent===t&&(r.visible=!1)});for(const r of t.children)r.isMesh&&((o=(s=r.material)==null?void 0:s.uniforms)!=null&&o.uSpeed)&&r!==e&&(r.visible=!1)}function mo(t,{quality:e}={}){let s=null,o=null,r=!1;const n=we.tier||(e==="low"?"low":"high"),i=xt[n]||xt.high,a=Le("tod")?Le("tod")!=="day":Ht(),l=Le("rain")!=="0",h=t.root;Ha(h),oo(h),t.walk={seated:!0,bounds:[-.3,-.3,.3,.3],eye:1.2,floorY:()=>0,colliders:[],start:{position:[0,1.2,.02],target:[0,1.06,-1]},fov:64},t.env=t.env||{},t.env.fog=a?{color:1709104,density:.0026}:{color:6178386,density:.0024},t.env.background=a?395278:3811908;const c=Yt();c.uTunnel.value.set(...K.tunnel),c.uBridge.value.set(...K.bridge),c.uRamp.value=K.ramp,c.uEnd.value=K.end,c.uNight.value=a?1:0,c.uFogColor.value.setHex(t.env.fog.color,Wt),c.uFogDensity.value=t.env.fog.density;const m=new re;m.name="ride";const w=Ma({midRow:i.midRow,farRow:i.farRow,signs:i.signs}),d=[],f=x=>{x&&(m.add(x),d.push(...x.userData.textures||[]))};f(fa(c,n==="high")),f(Ea(c)),f(Oa(c)),f(da(c)),f(va(c)),f(Ta(c,w,{facades:i.facades})),f(Ra(c,w)),f(Da(c,K.tunnel)),f(Ca(c,K.bridge)),f(Ba(c,[{s:420,board:0},{s:K.tunnel[0]-170,board:0},{s:K.bridge[0]+90,board:1},{s:K.bridge[1]-260,board:2},{s:K.ramp+60,board:3}])),f(o=_a(c,Ua(i.traffic),{trails:i.trails})),f(Zt(c,l?i.rain:0)),vt(m),h.add(m);const v={uniforms:{uWipe:{value:0},uWipeRate:{value:0}}},u=ao(h),g=vt(Jt(c,v)),S=Qt();S.group.traverse(x=>{x.raycast=()=>{},x.userData.noCollide=!0});const z=to({practicals:!!i.practicals});h.add(u.group,g,S.group,z.group);const y=aa(),p={t:0,chapter:1,station:0,roof:0,window:0,wipers:0,head:!0,arrived:!1,rain:0},k={roof:0,window:0},F=new Set,I=new Set,_=x=>{for(const E of I)try{E(x)}catch(D){console.error(D)}};let $=performance.now(),B=0,G=!1;const se=()=>{$=performance.now()};document.addEventListener("visibilitychange",se);const ne=(x,E={})=>_({kind:"toast",text:x,...E}),M={"radio:next":()=>{y.arm();const x=y.setStation(y.stationIndex+1===Be.length?0:y.stationIndex+1);return p.station=y.stationIndex,_({kind:"radio",station:p.station}),x.url?`${x.name} · "${x.track}", ${x.artist}`:"The radio clicks off. Just the road now."},"radio:off":()=>(y.arm(),y.setStation(0),p.station=0,_({kind:"radio",station:0}),"The radio clicks off. Just the road now."),"sunroof:toggle":()=>(y.arm(),y.click(),k.roof=k.roof>.5?0:1,k.roof?"The sunroof slides back. Cold air, and the towers leaning in overhead.":"The sunroof slides shut. The city sound drops away."),"window:toggle":()=>(y.arm(),y.click(),k.window=k.window>.5?0:1,k.window?"The window winds down. The wind comes in loud, smelling of rain and the sea.":"The window winds up. Quiet again."),"wipers:cycle":()=>(y.arm(),y.click("wiper"),p.wipers=(p.wipers+1)%3,p.wipers===0&&(G=!0),["Wipers off.","Wipers on.","Wipers fast."][p.wipers]+(p.rain<.05&&p.wipers?" The glass is dry; they squeak once and keep time.":"")),"lights:toggle":()=>(y.arm(),y.click(p.head?"off":"switch"),p.head=!p.head,p.head?"Headlamps on. The lane comes back out of the dark.":"Headlamps off. Between the street lamps the road goes dark; the car does not mind."),"charm:flick":()=>(u.flick(U()),"You flick the paper moon. It spins on its thread, and the dashboard light runs around its edge."),"route:show":()=>{const x=ut(p.t),E=Math.max(0,Math.round(Z-p.t));return p.arrived?"Main street, at the kerb. The route screen says: you have arrived.":`Chapter ${x.n} of 3, ${x.title}. Main street in ${Math.floor(E/60)}:${String(E%60).padStart(2,"0")}.`},"ride:restart":()=>(le.seek(0),F.clear(),"The car pulls away from the kerb again."),"lights:flash":()=>{if(y.arm(),y.click("switch"),s&&p.t<Qe(s.t0))return"Wait for the last flash to finish.";const x=c.uD.value,E=c.uT.value,D=o?ja(o.userData.plan,C=>Ka(C,x,E)):null;s={t0:p.t,answer:D?D.index:null,said:!1};const j=!r;return r=!0,D?j?"The headlamps flash twice, quick, at the oncoming lane.":null:"The headlamps flash twice. Nothing near answers; the next car is too far down the road to see it."},horn:()=>(y.arm(),y.click(),null)},U=()=>performance.now()/1e3,le={get state(){return{...p,length:Ze,end:Z}},message:Ne,subscribe(x){return I.add(x),()=>I.delete(x)},use(x){var C,q,te,P;const E=(te=(q=(C=x==null?void 0:x.interactable)==null?void 0:C.primary)==null?void 0:q.effect)==null?void 0:te.device;if(!E||!M[E])return!1;const j=M[E]()||((P=x.lines)==null?void 0:P[0])||null;return j&&ne(j,{device:E}),!0},seek(x){p.t=Math.max(0,Math.min(Ze,x)),$=performance.now(),s=null,x<Ye.mid&&F.delete("mid"),x<Z&&(F.delete("arrive"),p.arrived=!1)},audio:y};t.ride=le,t.rideGlass=x=>ea(x,g);const R={pos:new fe,rx:0,ry:0,rz:0,on:!1,p0:new fe,r0:new Vt},Fe=(x,E,D,j)=>{const C=performance.now(),q=Math.min(1,(C-$)/1e3);$=C;const te=document.hidden||!!we.hold||!!we.settling;te||(p.t=Math.min(Ze,p.t+q));const P=p.t,W=oa(P),ae=Je(P),ue=sa(P),pe=(Je(P+.25)-Je(P-.25))/.5;c.uT.value=C/1e3%3600,c.uD.value=W,c.uSpeed.value=ae,c.uCurve.value=ue,c.uHill.value=na(P),c.uHeading.value=ia(P),p.rain=l?O.clamp((P-Ye.rain)/10,0,1)*(P>Z+2?.8:1):0,c.uRain.value=p.rain;const Ue=s?Xa(P,s.t0):null,_e=Ue===null?p.head:Ue===1;s&&p.t>Qe(s.t0)+.5&&(!s.said&&s.answer===null&&dt("car-lights",{answered:!1}),s=null),c.uHead.value=O.lerp(c.uHead.value,_e?1:0,Math.min(1,q*(Ue===null?6:30))),p.roof+=O.clamp(k.roof-p.roof,-q*.7,q*.7),p.window+=O.clamp(k.window-p.window,-q*.6,q*.6);const Xe=[0,.75,1.35][p.wipers];if(Xe)B+=q*Xe,G=!1;else if(G){const V=Math.ceil(B);B=Math.min(V,B+q*.75),B>=V&&(G=!1)}v.uniforms.uWipe.value=B,v.uniforms.uWipeRate.value=Xe||(G?.75:0);const Ge=B%1,At=Ge<.5?Ge*2:2-Ge*2;for(const V of S.blades)V.rotation.z=At*ta;if(u.update({t:P,roof:p.roof,window:p.window,curve:ue,speed:ae,accel:pe,head:_e},C/1e3),o!=null&&o.userData.setFlash){const V=!!s&&s.answer!==null&&P<Qe(s.t0)&&Ga(s.t0).some(De=>De.whose==="theirs"&&De.lit&&P>=De.from&&P<De.to);o.userData.setFlash(V?s.answer:-1),V&&!s.said&&(s.said=!0,dt("car-lights",{answered:!0}),ne("Across the median an oncoming car flashes back, twice.",{device:"lights:flash"}))}const me=ut(P),je=Math.max(0,Math.round(Z-P)),Ee=p.arrived||je===0;u.screen.draw({station:p.station,beat:p.station?Math.floor(C/500):0,chapter:me.n,done:Ee,title:Ee?"Arrived":`${me.n} · ${me.title}`,progress:Ee?1:Math.min(1,P/Z),eta:Ee?"Main street, at the kerb":`Main street ${Math.floor(je/60)}:${String(je%60).padStart(2,"0")}`,clock:new Date().toTimeString().slice(0,5)});const H=W>K.tunnel[0]&&W<K.tunnel[1]?1:0,ke=W>K.bridge[0]+40&&W<K.bridge[1]-40?1:0,Ft=W%ie/ie,Oe=Math.exp(-(((Ft-.5)*ie/7)**2)),rt=Math.exp(-(((W%8-4)/2.2)**2)),{key:lt,hemi:He,pool:Rt,mag:ct,fill:ft,win:Et}=z;lt.intensity=H?.6+.9*rt:(ke?.95:1.1)+.35*Oe,lt.color.setHex(H?16754768:ke?12110079:a?16758984:16765620),He.intensity=H?.2+.35*rt:a?ke?.42:.3+.22*Oe:.5+.1*Oe,He.color.setHex(H?16752736:a?4999256:8813700),Et.intensity=a||H?0:.95,He.groundColor.setHex(ke?932410:H?3810320:2102296),Rt.intensity=(H?25:60)*(_e?1:.35);const Ot=Math.floor(W/18)%3;ct.color.setHex(H?16748608:ke?4247776:[16730832,4905215,16742970][Ot]),ct.intensity=H?10:30;const Dt=(a?.52:.85)*(H?.85:we.still?1:.94+.16*Oe);if(ft.intensity=O.lerp(ft.intensity,Dt,Math.min(1,q*8)),y.update({speed:ae,wind:Math.max(p.window,p.roof*.6),rain:p.rain,tunnel:H,paused:te}),j!=null&&j.warp&&Pt(j.warp,{v:ae,accel:pe,tun:H,D:W,camera:D}),(me.n!==p.chapter||!F.has("chapter1"))&&(p.chapter=me.n,F.add("chapter1"),_({kind:"chapter",chapter:me})),!F.has("start")&&P>2.5&&(F.add("start"),Ve("ride:start",{place:"car-1",chapters:St.length,length:Z})),!F.has("mid")&&P>=Ye.mid&&(F.add("mid"),Ve("ride:mid",{place:"car-1",where:"bay-bridge",hie:Ne.from,message:Ne.text}),_({kind:"message",message:Ne})),!F.has("arrive")&&P>=Z&&(F.add("arrive"),p.arrived=!0,Ve("ride:arrive",{place:"car-1",to:"street-1"}),_({kind:"arrive"})),D&&!we.still){const V=Math.min(1,ae/20);R.pos.set(Math.sin(C*.0021)*.002*V,(Math.sin(C*.0083)*.0022+Math.sin(C*.0191)*.0011)*V+(Tt(C)-.5)*6e-4*V,0),R.rz=O.clamp(-ue*ae*ae*.035,-.035,.035),R.ry=O.clamp(ue*18,-.03,.03),R.rx=O.clamp(-pe*.004,-.02,.02),R.p0.copy(D.position),R.r0.copy(D.rotation),D.position.add(R.pos),D.rotation.x+=R.rx,D.rotation.y+=R.ry,D.rotation.z+=R.rz,R.on=!0}},Mt=Number(Le("warpBridge")??.2),[nt,it]=K.bridge,Re=new fe,Pt=(x,{v:E,accel:D,tun:j,D:C,camera:q})=>{const te=we.still||n==="software"||!q,P=O.smoothstep(E,17,25),W=O.clamp(D/3,0,1),ae=C-K.tunnel[1],ue=O.smoothstep(C,nt+40,nt+140)*(1-O.smoothstep(C,it-120,it-40));if(x.amount=te?0:Math.min(.85,O.lerp(.5,Mt,ue)*P+.3*W+.25*j),x.lines=te?0:Math.min(.6,O.smoothstep(D,.3,1)*P+.35*j),x.flash=te||ae<0?0:.8*Math.exp(-ae/10),x.near=2.5,!te){const pe=O.smoothstep(-q.getWorldDirection(Re).z,.35,.75);x.amount*=pe,x.lines*=pe,Re.set(0,1.2,-100).project(q),x.center[0]=O.clamp(Re.x*.5+.5,0,1),x.center[1]=O.clamp(Re.y*.5+.5,0,1)}},Tt=x=>{const E=Math.sin(x*12.9898)*43758.5453;return E-Math.floor(E)};t.update=Fe,t.afterRender=x=>{R.on&&(x.position.copy(R.p0),x.rotation.copy(R.r0),R.on=!1)};const $e=t.dispose;return t.dispose=()=>{$e==null||$e(),document.removeEventListener("visibilitychange",se),y.dispose(),u.dispose(),I.clear(),m.traverse(x=>{x.isMesh&&(x.geometry.dispose(),x.material.dispose())});for(const x of d)x.dispose();g.geometry.dispose(),g.material.dispose(),S.material.dispose()},le}export{mo as attachRide};
