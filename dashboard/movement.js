/* ============================================================================
   AERIS MOVEMENT ENGINE v2  —  walk · clap · squat · jump, drawn only with dots
   Plain script, no dependencies. Exposes one global: window.AerisMovement

   WHAT IT GIVES YOU
   1) MOTION (pure maths, no DOM)
        AerisMovement.pose(k, age)          -> { lean, hy, hx, rot, sit, arm:[[a,b],[a,b]], leg:[[a,b],[a,b]] }
                                              same contract as the app's old pose(k, age); k in walk|clap|squat|jump
        AerisMovement.events(k, a0, a1)      -> impact moments between two ages (footfall, clap, press, take-off, landing)
        AerisMovement.PERIOD[k]              -> loop length in seconds
        AerisMovement.GROUND_SPEED[k]        -> floor scroll speed (walk only)
   2) STAGE (optimised canvas renderer: dot figure + hands + wide floor + ripples)
        const stage = AerisMovement.createStage({ dots: 1650, kind: 'walk' });
        stage.setMovement('clap');           // smooth cross-fade into another movement
        stage.update(dt, fo);                // dt = animation seconds (0 when paused); fo = formation 0..1 (1 = figure fully formed)
        stage.draw(ctx, { mx, cy, sc, span, fo, theme, dt, W, waveFn });
          mx,cy : screen position of the world origin (hip level)   sc : scale (px per world unit)
          span  : width in px the dot field / floor may cover        theme : 'dark' | 'latte'
          dt    : REAL frame time in seconds (used for dot easing)   W : canvas CSS width in px
          waveFn(u, rn) optional: signal value for the dot field while fo is low (u = 0..1 across the width)
        AerisMovement.originForGround(gy, sc) -> cy that puts the floor line at screen y = gy
   Coordinates: x forward, y DOWN, ground at y = 108, hip rest height ~98 above the ankle plane (see GY).
   ============================================================================ */
(function (root) {
'use strict';
/* ---------------------------------------------------------------- 1. MOTION */
const SK = { torso: 70, shX: 13, shY: 3, upper: 38, fore: 34, hipX: 8, thigh: 52, shin: 50 };   // mirrors the app's bones()
const GY = 99.2, STAND_H = 98, FX = 2, TAU = Math.PI * 2;     // GY: ankle height on the ground (sole meets the y=108 line)
const clamp = (v, a = 0, b = 1) => v < a ? a : v > b ? b : v, lerp = (a, b, t) => a + (b - a) * t, frac = v => v - Math.floor(v);
const sm = t => { t = clamp(t); return t * t * (3 - 2 * t); };
const smin = (a, b, k) => { const h = clamp(.5 + .5 * (b - a) / k); return lerp(b, a, h) - k * h * (1 - h); };
const jk = (rx, ry, a, b, l1, l2) => { const mx = rx + Math.sin(a) * l1, my = ry + Math.cos(a) * l1; return [mx, my, mx + Math.sin(b) * l2, my + Math.cos(b) * l2]; };
/* two-bone IK in the app's angle convention (angles from straight-down, forward +). knee=true: joint bends forward (legs) */
function ik(ox, oy, tx, ty, l1, l2, knee) {
  const dx = tx - ox, dy = ty - oy, d = clamp(Math.hypot(dx, dy), Math.abs(l1 - l2) + 1, l1 + l2 - .4), th = Math.atan2(dx, dy),
    A = Math.acos(clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)), B = Math.acos(clamp((l2 * l2 + d * d - l1 * l1) / (2 * l2 * d), -1, 1));
  return knee ? [th + A, th - B] : [th - A, th + B];
}
function skel(hx, hy, lean) {
  const sn = Math.sin(lean), cs = Math.cos(lean), nk = [hx + sn * SK.torso, hy - cs * SK.torso];
  return { nk, sh: [[nk[0] - SK.shX, nk[1] + SK.shY], [nk[0] + SK.shX, nk[1] + SK.shY]], hp: [[hx - SK.hipX, hy], [hx + SK.hipX, hy]] };
}
const mkPose = o => Object.assign({ lean: 0, hy: 0, hx: 0, rot: 0, sit: 0, arm: [[.05, .12], [-.05, -.12]], leg: [[0, 0], [0, 0]] }, o);
const legsTo = (S, ank) => S.hp.map((h, i) => ik(h[0], h[1], ank[i][0], ank[i][1], SK.thigh, SK.shin, true));
function poseStand() { const hy = GY - STAND_H, S = skel(0, hy, .03); return mkPose({ hy, lean: .03, leg: legsTo(S, S.hp.map(h => [h[0] + FX, GY])), arm: [[.06, .26], [.06, .26]] }); }

/* WALK: heel-strike -> stance (foot travels back at exactly the floor speed, no sliding) -> swing with clearance.
   Pelvis height comes from leg reach (dips in double support, rises at mid-stance). Arms counter-swing the legs. */
const WALK = { f: .95, stance: .6, reach: 34, lift: 14 }; WALK.speed = 2 * WALK.reach * WALK.f / WALK.stance;
function footWalk(u, k) {
  const W = WALK, a = W.reach * k;
  if (u < W.stance) return [a - 2 * a * u / W.stance, 0];
  const s = (u - W.stance) / (1 - W.stance), s2 = s * s, s3 = s2 * s, m = -W.speed * (1 - W.stance) / W.f * k;
  return [-a + 2 * a * (3 * s2 - 2 * s3) + m * ((s3 - 2 * s2 + s) + (s3 - s2)), W.lift * k * Math.pow(Math.sin(Math.PI * s), 1.6)];
}
function poseWalk(age) {
  const k = sm(age / .9), ph = frac(age * WALK.f), u = [ph, frac(ph + .5)], F = u.map(v => footWalk(v, k)); let hm = STAND_H;
  F.forEach(f => { hm = smin(hm, f[1] + Math.sqrt(Math.max(400, 9801 - f[0] * f[0])), 3); });
  const hy = GY - hm, lean = .04 + k * (.03 + .012 * Math.cos(TAU * 2 * ph)), S = skel(0, hy, lean);
  const leg = S.hp.map((h, i) => ik(h[0], h[1], h[0] + FX + F[i][0], GY - F[i][1], SK.thigh, SK.shin, true));
  const arm = u.map(v => { const a = .06 - .5 * k * Math.cos(TAU * (v - .05)); return [a, a + .22 + .4 * clamp((a - .06) / .5)]; });
  return mkPose({ hy, lean, leg, arm });
}
/* CLAP: soft knees; palms open with an ease-out, then accelerate into contact in front of the chest. */
const CLAP = { f: 2, fwd: 40, drop: 36, sep: 16, gap: 2.8 };
function clapGeom(age) {
  const k = sm(age / .6), ph = frac(age * CLAP.f), open = ph < .6 ? Math.sin(Math.PI / 2 * ph / .6) : Math.cos(Math.PI / 2 * (ph - .6) / .4);
  const hy = GY - (STAND_H - 1.3 * k * (.5 + .5 * Math.cos(TAU * ph))), lean = .03 + .025 * k, S = skel(0, hy, lean);
  return { k, ph, open, hy, lean, S, M: [S.nk[0] + CLAP.fwd, S.nk[1] + CLAP.drop - 6 * open * k], sh: CLAP.gap + CLAP.sep * open * k };
}
function poseClap(age) {
  const g = clapGeom(age), S = g.S, hand = [[g.M[0] - g.sh, g.M[1]], [g.M[0] + g.sh, g.M[1]]];
  const arm = hand.map((h, i) => { const t = ik(S.sh[i][0], S.sh[i][1], h[0], h[1], SK.upper, SK.fore, false); return [lerp(.06, t[0], g.k), lerp(.26, t[1], g.k)]; });
  return mkPose({ hy: g.hy, lean: g.lean, leg: legsTo(S, S.hp.map(h => [h[0] + FX, GY])), arm, open: g.open });
}
/* SQUAT: feet planted; hips drop deep and travel back, torso leans to balance, arms reach forward as a counterweight. */
const SQUAT = { down: 1.4, hold: .45, up: 1.3, rest: .55, Lmin: 42, back: 20, lean: .58 }; SQUAT.T = SQUAT.down + SQUAT.hold + SQUAT.up + SQUAT.rest;
function poseSquat(age) {
  const q = SQUAT, t = age % q.T, d = t < q.down ? sm(t / q.down) : t < q.down + q.hold ? 1 : t < q.down + q.hold + q.up ? 1 - sm((t - q.down - q.hold) / q.up) : 0;
  const hx = -q.back * d, hy = GY - lerp(STAND_H, q.Lmin, d), lean = lerp(.03, q.lean, d), S = skel(hx, hy, lean), a = lerp(.06, 1.42, sm(d)), b = a + lerp(.26, .12, d);
  return mkPose({ hx, hy, lean, leg: legsTo(S, [-SK.hipX + FX, SK.hipX + FX].map(x => [x, GY])), arm: [[a, b], [a, b]] });
}
/* JUMP (small hop): anticipation crouch -> push-off (leg extension speed matches take-off speed) -> short ballistic air -> damped soft landing.
   Arms only swing back and forward to about shoulder height; they never go overhead. */
const JUMP = { rest: .15, crouch: .4, push: .14, air: .36, land: .3, rec: .35, Lc: 80, Le: 100, H: 22, D: 18, tuck: 8, tuckFwd: 4 };
(function (j) { j.t1 = j.rest + j.crouch; j.t2 = j.t1 + j.push; j.t3 = j.t2 + j.air; j.t4 = j.t3 + j.land; j.T = j.t4 + j.rec; })(JUMP);
function poseJump(age) {
  const j = JUMP, t = age % j.T; let Ls = STAND_H, rise = 0, air = -1, hx = 0, lean = .03, aa = .06, fl = .22, u;
  if (t < j.rest) { }
  else if (t < j.t1) { u = sm((t - j.rest) / j.crouch); Ls = lerp(STAND_H, j.Lc, u); hx = -6 * u; lean = lerp(.03, .3, u); aa = lerp(.06, -.7, u); fl = lerp(.22, .5, u); }
  else if (t < j.t2) { u = (t - j.t1) / j.push; Ls = lerp(j.Lc, j.Le, Math.pow(u, 1.7)); hx = lerp(-6, 2, sm(u)); lean = lerp(.3, -.02, sm(u)); aa = lerp(-.7, 1.05, sm((t - j.t1) / .34)); fl = lerp(.5, .25, u); }
  else if (t < j.t3) { u = (t - j.t2) / j.air; Ls = j.Le; rise = j.H * 4 * u * (1 - u); air = u; hx = 2; lean = -.02; aa = t < j.t1 + .34 ? lerp(-.7, 1.05, sm((t - j.t1) / .34)) : lerp(1.05, .85, sm((t - j.t1 - .34) / (j.t3 - j.t1 - .34))); fl = .25; }
  else if (t < j.t4) { u = (t - j.t3) / j.land; Ls = j.Le - j.D * (1 - Math.exp(-3.6 * u)) / (1 - Math.exp(-3.6)); hx = lerp(2, -4, sm(u)); lean = lerp(-.02, .22, sm(u)); aa = lerp(.85, .5, sm(u)); fl = lerp(.25, .45, u); }
  else { u = (t - j.t4) / j.rec; Ls = lerp(j.Le - j.D, STAND_H, sm(u)); hx = lerp(-4, 0, sm(u)); lean = lerp(.22, .03, sm(u)); aa = lerp(.5, .06, sm(u)); fl = lerp(.45, .22, u); }
  if (t >= j.t1 && t < j.t2) aa = lerp(-.7, 1.05, sm((t - j.t1) / .34));
  const hy = GY - Ls - rise, S = skel(hx, hy, lean), tk = air >= 0 ? Math.pow(Math.sin(Math.PI * air), 1.3) : 0;
  const leg = S.hp.map((h, i) => ik(h[0], h[1], (i ? SK.hipX : -SK.hipX) + FX + j.tuckFwd * tk, air >= 0 ? GY - rise - j.tuck * tk : GY, SK.thigh, SK.shin, true));
  return mkPose({ hx, hy, lean, leg, arm: [[aa, aa + fl], [aa, aa + fl]] });
}
const POSES = { walk: poseWalk, clap: poseClap, squat: poseSquat, jump: poseJump };
function pose(k, age) { return (POSES[k] || poseStand)(age); }
const PERIOD = { walk: 1 / WALK.f, clap: 1 / CLAP.f, squat: SQUAT.T, jump: JUMP.T }, GROUND_SPEED = { walk: WALK.speed };
function ankleAt(k, t, i) { const P = pose(k, t), l = jk(P.hx + (i ? 8 : -8), P.hy, P.leg[i][0], P.leg[i][1], 52, 50); return [l[2], l[3]]; }
/* impact moments inside (a0, a1]: type = step | clap | press | settle | rise | takeoff | land. x,y,z in body space */
function events(k, a0, a1) {
  const out = [], T = PERIOD[k]; if (!T || a1 <= a0) return out;
  const add = (off, type, p, fn, min) => { for (let n = Math.floor((a0 - off) / T); n <= Math.floor((a1 - off) / T); n++) { const t = n * T + off; if (t > a0 && t <= a1 && t > (min || 0)) out.push(Object.assign({ type, p }, fn(t))); } };
  if (k === 'walk') [0, 1].forEach(i => add(i * T / 2, 'step', .5, t => { const A = ankleAt('walk', t, i); return { x: A[0] + 6, y: 108, z: i ? 9 : -9 }; }, .9));
  else if (k === 'clap') add(0, 'clap', 1, t => { const g = clapGeom(t), x = g.S.nk[0] + 37; return { x: x * Math.cos(.72), y: g.S.nk[1] + 14, z: -x * Math.sin(.72) }; }, .6);
  else if (k === 'squat') { add(SQUAT.down, 'press', .6, () => ({ x: FX, y: 108, z: 0 })); add(SQUAT.down + SQUAT.hold, 'rise', 1, () => ({ x: 0, y: 108, z: 0 })); add(SQUAT.down + SQUAT.hold + SQUAT.up, 'settle', .3, () => ({ x: FX, y: 108, z: 0 })); }
  else if (k === 'jump') { add(JUMP.t2, 'takeoff', .55, () => ({ x: FX, y: 108, z: 0 })); add(JUMP.t3, 'land', 1, () => ({ x: FX, y: 108, z: 0 })); }
  return out;
}

/* ---------------------------------------------------------------- 2. RENDERER */
const CC = 110, GA = 2.399963, PHI = .618034, PH2 = .754877, PITCH = .3, CP = Math.cos(PITCH), SP = Math.sin(PITCH), PD = 700, NP = 48;
const originForGround = (gy, sc) => gy - 108 * CP * (PD / (PD + 108 * SP)) * sc;
function palette(theme) {
  const T = theme === 'latte' ? [[199, 76, 146], [134, 87, 170], [96, 66, 140]] : [[255, 226, 240], [236, 128, 190], [167, 120, 193]], out = [];
  for (let i = 0; i < NP; i++) { const u = i / (NP - 1), a = u < .5 ? T[0] : T[1], b = u < .5 ? T[1] : T[2], q = u < .5 ? u * 2 : (u - .5) * 2; out.push('rgb(' + [0, 1, 2].map(c => Math.round(lerp(a[c], b[c], q))).join(',') + ')'); }
  return out;
}
const SPR = {};
function sprites(theme) {
  if (SPR[theme]) return SPR[theme];
  return SPR[theme] = palette(theme).map(c => { const k = document.createElement('canvas'); k.width = k.height = 32; const g = k.getContext('2d'), r = g.createRadialGradient(16, 16, 0, 16, 16, 16);
    r.addColorStop(0, c); r.addColorStop(.8, c); r.addColorStop(1, c.replace('rgb', 'rgba').replace(')', ',0)')); g.fillStyle = r; g.fillRect(0, 0, 32, 32); return k; });
}
/* hand: palm plate + 4 fingers + thumb. Palms face the body when relaxed and face each other when clapping (cz = clap amount 0..1) */
function addHand(B, wr, z, hd, i, cz) {
  const sd = Math.sin(hd), cd = Math.cos(hd), d = [sd, cd, 0], wx = cd * (1 - cz), wy = -sd * (1 - cz), wl = Math.hypot(wx, wy, cz), W3 = [wx / wl, wy / wl, cz / wl],
    s = i ? -1 : 1, cvec = [cz * s, 0, (1 - cz) * s], curl = .45 * (1 - cz) + .1 * cz;
  B.push({ t: 'pl', o: [wr[0] - W3[0] * 6, wr[1] - W3[1] * 6, z - W3[2] * 6], u: [d[0] * 13, d[1] * 13, 0], v: [W3[0] * 12, W3[1] * 12, W3[2] * 12], w: 36, cols: 5, fine: 1 });
  const FL = [10, 12, 11.4, 9];
  for (let f = 0; f < 4; f++) {
    const off = (f - 1.5) * 3.4, a = [wr[0] + d[0] * 13 + W3[0] * off, wr[1] + d[1] * 13 + W3[1] * off, z + W3[2] * off], v = [d[0] + cvec[0] * curl, d[1], d[2] + cvec[2] * curl], l = Math.hypot(v[0], v[1], v[2]) / FL[f];
    B.push({ t: 'cy', a, b: [a[0] + v[0] / l, a[1] + v[1] / l, a[2] + v[2] / l], r0: 1.2, r1: .9, w: 8, sz: 1, fine: 1 });
  }
  const a = [wr[0] + d[0] * 4 + W3[0] * 6, wr[1] + d[1] * 4 + W3[1] * 6, z + W3[2] * 6], v = [d[0] * .8 + W3[0] * .55 + cvec[0] * .3 * (1 - cz), d[1] * .8 + W3[1] * .55, d[2] * .8 + W3[2] * .55 + cvec[2] * .3], l = Math.hypot(v[0], v[1], v[2]) / 9;
  B.push({ t: 'cy', a, b: [a[0] + v[0] / l, a[1] + v[1] / l, a[2] + v[2] / l], r0: 1.6, r1: 1.1, w: 9, sz: 1, fine: 1 });
}
/* CLAP HANDS: palms show to the viewer when apart and turn to face each other as they meet. side: -1 left, 1 right */
function clapHand(B, wr, side, open) {
  const k = 1.3, beta = lerp(1.3, .12, open), wd = [Math.sin(beta), 0, Math.cos(beta) * side], up = [.22, -.975, 0];
  const at = (u, h) => [wr[0] + (wd[0] * u + up[0] * h) * k, wr[1] + (wd[1] * u + up[1] * h) * k, wr[2] + (wd[2] * u + up[2] * h) * k];
  const palm = [at(-7, 1), at(7, 1), at(8, 15), at(-8, 15)];
  B.push({ t: 'pl', o: palm[0], u: [palm[3][0] - palm[0][0], palm[3][1] - palm[0][1], palm[3][2] - palm[0][2]], v: [palm[1][0] - palm[0][0], palm[1][1] - palm[0][1], palm[1][2] - palm[0][2]], w: 70, cols: 6, fine: 1, hand: 'palm' });
  [[-6, 11, -2], [-2, 14, -.7], [2.2, 13.5, .8], [6.2, 10, 2.4]].forEach(([u, len, fan]) =>
    B.push({ t: 'cy', a: at(u, 15), b: at(u + fan * (.3 + .7 * open), 15 + len), r0: 1.6, r1: 1.2, w: 18, sz: 1, fine: 1, hand: 'finger' }));
  B.push({ t: 'cy', a: at(6.5, 4), b: at(10 + 8 * open, 13), r0: 2, r1: 1.4, w: 20, sz: 1, fine: 1, hand: 'thumb' });
}
function bones(P, cz, clk) {
  const B = [], cyl = (a, b, r0, r1, w, sz) => B.push({ t: 'cy', a, b, r0, r1, w, sz }), sph = (c, r, w) => B.push({ t: 'sp', c, r, w });
  const hx = P.hx, hy = P.hy, sn = Math.sin(P.lean), cs = Math.cos(P.lean), H = [hx, hy], nk = [hx + sn * 70, hy - cs * 70], sh = [[nk[0] - 13, nk[1] + 3], [nk[0] + 13, nk[1] + 3]], hp = [[hx - 8, hy], [hx + 8, hy]];
  const L = (p, q, z, r0, r1, w, sz) => cyl([p[0], p[1], z], [q[0], q[1], z], r0, r1, w, sz), bre = 1 + .03 * Math.sin(clk * 1.7), hb = [nk[0] + sn * 28, nk[1] - cs * 28], nb = [nk[0] + sn * 10, nk[1] - cs * 10];
  L(H, nk, 0, 10.5 * bre, 12 * bre, 430, 1.9); L(nk, nb, 0, 5, 4.5, 28); sph([hb[0], hb[1], 0], 13, 150);
  const A = [0, 1].map(i => jk(sh[i][0], sh[i][1], P.arm[i][0], P.arm[i][1], 38, 34)), tilt = .12 + .28 * clamp((Math.hypot(A[0][2] - A[1][2], A[0][3] - A[1][3]) - 6) / 36);
  [0, 1].forEach(i => {
    const za = (i ? 21 : -21) * (1 - cz), zl = i ? 9 : -9, a = A[i], l = jk(hp[i][0], hp[i][1], P.leg[i][0], P.leg[i][1], 52, 50);
    if (cz > .001) {   // arms move side to side in front of the chest, elbows out
      const side = i ? 1 : -1, o = P.open === undefined ? .5 : P.open, mix = (p, q) => [lerp(p[0], q[0], cz), lerp(p[1], q[1], cz), lerp(p[2], q[2], cz)];
      const s0 = mix([sh[i][0], sh[i][1], side * 21], [nk[0], nk[1] + 6, side * 19]), el = mix([a[0], a[1], side * 21], [nk[0] + 12, nk[1] + 37, side * (26 + 12 * o)]), wr = mix([a[2], a[3], side * 21], [nk[0] + 34, nk[1] + 27 - 4 * o, side * (4 + 30 * o)]);
      cyl(s0, el, 7, 5.5, 90); cyl(el, wr, 5.5, 3.8, 80); clapHand(B, wr, side, o);
    } else { L(sh[i], [a[0], a[1]], za, 7, 5.5, 90); L([a[0], a[1]], [a[2], a[3]], za, 5.5, 4.2, 80); addHand(B, [a[2], a[3]], za, P.arm[i][1], i, 0); }
    L(hp[i], [l[0], l[1]], zl, 10, 7.5, 150); L([l[0], l[1]], [l[2], l[3]], zl, 7.5, 5.5, 130); L([l[2], l[3]], [l[2] + 15, l[3] + 3], zl, 5, 3.6, 26); sph([l[2] + 15, l[3] + 3, zl], 5.8, 30);
  });
  if (cz > .001) {   // turn the body toward the viewer
    const th = .72 * cz, c = Math.cos(th), sn2 = Math.sin(th), turn = p => [p[0] * c + p[2] * sn2, p[1], -p[0] * sn2 + p[2] * c], vec = turn;
    B.forEach(b => { if (b.t === 'cy') { b.a = turn(b.a); b.b = turn(b.b); } else if (b.t === 'sp') b.c = turn(b.c); else if (b.t === 'pl') { b.o = turn(b.o); b.u = vec(b.u); b.v = vec(b.v); } });
  }
  return B;
}
function alloc(B, n) { let tw = 0; for (let i = 0; i < B.length; i++) tw += B[i].w; let u = 0; for (let i = 0; i < B.length; i++) { const b = B[i]; b.n = i === B.length - 1 ? n - u : Math.round(n * b.w / tw); b.c0 = u; u += b.n; if (b.t === 'cy') prep(b); } return B; }
function prep(b) {
  const dx = b.b[0] - b.a[0], dy = b.b[1] - b.a[1], dz = b.b[2] - b.a[2], l = Math.hypot(dx, dy, dz) || 1, d = [dx / l, dy / l, dz / l], e = Math.abs(d[2]) > .9 ? [1, 0, 0] : [0, 0, 1];
  let n1 = [d[1] * e[2] - d[2] * e[1], d[2] * e[0] - d[0] * e[2], d[0] * e[1] - d[1] * e[0]]; const m = Math.hypot(n1[0], n1[1], n1[2]) || 1; n1 = [n1[0] / m, n1[1] / m, n1[2] / m];
  b.dx = dx; b.dy = dy; b.dz = dz; b.n1 = n1; b.n2 = [d[1] * n1[2] - d[2] * n1[1], d[2] * n1[0] - d[0] * n1[2], d[0] * n1[1] - d[1] * n1[0]];
}
function bp(b, j, n, Q) {
  if (b.t === 'sp') { const y = 1 - 2 * (j + .5) / n, r = Math.sqrt(Math.max(0, 1 - y * y)), a = j * GA; Q[0] = b.c[0] + Math.cos(a) * r * b.r; Q[1] = b.c[1] + y * b.r; Q[2] = b.c[2] + Math.sin(a) * r * b.r; }
  else if (b.t === 'cy') { const t = (j * PHI) % 1, a = 6.2832 * ((j * PH2) % 1), r = b.r0 + (b.r1 - b.r0) * t, c = Math.cos(a) * r, s = Math.sin(a) * r * (b.sz || 1), n1 = b.n1, n2 = b.n2;
    Q[0] = b.a[0] + b.dx * t + n1[0] * c + n2[0] * s; Q[1] = b.a[1] + b.dy * t + n1[1] * c + n2[1] * s; Q[2] = b.a[2] + b.dz * t + n1[2] * c + n2[2] * s; }
  else { let u, v; if (b.cols) { u = (j % b.cols) / (b.cols - 1); v = Math.floor(j / b.cols) / Math.max(1, Math.ceil(n / b.cols) - 1); } else { u = (j * PHI) % 1; v = (j * PH2) % 1; }
    Q[0] = b.o[0] + b.u[0] * u + b.v[0] * v; Q[1] = b.o[1] + b.u[1] * u + b.v[1] * v; Q[2] = b.o[2] + b.u[2] * u + b.v[2] * v; }
}
function makeDots(n) {
  const D = [], rows = Math.ceil(n / CC);
  for (let i = 0; i < n; i++) { const c = i % CC, r = Math.floor(i / CC); D.push({ x: 0, y: 26, z: 0, u: c / (CC - 1), rn: (r - (rows - 1) / 2) / ((rows - 1) / 2 || 1), s: i, lag: Math.random() * .6, sw: (Math.random() - .5) * 5, ph: Math.random() * 6 }); }
  return D;
}
const FLOORFX = { step: 1, press: 1, settle: 1, takeoff: 1, land: 1 };

function createStage(opt) {
  opt = opt || {};
  const S = { n: opt.dots || 1650, kind: opt.kind || 'walk', age: 0, prev: null, pAge: 0, w: 1, g: 0, clock: 0, fx: [] }; S.D = makeDots(S.n);
  const Q = [0, 0, 0], PJ = [0, 0, 1];
  S.setMovement = function (k) { if (k !== S.kind) { S.prev = S.kind; S.pAge = S.age; S.kind = k; S.age = 0; S.w = 0; } };
  S.restart = function () { S.age = 0; S.prev = null; S.w = 1; S.fx.length = 0; };
  S.update = function (dt, fo) {
    S.clock += dt;
    if (fo < .05) { S.age = 0; S.prev = null; S.w = 1; S.fx.length = 0; }
    else if (fo > .75) {
      const a0 = S.age; S.age += dt;
      if (S.prev) { S.pAge += dt; S.w = Math.min(1, S.w + dt / .6); if (S.w >= 1) S.prev = null; }
      else events(S.kind, a0, S.age).forEach(e => { e.t0 = S.clock; if (FLOORFX[e.type]) e.xf = e.x + S.g; S.fx.push(e); });
    }
    const v1 = GROUND_SPEED[S.kind] || 0, v0 = S.prev ? (GROUND_SPEED[S.prev] || 0) : v1; S.g += dt * lerp(v0, v1, sm(S.w));
    for (let i = S.fx.length - 1; i >= 0; i--) if (S.clock - S.fx[i].t0 > 2.2) S.fx.splice(i, 1);
  };
  function curPose() {
    const P = pose(S.kind, S.age); if (!S.prev) return P;
    const Q2 = pose(S.prev, S.pAge), w = sm(S.w), m = (a, b) => lerp(a, b, w);
    return Object.assign({}, P, { lean: m(Q2.lean, P.lean), hx: m(Q2.hx, P.hx), hy: m(Q2.hy, P.hy), arm: P.arm.map((r, i) => r.map((v, j) => m(Q2.arm[i][j], v))), leg: P.leg.map((r, i) => r.map((v, j) => m(Q2.leg[i][j], v))) });
  }
  S.draw = function (ctx, v) {
    const mx = v.mx, cy = v.cy, sc = v.sc, span = v.span, fo = v.fo, dt = v.dt || .016, W = v.W || 1e4, dark = v.theme !== 'latte', spr = sprites(v.theme), clk = S.clock;
    const clapAmt = S.kind === 'clap' ? sm(S.w) : S.prev === 'clap' ? 1 - sm(S.w) : 0;
    const B = alloc(bones(curPose(), clapAmt, clk), S.n), D = S.D, n = D.length, waveFn = v.waveFn;
    const yaw = .8 - .18 * clapAmt + .09 * Math.sin(clk * .45), cY = Math.cos(yaw), sY = Math.sin(yaw), ww = span / sc / cY * .92;
    const pj = (x, y, z) => { const xr = x * cY + z * sY, zr = -x * sY + z * cY, k = PD / (PD + y * SP + zr * CP); PJ[0] = mx + xr * k * sc; PJ[1] = cy + (y * CP - zr * SP) * k * sc; PJ[2] = k; };
    ctx.globalCompositeOperation = 'source-over';
    if (S.kind !== 'quiet') {
      const P0 = curPose(), air = Math.max(0, GY - STAND_H - P0.hy), w = (58 - Math.min(26, air)) * sc; pj(P0.hx + 4, 108, 0);
      const gr = ctx.createRadialGradient(0, 0, 0, 0, 0, w); gr.addColorStop(0, `rgba(${dark ? '190,120,255' : '90,40,120'},${(.2 - Math.min(.12, air / 200)) * sm(fo)})`); gr.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.save(); ctx.translate(PJ[0], PJ[1]); ctx.scale(1, .2); ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(0, 0, w, 0, 7); ctx.fill(); ctx.restore();
    }
    /* floor: full-width dot field scrolling with the walk; ripples travel through it on every impact */
    const fa = sm(fo), FW = [];
    S.fx.forEach(e => { if (e.xf !== undefined) { const tau = clk - e.t0; FW.push({ x: e.xf - S.g, z: e.z, r: tau * 95, A: e.p * Math.exp(-2.4 * tau) }); } });
    if (fa > .01) {
      const sx = 20, HL = Math.ceil(span / 2 / sc / cY + 60), L2 = 2 * HL, cols = Math.ceil(L2 / sx), fi = dark ? 40 : 38;
      for (let i = 0; i < cols; i++) {
        const xw = (((i * sx - S.g) % L2) + L2) % L2 - HL;
        for (let r = 0; r < 7; r++) {
          const zw = -105 + r * 35; let boost = 0;
          for (let q = 0; q < FW.length; q++) { const f = FW[q], d = Math.hypot(xw - f.x, zw - f.z), e = (d - f.r) / 10; boost += Math.exp(-e * e) * f.A; }
          boost = Math.min(1, boost); pj(xw, 108 - 16 * boost, zw);
          if (PJ[0] < -20 || PJ[0] > W + 20) continue;
          let ef = 1 - Math.abs(PJ[0] - mx) / (span * .5); ef = ef < 0 ? 0 : Math.sqrt(ef);
          const al = fa * (.42 * ef * (1 - .35 * Math.abs(zw) / 105) + .5 * boost * (ef > 0 ? 1 : 0)); if (al < .02) continue;
          const rr = (1.15 + 1.1 * boost) * sc * PJ[2]; ctx.globalAlpha = al; ctx.drawImage(spr[boost > .15 ? 14 : fi], PJ[0] - rr, PJ[1] - rr, rr * 2, rr * 2);
        }
      }
    }
    /* the dot field / figure */
    let bi = 0; const aMul = dark ? 1 : 1;
    for (let i = 0; i < n; i++) {
      const p = D[i], u = p.u, rn = p.rn; let b = 0, fine = false;
      const w = waveFn ? waveFn(u, rn) : .2 * Math.sin(u * 12 - clk * 2.2) + .05 * Math.sin(u * 37 + clk * 3.1 + rn * 2);
      let X = (u - .5) * ww, Y = 26 - w * 85 * (1 - .4 * Math.abs(rn)), Z = rn * 115;
      if (fo > .001) {
        while (bi < B.length - 1 && p.s >= B[bi].c0 + B[bi].n) bi++;
        const bb = B[bi]; bp(bb, p.s - bb.c0, bb.n, Q); fine = !!bb.fine; b = sm(clamp(fo * 1.6 - p.lag));
        X += (Q[0] - X) * b; Y += (Q[1] - Y) * b; Z += (Q[2] - Z) * b;
        if (b < 1) { const a = (1 - b) * p.sw, c = Math.cos(a), s2 = Math.sin(a), X2 = X * c + Z * s2; Z = -X * s2 + Z * c; X = X2; }
        Y += Math.sin(clk * 3 + p.ph) * .6 * b;
      }
      const k2 = 1 - Math.exp(-(14 + 90 * b) * dt); p.x += (X - p.x) * k2; p.y += (Y - p.y) * k2; p.z += (Z - p.z) * k2;
      pj(p.x, p.y, p.z); const k = PJ[2], rr = Math.max(.9, (1.8 - .25 * b) * (fine ? .78 : 1) * sc * k);
      ctx.globalAlpha = (.42 + .58 * clamp((k - .78) / .42)) * (.5 + .5 * b) * aMul;
      ctx.drawImage(spr[Math.round(clamp((p.y + 110) / 218) * (NP - 1))], PJ[0] - rr, PJ[1] - rr, rr * 2, rr * 2);
    }
    /* accents: clap ring + sparks, rising halo on a squat, nothing heavier than dots */
    S.fx.forEach(e => {
      const tau = clk - e.t0;
      if (e.type === 'clap' && tau < .36) {
        const p = tau / .36, ea = 1 - Math.pow(1 - p, 3); pj(e.x, e.y, e.z); const cx = PJ[0], cyy = PJ[1], k = PJ[2], R = (10 + 44 * ea) * sc * k;
        for (let i = 0; i < 30; i++) { const a = i / 30 * TAU; ctx.globalAlpha = (1 - p) * .85; ctx.drawImage(spr[20], cx + Math.cos(a) * R - 1.6, cyy + Math.sin(a) * R - 1.6, 3.2, 3.2); }
        for (let i = 0; i < 10; i++) { const a = i / 10 * TAU + .3, d = (6 + 70 * ea) * (.55 + .45 * ((i * 7) % 5) / 4) * sc * k; ctx.globalAlpha = (1 - p) * .9; ctx.drawImage(spr[8], cx + Math.cos(a) * d - 1.3, cyy + Math.sin(a) * d - 1.3, 2.6, 2.6); }
      } else if (e.type === 'rise' && tau < 1.3) {
        const p = tau / 1.3, yh = lerp(108, -105, sm(p));
        for (let i = 0; i < 26; i++) { const a = i / 26 * TAU; pj(Math.cos(a) * 26, yh, Math.sin(a) * 26); ctx.globalAlpha = .6 * Math.sin(Math.PI * p); ctx.drawImage(spr[12], PJ[0] - 1.8, PJ[1] - 1.8, 3.6, 3.6); }
      }
    });
    ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
    if (clapAmt > .02) {
      const at2 = (x, y, z) => { pj(x, y, z); return [PJ[0], PJ[1]]; }, mixp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      const hands = B.filter(b => b.hand).map(b => b.t === 'pl' ? { poly: [b.o, b.o.map((v, i) => v + b.u[i]), b.o.map((v, i) => v + b.u[i] + b.v[i]), b.o.map((v, i) => v + b.v[i])].map(p => at2(...p)) } : { a: at2(...b.a), b: at2(...b.b), w: b.r0 * 2.3 * sc });
      ctx.save(); ctx.globalAlpha = clapAmt; ctx.lineCap = ctx.lineJoin = 'round';
      for (let h = 0; h < 2; h++) {
        const parts = hands.slice(h * 6, h * 6 + 6);
        [[5 * sc, dark ? '#131019' : '#f8f6fb'], [0, dark ? '#4a2450' : '#f6d3e8']].forEach(([extra, col]) => parts.forEach(p => {
          ctx.strokeStyle = ctx.fillStyle = col; ctx.beginPath();
          if (p.poly) { p.poly.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.lineWidth = 3 * sc + extra; ctx.stroke(); ctx.fill(); }
          else { ctx.moveTo(p.a[0], p.a[1]); ctx.lineTo(p.b[0], p.b[1]); ctx.lineWidth = p.w + extra; ctx.stroke(); }
        }));
        ctx.fillStyle = dark ? '#ffc3e4' : '#b0186f';
        const dot = q => { ctx.beginPath(); ctx.arc(q[0], q[1], 1.15 * sc, 0, 7); ctx.fill(); };
        parts.forEach(p => {
          if (p.poly) for (let r = 0; r <= 4; r++) for (let c = 0; c <= 3; c++) dot(mixp(mixp(p.poly[0], p.poly[1], r / 4), mixp(p.poly[3], p.poly[2], r / 4), c / 3));
          else for (let r = 0; r <= 4; r++) dot(mixp(p.a, p.b, r / 4));
        });
      }
      ctx.restore();
    }
  };
  return S;
}
root.AerisMovement = { version: 2, pose, events, PERIOD, GROUND_SPEED, createStage, palette, originForGround, SK, GY };
})(typeof window !== 'undefined' ? window : globalThis);
