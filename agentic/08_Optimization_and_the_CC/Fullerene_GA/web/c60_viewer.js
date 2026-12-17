const bondKey = (a, b) => `${Math.min(a, b)}:${Math.max(a, b)}`;

const C0 = [0x1f, 0x77, 0xb4];
const hexRGB = (hex) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));

function prepareFrame({ coords_angstrom: coords, bonds, pentagons, colors }) {
  const pentagonEdges = new Set();
  for (const ring of pentagons) {
    ring.forEach((a, i) => pentagonEdges.add(bondKey(a, ring[(i + 1) % ring.length])));
  }
  return {
    coords,
    colors: colors ? colors.map(hexRGB) : null,
    bonds: bonds.map(([a, b]) => ({ a, b, pentagon: pentagonEdges.has(bondKey(a, b)) })),
  };
}

function drawBond(ctx, { a, b, pentagon }) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy);
  if (length <= a.radius + b.radius) return;

  // Clip the line to the atom rims so a bond does not paint over its own atoms.
  const from = a.radius / length;
  const to = b.radius / length;
  ctx.lineWidth = pentagon ? 2.5 : 1.5;
  ctx.strokeStyle = pentagon ? "#d62728" : "#9AA3B5";
  ctx.beginPath();
  ctx.moveTo(a.x + dx * from, a.y + dy * from);
  ctx.lineTo(b.x - dx * to, b.y - dy * to);
  ctx.stroke();
}

function drawAtom(ctx, atom, clusterRadius) {
  const fog = 0.42 * (1 - atom.z / clusterRadius) / 2;
  const rgb = (atom.color ?? C0).map(channel => Math.round(channel + (255 - channel) * fog));
  ctx.fillStyle = `rgb(${rgb.join(",")})`;
  ctx.beginPath();
  ctx.arc(atom.x, atom.y, atom.radius, 0, 2 * Math.PI);
  ctx.fill();
}

/** Mount centered cluster frames on a canvas with a CSS-controlled size. */
export function mountViewer(canvas, frames, { initialFrame = 0, autoRotate = true } = {}) {
  function checkFrame(k) {
    if (!Number.isInteger(k) || k < 0 || k >= frames.length) {
      throw new RangeError(`Frame index out of range: ${k}`);
    }
  }

  checkFrame(initialFrame);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("A 2D canvas context is required");

  const view = canvas.ownerDocument.defaultView;
  const motion = view.matchMedia("(prefers-reduced-motion: reduce)");
  let prepared, clusterRadius, cameraDistance;
  function load(newFrames) {
    frames = newFrames;
    prepared = frames.map(prepareFrame);
    clusterRadius = 0;
    for (const { coords } of prepared) {
      for (const p of coords) clusterRadius = Math.max(clusterRadius, Math.hypot(...p));
    }
    clusterRadius ||= 1;
    cameraDistance = 4 * clusterRadius;
  }
  load(frames);

  let frameIndex = initialFrame;
  let rotation = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  let width = 0;
  let height = 0;
  let drag = null;
  let request = null;
  let lastTime = null;
  let pixelRatioQuery;
  let destroyed = false;

  function rotate(dx, dy) {
    const [x, y, z] = rotation;
    const yawX = Math.cos(dx);
    const yawZ = Math.sin(dx);
    const pitchY = Math.cos(dy);
    const pitchZ = Math.sin(dy);
    const turnedX = x.map((value, i) => yawX * value + yawZ * z[i]);
    const turnedZ = z.map((value, i) => yawX * value - yawZ * x[i]);
    rotation = [
      turnedX,
      y.map((value, i) => pitchY * value - pitchZ * turnedZ[i]),
      turnedZ.map((value, i) => pitchY * value + pitchZ * y[i]),
    ];
  }

  function draw() {
    if (destroyed || width <= 0 || height <= 0) return;

    const pixelWidth = Math.max(1, Math.round(width * view.devicePixelRatio));
    const pixelHeight = Math.max(1, Math.round(height * view.devicePixelRatio));
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    ctx.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineCap = "round";

    const scale = 0.42 * Math.min(width, height) / clusterRadius;
    const atomRadius = Math.max(2, Math.min(9, 0.17 * scale));
    const { coords, bonds, colors } = prepared[frameIndex];
    const atoms = coords.map(([x, y, z], i) => {
      const [rx, ry, rz] = rotation.map(row => row[0] * x + row[1] * y + row[2] * z);
      const perspective = cameraDistance / (cameraDistance - rz);
      return {
        x: width / 2 + rx * scale * perspective,
        y: height / 2 - ry * scale * perspective,
        z: rz,
        radius: atomRadius * perspective,
        color: colors?.[i],
      };
    });

    // Paint far to near, using the midpoint depth for each bond.
    const items = [...atoms];
    for (const bond of bonds) {
      const a = atoms[bond.a];
      const b = atoms[bond.b];
      items.push({ a, b, z: (a.z + b.z) / 2, pentagon: bond.pentagon });
    }
    items.sort((a, b) => a.z - b.z);
    for (const item of items) {
      if (item.a) drawBond(ctx, item);
      else drawAtom(ctx, item, clusterRadius);
    }
  }

  function canRotate() {
    return !destroyed && autoRotate && !motion.matches && !drag && width > 0 && height > 0;
  }

  function animate(time) {
    request = null;
    if (!canRotate()) return;
    if (lastTime !== null) {
      rotate(0.00025 * Math.min(time - lastTime, 50), 0);
      draw();
    }
    lastTime = time;
    request = view.requestAnimationFrame(animate);
  }

  function updateAnimation() {
    if (canRotate()) {
      if (request === null) request = view.requestAnimationFrame(animate);
    } else {
      if (request !== null) view.cancelAnimationFrame(request);
      request = null;
      lastTime = null;
    }
  }

  const pointerListeners = {
    pointerdown(event) {
      if (drag || event.button !== 0) return;
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(drag.id);
      updateAnimation();
    },
    pointermove(event) {
      if (!drag || event.pointerId !== drag.id) return;
      rotate((event.clientX - drag.x) * 0.01, (event.clientY - drag.y) * 0.01);
      drag.x = event.clientX;
      drag.y = event.clientY;
      draw();
    },
    pointerup: endDrag,
    pointercancel: endDrag,
    lostpointercapture: endDrag,
  };

  function endDrag(event) {
    if (!drag || event.pointerId !== drag.id) return;
    drag = null;
    updateAnimation();
  }

  function watchPixelRatio() {
    pixelRatioQuery?.removeEventListener("change", watchPixelRatio);
    pixelRatioQuery = view.matchMedia(`(resolution: ${view.devicePixelRatio}dppx)`);
    pixelRatioQuery.addEventListener("change", watchPixelRatio);
    draw();
  }

  const observer = new view.ResizeObserver(([entry]) => {
    ({ width, height } = entry.contentRect);
    draw();
    updateAnimation();
  });
  const touchAction = canvas.style.touchAction;
  canvas.style.touchAction = "none";
  for (const [type, listener] of Object.entries(pointerListeners)) {
    canvas.addEventListener(type, listener);
  }
  motion.addEventListener("change", updateAnimation);
  watchPixelRatio();
  rotate(0.45, 0.35);
  observer.observe(canvas);

  return {
    setFrame(k) {
      if (destroyed) return;
      checkFrame(k);
      frameIndex = k;
      draw();
    },
    setFrames(newFrames, k = 0) {
      if (destroyed) return;
      load(newFrames);
      checkFrame(k);
      frameIndex = k;
      draw();
    },
    setAutoRotate(enabled) {
      autoRotate = Boolean(enabled);
      updateAnimation();
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      updateAnimation();
      observer.disconnect();
      motion.removeEventListener("change", updateAnimation);
      pixelRatioQuery.removeEventListener("change", watchPixelRatio);
      for (const [type, listener] of Object.entries(pointerListeners)) {
        canvas.removeEventListener(type, listener);
      }
      if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
      drag = null;
      canvas.style.touchAction = touchAction;
    },
  };
}
