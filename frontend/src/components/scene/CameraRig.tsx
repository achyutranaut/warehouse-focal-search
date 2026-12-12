import { OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { type ComponentRef, useEffect, useRef } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { SplitSceneRefs } from "@/components/scene/split-refs";
import type { CameraPreset, LayerVisibility, ViewMode } from "@/types/warehouse";

interface CameraRigProps {
  width: number;
  height: number;
  preset: CameraPreset;
  fitNonce: number;
  viewMode: ViewMode;
  orbitEnabled: boolean;
  layers: LayerVisibility;
  hasLeftPath: boolean;
  hasRightPath: boolean;
  rightPathLength: number;
  splitRefs: SplitSceneRefs;
  onCameraPresetBreak: (next: CameraPreset) => void;
}

function SplitScissorPass({
  viewMode,
  layers,
  hasLeftPath,
  hasRightPath,
  splitRefs,
}: Pick<
  CameraRigProps,
  "viewMode" | "layers" | "hasLeftPath" | "hasRightPath" | "splitRefs"
>) {
  const { gl, scene, camera, size } = useThree();

  // Register priority-1 render loop ONLY while Split mode is active
  useFrame(() => {
    const w = size.width;
    const h = size.height;
    if (w <= 0 || h <= 0) return;

    const halfW = Math.floor(w / 2);
    const persp = camera as THREE.PerspectiveCamera;
    persp.aspect = Math.max(halfW, 1) / Math.max(h, 1);
    persp.updateProjectionMatrix();

    const lf = splitRefs.leftFrontierRef.current;
    const rf = splitRefs.rightFrontierRef.current;
    const lp = splitRefs.leftPathRef.current;
    const rp = splitRefs.rightPathRef.current;
    const la = splitRefs.leftAgvRef.current;
    const ra = splitRefs.rightAgvRef.current;

    gl.setScissorTest(true);

    // Left viewport (Cobalt Baseline)
    gl.setViewport(0, 0, halfW, h);
    gl.setScissor(0, 0, halfW, h);
    if (lf) lf.visible = layers.leftFrontier;
    if (lp) lp.visible = layers.leftPath;
    if (la) la.visible = hasLeftPath;
    if (rf) rf.visible = false;
    if (rp) rp.visible = false;
    if (ra) ra.visible = false;
    gl.render(scene, camera);

    // Right viewport (Signal Amber-Orange Proposed)
    gl.setViewport(halfW, 0, w - halfW, h);
    gl.setScissor(halfW, 0, w - halfW, h);
    if (lf) lf.visible = false;
    if (lp) lp.visible = false;
    if (la) la.visible = false;
    if (rf) rf.visible = layers.rightFrontier;
    if (rp) rp.visible = layers.rightPath;
    if (ra) ra.visible = hasRightPath;
    gl.render(scene, camera);

    // Restore unified visibility
    if (lf) lf.visible = layers.leftFrontier;
    if (rf) rf.visible = layers.rightFrontier;
    if (lp) lp.visible = layers.leftPath;
    if (rp) rp.visible = layers.rightPath;
    if (la) la.visible = hasLeftPath;
    if (ra) ra.visible = hasRightPath;
    gl.setScissorTest(false);
  }, 1);

  useEffect(() => {
    if (viewMode !== "split") return;
    return () => {
      const persp = camera as THREE.PerspectiveCamera;
      persp.aspect = Math.max(size.width, 1) / Math.max(size.height, 1);
      persp.updateProjectionMatrix();
      gl.setScissorTest(false);
      gl.setViewport(0, 0, size.width, size.height);
    };
  }, [camera, gl, size.height, size.width, viewMode]);

  return null;
}

export function CameraRig({
  width,
  height,
  preset,
  fitNonce,
  viewMode,
  orbitEnabled,
  layers,
  hasLeftPath,
  hasRightPath,
  rightPathLength,
  splitRefs,
  onCameraPresetBreak,
}: CameraRigProps) {
  const controlsRef = useRef<ComponentRef<typeof OrbitControls>>(null);
  const { camera, size } = useThree();
  const prevMapKeyRef = useRef<string>("");
  const lerpStateRef = useRef<{
    startMs: number;
    durationMs: number;
    fromPos: THREE.Vector3;
    fromTarget: THREE.Vector3;
    toPos: THREE.Vector3;
    toTarget: THREE.Vector3;
  } | null>(null);

  const computeFitTargets = (targetPreset: CameraPreset) => {
    const cx = width / 2;
    const cz = height / 2;
    const center = new THREE.Vector3(cx, 0, cz);
    const radius = 0.5 * Math.hypot(Math.max(width, 20), Math.max(height, 20));
    const persp = camera as THREE.PerspectiveCamera;
    const effW = viewMode === "split" ? Math.max(size.width / 2, 1) : Math.max(size.width, 1);
    const effH = Math.max(size.height, 1);
    const effAspect = effW / effH;
    const vFov = THREE.MathUtils.degToRad(persp.fov || 42);
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(effAspect, 0.45));

    const hw = width / 2 + 2.2;
    const hh = height / 2 + 2.2;

    if (targetPreset === "top") {
      const topDistV = hh / Math.tan(vFov / 2);
      const topDistH = hw / Math.tan(hFov / 2);
      const distTop = Math.max(topDistV / 0.78, topDistH / 0.90) * 1.06;
      persp.far = Math.max(distTop * 3.5, radius * 5.0);
      persp.updateProjectionMatrix();
      return {
        toPos: new THREE.Vector3(cx, distTop, cz + 0.02),
        toTarget: center,
      };
    }

    if (
      targetPreset === "chase" &&
      hasRightPath &&
      rightPathLength >= 2 &&
      splitRefs.rightAgvRef.current?.visible
    ) {
      const agvPos = splitRefs.rightAgvRef.current.position;
      persp.far = Math.max(radius * 5.0, 400);
      persp.updateProjectionMatrix();
      return {
        toPos: agvPos.clone().add(new THREE.Vector3(-12, 15, 16)),
        toTarget: agvPos.clone(),
      };
    }

    // 40-deg Isometric elevation + 18-deg azimuth with bounding-box screen margin for header & dock
    const elev = THREE.MathUtils.degToRad(40);
    const azim = THREE.MathUtils.degToRad(18);
    const cosE = Math.cos(elev);
    const sinE = Math.sin(elev);
    const cosA = Math.cos(azim);
    const sinA = Math.sin(azim);

    const projHalfW = hw * cosA + hh * sinA;
    const projHalfH = (hw * sinA + hh * cosA) * sinE + 1.5 * cosE;
    const distH = projHalfW / Math.tan(hFov / 2);
    const distV = projHalfH / Math.tan(vFov / 2);
    const dist = Math.max(distH / 0.92, distV / 0.76) * 1.06;

    persp.far = Math.max(dist * 3.5, radius * 5.0);
    persp.updateProjectionMatrix();

    return {
      toPos: new THREE.Vector3(
        cx + dist * cosE * sinA,
        dist * sinE,
        cz + dist * cosE * cosA,
      ),
      toTarget: new THREE.Vector3(cx, 0, cz + height * 0.03),
    };
  };

  useEffect(() => {
    if (width <= 0 || height <= 0) return;
    const mapKey = `${width}x${height}`;
    const isNewMap = prevMapKeyRef.current !== mapKey;
    prevMapKeyRef.current = mapKey;

    const { toPos, toTarget } = computeFitTargets(preset);
    if (isNewMap) {
      camera.position.copy(toPos);
      if (controlsRef.current) {
        controlsRef.current.target.copy(toTarget);
        controlsRef.current.update();
      }
      lerpStateRef.current = null;
    } else if (preset !== "chase") {
      const currTarget =
        controlsRef.current?.target.clone() ?? new THREE.Vector3(width / 2, 0, height / 2);
      lerpStateRef.current = {
        startMs: performance.now(),
        durationMs: 420,
        fromPos: camera.position.clone(),
        fromTarget: currTarget,
        toPos,
        toTarget,
      };
    }
  }, [width, height, preset, fitNonce]);

  useFrame(() => {
    const controls = controlsRef.current as unknown as OrbitControlsImpl | null;
    if (!controls) return;

    const lerp = lerpStateRef.current;
    if (lerp) {
      const t = Math.min((performance.now() - lerp.startMs) / lerp.durationMs, 1);
      const smooth = t * t * (3 - 2 * t);
      camera.position.lerpVectors(lerp.fromPos, lerp.toPos, smooth);
      controls.target.lerpVectors(lerp.fromTarget, lerp.toTarget, smooth);
      if (t >= 1) lerpStateRef.current = null;
    } else if (
      preset === "chase" &&
      hasRightPath &&
      rightPathLength >= 2 &&
      splitRefs.rightAgvRef.current?.visible
    ) {
      const agvPos = splitRefs.rightAgvRef.current.position;
      if (Number.isFinite(agvPos.x) && Number.isFinite(agvPos.z)) {
        const desiredCam = agvPos.clone().add(new THREE.Vector3(-10, 14, 15));
        controls.target.lerp(agvPos, 0.12);
        camera.position.lerp(desiredCam, 0.09);
      }
    }

    controls.update();
  });

  return (
    <>
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enabled={orbitEnabled}
        enableDamping
        dampingFactor={0.08}
        maxPolarAngle={Math.PI * 0.48}
        minDistance={8}
        maxDistance={650}
        onStart={() => {
          lerpStateRef.current = null;
          if (preset === "chase") onCameraPresetBreak("iso");
        }}
      />
      {viewMode === "split" && (
        <SplitScissorPass
          viewMode={viewMode}
          layers={layers}
          hasLeftPath={hasLeftPath}
          hasRightPath={hasRightPath}
          splitRefs={splitRefs}
        />
      )}
    </>
  );
}
