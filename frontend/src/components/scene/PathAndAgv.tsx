import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import type { SplitSceneRefs } from "@/components/scene/split-refs";
import type { LayerVisibility } from "@/types/warehouse";

interface PathAndAgvProps {
  start: [number, number];
  goal: [number, number];
  leftPath: [number, number][];
  rightPath: [number, number][];
  stepFloat: number;
  layers: LayerVisibility;
  splitRefs: SplitSceneRefs;
}

function buildTubeGeometry(path: [number, number][], yHeight: number): THREE.TubeGeometry | null {
  if (!path || path.length < 2) return null;
  const pts: THREE.Vector3[] = [];
  let prevKey = "";
  for (const [r, c] of path) {
    const key = `${r},${c}`;
    if (key === prevKey) continue;
    prevKey = key;
    pts.push(new THREE.Vector3(c + 0.5, yHeight, r + 0.5));
  }
  if (pts.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.2);
  const tubularSegments = Math.min(Math.max(pts.length * 2, 16), 600);
  return new THREE.TubeGeometry(curve, tubularSegments, 0.11, 8, false);
}

function updateAgvTransform(
  agv: THREE.Group | null,
  path: [number, number][],
  stepFloat: number,
) {
  if (!agv) return;
  if (!path || path.length === 0) {
    agv.visible = false;
    return;
  }
  agv.visible = true;
  const maxIdx = path.length - 1;
  const clamped = Math.max(0, Math.min(stepFloat, maxIdx));
  const idx0 = Math.floor(clamped);
  const idx1 = Math.min(idx0 + 1, maxIdx);
  const alpha = clamped - idx0;

  const [r0, c0] = path[idx0];
  const [r1, c1] = path[idx1];
  const r = r0 + (r1 - r0) * alpha;
  const c = c0 + (c1 - c0) * alpha;
  agv.position.set(c + 0.5, 0, r + 0.5);

  if (idx1 > idx0) {
    const dx = c1 - c0;
    const dz = r1 - r0;
    agv.rotation.y = Math.atan2(dx, dz);
  }
}

function ArticulatedAgv({ accentColor }: { accentColor: string }) {
  return (
    <group>
      {/* Black rubber side wheels + brushed dark metal hubs */}
      {([-0.38, 0.38] as const).map((sideX) => (
        <group key={sideX} position={[sideX, 0.12, 0]} rotation={[0, 0, Math.PI / 2]}>
          <mesh castShadow>
            <cylinderGeometry args={[0.12, 0.12, 0.08, 16]} />
            <meshStandardMaterial color="#151516" roughness={0.85} metalness={0.05} />
          </mesh>
          <mesh castShadow>
            <cylinderGeometry args={[0.075, 0.075, 0.09, 12]} />
            <meshStandardMaterial color="#2b2c30" metalness={0.85} roughness={0.32} />
          </mesh>
        </group>
      ))}

      {/* Dark brushed lower chassis apron */}
      <mesh position={[0, 0.10, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.37, 0.40, 0.10, 16]} />
        <meshStandardMaterial color="#2b2c30" metalness={0.85} roughness={0.32} />
      </mesh>

      {/* Glossy ceramic-white articulated upper shell */}
      <mesh position={[0, 0.20, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.32, 0.38, 0.14, 16]} />
        <meshPhysicalMaterial
          color="#f4f4f1"
          clearcoat={0.6}
          clearcoatRoughness={0.18}
          roughness={0.25}
          metalness={0.05}
        />
      </mesh>

      {/* Glowing planner-colored LED status ring */}
      <mesh position={[0, 0.275, 0]} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[0.28, 0.028, 8, 24]} />
        <meshStandardMaterial
          color={accentColor}
          emissive={accentColor}
          emissiveIntensity={1.6}
          toneMapped={false}
        />
      </mesh>

      {/* Forward optical sensor bar */}
      <mesh position={[0, 0.22, 0.33]} castShadow>
        <boxGeometry args={[0.20, 0.06, 0.08]} />
        <meshStandardMaterial
          color={accentColor}
          emissive={accentColor}
          emissiveIntensity={1.3}
          toneMapped={false}
        />
      </mesh>
    </group>
  );
}

export function PathAndAgv({
  start,
  goal,
  leftPath,
  rightPath,
  stepFloat,
  layers,
  splitRefs,
}: PathAndAgvProps) {
  const leftTubeGeo = useMemo(() => buildTubeGeometry(leftPath, 0.24), [leftPath]);
  const rightTubeGeo = useMemo(() => buildTubeGeometry(rightPath, 0.36), [rightPath]);

  useEffect(() => () => leftTubeGeo?.dispose(), [leftTubeGeo]);
  useEffect(() => () => rightTubeGeo?.dispose(), [rightTubeGeo]);

  useFrame(() => {
    updateAgvTransform(splitRefs.leftAgvRef.current, leftPath, stepFloat);
    updateAgvTransform(splitRefs.rightAgvRef.current, rightPath, stepFloat);
  });

  return (
    <group>
      {/* Left Baseline Path Tube (Cobalt at y=0.22) */}
      {leftTubeGeo && (
        <mesh
          ref={splitRefs.leftPathRef}
          geometry={leftTubeGeo}
          visible={layers.leftPath}
          castShadow
        >
          <meshStandardMaterial color="#1D4ED8" roughness={0.35} metalness={0.08} />
        </mesh>
      )}

      {/* Right Proposed Path Tube (Amber-Orange at y=0.34) */}
      {rightTubeGeo && (
        <mesh
          ref={splitRefs.rightPathRef}
          geometry={rightTubeGeo}
          visible={layers.rightPath}
          castShadow
        >
          <meshStandardMaterial color="#FF7A1A" roughness={0.35} metalness={0.08} />
        </mesh>
      )}

      {/* Ceramic / Brushed Metal / LED AGV Units */}
      <group ref={splitRefs.leftAgvRef}>
        <ArticulatedAgv accentColor="#1D4ED8" />
      </group>
      <group ref={splitRefs.rightAgvRef}>
        <ArticulatedAgv accentColor="#FF7A1A" />
      </group>

      {/* Architectural Start & Goal Pins */}
      <group position={[start[1] + 0.5, 0, start[0] + 0.5]}>
        <mesh position={[0, 0.025, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.25, 0.40, 24]} />
          <meshBasicMaterial color="#1D4ED8" side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.68, 0]} castShadow>
          <cylinderGeometry args={[0.035, 0.035, 1.36, 8]} />
          <meshStandardMaterial color="#27272A" metalness={0.5} roughness={0.35} />
        </mesh>
        <mesh position={[0, 1.44, 0]} castShadow>
          <sphereGeometry args={[0.16, 12, 12]} />
          <meshStandardMaterial color="#1D4ED8" roughness={0.3} metalness={0.1} />
        </mesh>
      </group>

      <group position={[goal[1] + 0.5, 0, goal[0] + 0.5]}>
        <mesh position={[0, 0.025, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.25, 0.40, 24]} />
          <meshBasicMaterial color="#FF7A1A" side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.82, 0]} castShadow>
          <cylinderGeometry args={[0.035, 0.035, 1.64, 8]} />
          <meshStandardMaterial color="#27272A" metalness={0.5} roughness={0.35} />
        </mesh>
        <mesh position={[0, 1.78, 0]} castShadow>
          <octahedronGeometry args={[0.24, 0]} />
          <meshStandardMaterial color="#FF7A1A" roughness={0.3} metalness={0.1} />
        </mesh>
      </group>
    </group>
  );
}
