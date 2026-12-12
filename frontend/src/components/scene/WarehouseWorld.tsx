import type { ThreeEvent } from "@react-three/fiber";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { SplitSceneRefs } from "@/components/scene/split-refs";
import type { FloorTool, LayerVisibility } from "@/types/warehouse";

interface WarehouseWorldProps {
  width: number;
  height: number;
  baseObstacles: Uint8Array;
  obstacles: Uint8Array;
  dynamicObstacles: [number, number][];
  congestionCells: [number, number, number][];
  changedCells: [number, number][];
  leftExpanded: [number, number][];
  rightExpanded: [number, number][];
  compareNonce: number;
  eventNonce: number;
  layers: LayerVisibility;
  activeTool: FloorTool;
  splitRefs: SplitSceneRefs;
  onHoverCell: (cell: [number, number] | null) => void;
  onClickCell: (r: number, c: number) => void;
  onPaintStart: (r: number, c: number) => void;
  onPaintDrag: (r: number, c: number) => void;
  onPaintEnd: () => void;
  onOrbitEnabledChange: (enabled: boolean) => void;
}

export function WarehouseWorld({
  width,
  height,
  baseObstacles,
  obstacles,
  dynamicObstacles,
  congestionCells,
  changedCells,
  leftExpanded,
  rightExpanded,
  compareNonce,
  eventNonce,
  layers,
  activeTool,
  splitRefs,
  onHoverCell,
  onClickCell,
  onPaintStart,
  onPaintDrag,
  onPaintEnd,
  onOrbitEnabledChange,
}: WarehouseWorldProps) {
  const staticRackRef = useRef<THREE.InstancedMesh>(null);
  const dynamicBodyRef = useRef<THREE.InstancedMesh>(null);
  const dynamicCapRef = useRef<THREE.InstancedMesh>(null);
  const congestionRef = useRef<THREE.InstancedMesh>(null);

  const [hoveredCell, setHoveredCell] = useState<[number, number] | null>(null);
  const pointerDownRef = useRef(false);
  const pointerMovedRef = useRef(false);
  const pointerDownPosRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const frontierAnimStartRef = useRef<number>(0);
  const frontierDoneRef = useRef<boolean>(true);
  const dropAnimStartRef = useRef<number>(0);
  const dropDoneRef = useRef<boolean>(true);

  const dummy = useMemo(() => new THREE.Object3D(), []);
  const tempColor = useMemo(() => new THREE.Color(), []);

  const cx = width / 2;
  const cz = height / 2;
  const span = Math.max(width, height, 40);
  const radius = 0.5 * Math.hypot(Math.max(width, 20), Math.max(height, 20));
  const nCells = Math.max(width * height, 1);

  // Chamfered architectural studio baseplate beneath the grid slab
  const baseplateGeo = useMemo(() => {
    const pad = 1.8;
    const w = width + pad * 2;
    const h = height + pad * 2;
    const c = 1.4;
    const shape = new THREE.Shape();
    shape.moveTo(c, 0);
    shape.lineTo(w - c, 0);
    shape.lineTo(w, c);
    shape.lineTo(w, h - c);
    shape.lineTo(w - c, h);
    shape.lineTo(c, h);
    shape.lineTo(0, h - c);
    shape.lineTo(0, c);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.45,
      bevelEnabled: true,
      bevelThickness: 0.08,
      bevelSize: 0.08,
      bevelSegments: 2,
    });
    geo.rotateX(Math.PI / 2);
    geo.computeBoundingBox();
    const maxY = geo.boundingBox ? geo.boundingBox.max.y : 0.08;
    geo.translate(-pad, -maxY - 0.014, -pad);
    return geo;
  }, [width, height]);

  useEffect(() => () => baseplateGeo.dispose(), [baseplateGeo]);

  // Etched grid lines overlay above concrete floor slab
  const gridGeo = useMemo(() => {
    const verts: number[] = [];
    const y = 0.006;
    for (let c = 0; c <= width; c += 1) verts.push(c, y, 0, c, y, height);
    for (let r = 0; r <= height; r += 1) verts.push(0, y, r, width, y, r);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    return geo;
  }, [width, height]);

  useEffect(() => () => gridGeo.dispose(), [gridGeo]);

  // Flat extruded floor heat pad geometry (height=0.05) + frontier tile geometry
  const congGeo = useMemo(() => new THREE.BoxGeometry(0.92, 0.05, 0.92), []);
  const frontierGeo = useMemo(() => {
    const g = new THREE.PlaneGeometry(0.86, 0.86);
    g.rotateX(-Math.PI / 2);
    return g;
  }, []);

  useEffect(() => {
    return () => {
      congGeo.dispose();
      frontierGeo.dispose();
    };
  }, [congGeo, frontierGeo]);

  // Hover wireframe reticle
  const reticleGeo = useMemo(() => {
    const pts = [
      new THREE.Vector3(-0.49, 0.04, -0.49),
      new THREE.Vector3(0.49, 0.04, -0.49),
      new THREE.Vector3(0.49, 0.04, 0.49),
      new THREE.Vector3(-0.49, 0.04, 0.49),
    ];
    return new THREE.BufferGeometry().setFromPoints(pts);
  }, []);

  useEffect(() => () => reticleGeo.dispose(), [reticleGeo]);

  // Rebuild static warehouse stone racks when base/unblocked mask updates
  useEffect(() => {
    const mesh = staticRackRef.current;
    if (!mesh || width <= 0 || height <= 0) return;
    let idx = 0;
    for (let r = 0; r < height; r += 1) {
      for (let c = 0; c < width; c += 1) {
        const flat = r * width + c;
        if (baseObstacles[flat] === 1 && obstacles[flat] === 1) {
          const h = 1.22 + ((r * 7 + c * 13) % 3) * 0.04;
          dummy.position.set(c + 0.5, h / 2, r + 0.5);
          dummy.scale.set(1, h, 1);
          dummy.updateMatrix();
          mesh.setMatrixAt(idx, dummy.matrix);
          idx += 1;
        }
      }
    }
    mesh.count = idx;
    mesh.instanceMatrix.needsUpdate = true;
  }, [width, height, baseObstacles, obstacles, dummy]);

  // Rebuild dynamic obstacle crates + congestion washes
  const changedSet = useMemo(
    () => new Set(changedCells.map(([r, c]) => r * width + c)),
    [changedCells, width],
  );

  useEffect(() => {
    const body = dynamicBodyRef.current;
    const cap = dynamicCapRef.current;
    if (body && cap) {
      for (let i = 0; i < dynamicObstacles.length; i += 1) {
        const [r, c] = dynamicObstacles[i];
        const boost = changedSet.has(r * width + c) ? 2.2 : 0;
        dummy.scale.set(1, 1, 1);
        dummy.position.set(c + 0.5, 0.665 + boost, r + 0.5);
        dummy.updateMatrix();
        body.setMatrixAt(i, dummy.matrix);

        dummy.position.set(c + 0.5, 1.39 + boost, r + 0.5);
        dummy.updateMatrix();
        cap.setMatrixAt(i, dummy.matrix);
      }
      body.count = dynamicObstacles.length;
      cap.count = dynamicObstacles.length;
      body.instanceMatrix.needsUpdate = true;
      cap.instanceMatrix.needsUpdate = true;
      if (changedSet.size > 0 && dynamicObstacles.length > 0) {
        dropAnimStartRef.current = performance.now();
        dropDoneRef.current = false;
      } else {
        dropDoneRef.current = true;
      }
    }

    const cong = congestionRef.current;
    if (cong) {
      if (congestionCells.length === 0) {
        cong.setColorAt(0, tempColor.setHex(0xf59e0b));
      }
      for (let i = 0; i < congestionCells.length; i += 1) {
        const [r, c, mult] = congestionCells[i];
        dummy.scale.set(1, 1, 1);
        dummy.position.set(c + 0.5, 0.028, r + 0.5);
        dummy.updateMatrix();
        cong.setMatrixAt(i, dummy.matrix);
        if (mult >= 3.5) tempColor.setHex(0xb91c1c);
        else if (mult >= 1.8) tempColor.setHex(0xea580c);
        else tempColor.setHex(0xf59e0b);
        cong.setColorAt(i, tempColor);
      }
      cong.count = congestionCells.length;
      cong.instanceMatrix.needsUpdate = true;
      if (cong.instanceColor) cong.instanceColor.needsUpdate = true;
    }
  }, [dynamicObstacles, congestionCells, changedSet, eventNonce, width, dummy, tempColor]);

  // Populate frontier clouds on comparison updates
  useEffect(() => {
    const lf = splitRefs.leftFrontierRef.current;
    const rf = splitRefs.rightFrontierRef.current;
    if (lf) {
      for (let i = 0; i < leftExpanded.length; i += 1) {
        const [r, c] = leftExpanded[i];
        dummy.scale.set(1, 1, 1);
        dummy.position.set(c + 0.5, 0.018, r + 0.5);
        dummy.updateMatrix();
        lf.setMatrixAt(i, dummy.matrix);
      }
      lf.instanceMatrix.needsUpdate = true;
      lf.count = 0;
    }
    if (rf) {
      for (let i = 0; i < rightExpanded.length; i += 1) {
        const [r, c] = rightExpanded[i];
        dummy.scale.set(1, 1, 1);
        dummy.position.set(c + 0.5, 0.024, r + 0.5);
        dummy.updateMatrix();
        rf.setMatrixAt(i, dummy.matrix);
      }
      rf.instanceMatrix.needsUpdate = true;
      rf.count = 0;
    }
    frontierAnimStartRef.current = performance.now();
    frontierDoneRef.current = false;
  }, [leftExpanded, rightExpanded, compareNonce, dummy, splitRefs]);

  useFrame(() => {
    const now = performance.now();
    if (!frontierDoneRef.current) {
      const progress = Math.min((now - frontierAnimStartRef.current) / 340, 1);
      if (splitRefs.leftFrontierRef.current) {
        splitRefs.leftFrontierRef.current.count = Math.floor(leftExpanded.length * progress);
      }
      if (splitRefs.rightFrontierRef.current) {
        splitRefs.rightFrontierRef.current.count = Math.floor(rightExpanded.length * progress);
      }
      if (progress >= 1) frontierDoneRef.current = true;
    }

    if (!dropDoneRef.current && dynamicBodyRef.current && dynamicCapRef.current) {
      const t = Math.min((now - dropAnimStartRef.current) / 380, 1);
      const easeOut = 1 - (1 - t) * (1 - t) * (1 - t);
      const offset = 2.2 * (1 - easeOut);
      dummy.scale.set(1, 1, 1);
      for (let i = 0; i < dynamicObstacles.length; i += 1) {
        const [r, c] = dynamicObstacles[i];
        if (changedSet.has(r * width + c)) {
          dummy.position.set(c + 0.5, 0.665 + offset, r + 0.5);
          dummy.updateMatrix();
          dynamicBodyRef.current.setMatrixAt(i, dummy.matrix);

          dummy.position.set(c + 0.5, 1.39 + offset, r + 0.5);
          dummy.updateMatrix();
          dynamicCapRef.current.setMatrixAt(i, dummy.matrix);
        }
      }
      dynamicBodyRef.current.instanceMatrix.needsUpdate = true;
      dynamicCapRef.current.instanceMatrix.needsUpdate = true;
      if (t >= 1) dropDoneRef.current = true;
    }
  });

  const isPaintTool = activeTool === "block" || activeTool === "congestion_4" || activeTool === "unblock";

  const pointToCell = (pt: THREE.Vector3): [number, number] | null => {
    const c = Math.floor(pt.x);
    const r = Math.floor(pt.z);
    if (r < 0 || r >= height || c < 0 || c >= width) return null;
    return [r, c];
  };

  useEffect(() => {
    const handleWindowPointerUp = () => {
      if (!pointerDownRef.current) return;
      pointerDownRef.current = false;
      onOrbitEnabledChange(true);
      if (isPaintTool) {
        onPaintEnd();
      }
    };
    window.addEventListener("pointerup", handleWindowPointerUp);
    return () => window.removeEventListener("pointerup", handleWindowPointerUp);
  }, [isPaintTool, onOrbitEnabledChange, onPaintEnd]);

  const handleFloorPointerMove = (e: ThreeEvent<PointerEvent>) => {
    const cell = pointToCell(e.point);
    setHoveredCell(cell);
    onHoverCell(cell);
    if (pointerDownRef.current && e.buttons === 1) {
      const distPx = Math.hypot(
        e.clientX - pointerDownPosRef.current.x,
        e.clientY - pointerDownPosRef.current.y,
      );
      if (distPx > 5) {
        pointerMovedRef.current = true;
      }
      if (cell && isPaintTool) {
        onPaintDrag(cell[0], cell[1]);
      }
    }
  };

  const handleFloorPointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (e.button !== 0) return;
    pointerDownRef.current = true;
    pointerMovedRef.current = false;
    pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
    const cell = pointToCell(e.point);
    if (isPaintTool) {
      e.stopPropagation();
      onOrbitEnabledChange(false);
      if (cell) onPaintStart(cell[0], cell[1]);
    }
  };

  const handleFloorClick = (e: ThreeEvent<MouseEvent>) => {
    const distPx = Math.hypot(
      e.clientX - pointerDownPosRef.current.x,
      e.clientY - pointerDownPosRef.current.y,
    );
    if (pointerMovedRef.current || distPx > 5 || isPaintTool) return;
    const cell = pointToCell(e.point);
    if (cell) onClickCell(cell[0], cell[1]);
  };

  return (
    <group>
      {/* Infinite warm studio ground plane beneath architectural plinth */}
      <mesh
        position={[cx, -0.64, cz]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
      >
        <planeGeometry args={[span * 10, span * 10]} />
        <meshStandardMaterial color="#ECEAE4" roughness={1} metalness={0} />
      </mesh>

      {/* Subtle drafting alignment rings & perimeter tick marks (opacity 0.14) */}
      <group position={[cx, -0.635, cz]} rotation={[-Math.PI / 2, 0, 0]}>
        <mesh>
          <ringGeometry args={[radius * 1.07, radius * 1.07 + 0.25, 128]} />
          <meshBasicMaterial color="#18181B" transparent opacity={0.14} side={THREE.DoubleSide} />
        </mesh>
        <mesh>
          <ringGeometry args={[radius * 1.15, radius * 1.15 + 0.14, 128]} />
          <meshBasicMaterial color="#18181B" transparent opacity={0.14} side={THREE.DoubleSide} />
        </mesh>
      </group>

      {/* Chamfered dark-graphite architectural plinth strictly below y=0 floor slab */}
      <mesh geometry={baseplateGeo} receiveShadow castShadow>
        <meshStandardMaterial color="#2b2c30" roughness={0.48} metalness={0.38} />
      </mesh>

      {/* Interactive warehouse slab floor (#E5E2DA warm concrete) */}
      <mesh
        position={[cx, 0.002, cz]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
        onPointerMove={handleFloorPointerMove}
        onPointerOut={() => {
          setHoveredCell(null);
          onHoverCell(null);
        }}
        onPointerDown={handleFloorPointerDown}
        onClick={handleFloorClick}
      >
        <planeGeometry args={[width, height]} />
        <meshStandardMaterial color="#E5E2DA" roughness={0.9} metalness={0.02} />
      </mesh>

      {/* Etched aisle grid lines */}
      <lineSegments geometry={gridGeo} visible={layers.shadowsGrid}>
        <lineBasicMaterial color="#D3CFC5" transparent opacity={0.72} />
      </lineSegments>

      {/* Static Warehouse Stone Racks */}
      <instancedMesh
        ref={staticRackRef}
        args={[undefined, undefined, nCells]}
        castShadow
        receiveShadow
        frustumCulled={false}
      >
        <boxGeometry args={[0.88, 1.0, 0.88]} />
        <meshStandardMaterial color="#C6C2B8" roughness={0.84} metalness={0.04} />
      </instancedMesh>

      {/* Dynamic S1/S3 Obstacles: Dark Anodized Metal Body + #FF7A1A Hazard Cap (h=1.45 total) */}
      <instancedMesh
        ref={dynamicBodyRef}
        args={[undefined, undefined, nCells]}
        castShadow
        receiveShadow
        frustumCulled={false}
      >
        <boxGeometry args={[0.82, 1.33, 0.82]} />
        <meshStandardMaterial color="#27272A" metalness={0.45} roughness={0.35} />
      </instancedMesh>
      <instancedMesh
        ref={dynamicCapRef}
        args={[undefined, undefined, nCells]}
        castShadow
        frustumCulled={false}
      >
        <boxGeometry args={[0.84, 0.12, 0.84]} />
        <meshStandardMaterial color="#FF7A1A" roughness={0.38} metalness={0.1} />
      </instancedMesh>

      {/* S2 Congestion Thermal Floor Pads (flat 0.05 height at y=0.028) */}
      <instancedMesh
        ref={congestionRef}
        args={[congGeo, undefined, nCells]}
        visible={layers.heatmap}
        frustumCulled={false}
      >
        <meshBasicMaterial color="#FFFFFF" transparent opacity={0.48} depthWrite={false} />
      </instancedMesh>

      {/* Search Frontiers: Cobalt vs Signal Amber-Orange */}
      <instancedMesh
        ref={splitRefs.leftFrontierRef}
        args={[frontierGeo, undefined, nCells]}
        visible={layers.leftFrontier}
        frustumCulled={false}
      >
        <meshBasicMaterial color="#1D4ED8" transparent opacity={0.24} depthWrite={false} />
      </instancedMesh>
      <instancedMesh
        ref={splitRefs.rightFrontierRef}
        args={[frontierGeo, undefined, nCells]}
        visible={layers.rightFrontier}
        frustumCulled={false}
      >
        <meshBasicMaterial color="#FF7A1A" transparent opacity={0.26} depthWrite={false} />
      </instancedMesh>

      {/* Hover wireframe reticle */}
      {hoveredCell && (
        <lineLoop
          geometry={reticleGeo}
          position={[hoveredCell[1] + 0.5, 0, hoveredCell[0] + 0.5]}
        >
          <lineBasicMaterial color="#18181B" />
        </lineLoop>
      )}
    </group>
  );
}
