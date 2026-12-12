import { Environment, Lightformer } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { Component, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { CameraRig } from "@/components/scene/CameraRig";
import { PathAndAgv } from "@/components/scene/PathAndAgv";
import type { SplitSceneRefs } from "@/components/scene/split-refs";
import { WarehouseWorld } from "@/components/scene/WarehouseWorld";
import type { CameraPreset, FloorTool, LayerVisibility, ViewMode } from "@/types/warehouse";

interface ErrorBoundaryState {
  error: Error | null;
}

class WebGLErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="m-6 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-4 text-[12px] text-[#18181B]">
          3D WebGL viewport unavailable ({this.state.error.message}). Benchmarks tab and API controls remain active.
        </div>
      );
    }
    return this.props.children;
  }
}

interface StudioLightsProps {
  width: number;
  height: number;
  shadowsEnabled: boolean;
}

function StudioLights({ width, height, shadowsEnabled }: StudioLightsProps) {
  const sunRef = useRef<THREE.DirectionalLight>(null);
  const cx = width / 2;
  const cz = height / 2;
  const span = Math.max(width, height, 40);
  const halfExtent = Math.max(width, height) * 0.58 + 10;

  useEffect(() => {
    const sun = sunRef.current;
    if (!sun) return;
    sun.target.position.set(cx, 0, cz);
    sun.target.updateMatrixWorld();
    const sCam = sun.shadow.camera;
    sCam.left = -halfExtent;
    sCam.right = halfExtent;
    sCam.top = halfExtent;
    sCam.bottom = -halfExtent;
    sCam.near = 1;
    sCam.far = span * 3.5;
    sCam.updateProjectionMatrix();
  }, [cx, cz, halfExtent, span]);

  return (
    <>
      {/* Procedural Studio Lightbox (zero external HDRI requests) */}
      <Environment frames={1} resolution={256}>
        <Lightformer
          form="rect"
          intensity={2.2}
          position={[0, 18, 0]}
          rotation-x={Math.PI / 2}
          scale={[36, 28, 1]}
        />
        <Lightformer
          form="rect"
          intensity={1.4}
          position={[-18, 6, 0]}
          rotation-y={Math.PI / 2}
          scale={[24, 12, 1]}
        />
        <Lightformer
          form="rect"
          intensity={1.1}
          position={[18, 6, 0]}
          rotation-y={-Math.PI / 2}
          scale={[24, 12, 1]}
        />
        <Lightformer form="rect" intensity={1.6} position={[0, 10, -18]} scale={[28, 8, 1]} />
      </Environment>

      <hemisphereLight args={["#ffffff", "#d8d4ca", 0.9]} />
      <directionalLight
        ref={sunRef}
        position={[cx + span * 0.6, span * 1.2, cz + span * 0.5]}
        intensity={1.15}
        color="#fffdf8"
        castShadow={shadowsEnabled}
        shadow-mapSize={[2048, 2048]}
        shadow-normalBias={0.035}
        shadow-bias={-0.0002}
      />
      <directionalLight
        position={[cx - span * 0.7, span * 0.65, cz - span * 0.6]}
        intensity={0.55}
        color="#c4d4ed"
      />
    </>
  );
}

export interface WarehouseCanvasProps {
  width: number;
  height: number;
  baseObstacles: Uint8Array;
  obstacles: Uint8Array;
  dynamicObstacles: [number, number][];
  congestionCells: [number, number, number][];
  changedCells: [number, number][];
  start: [number, number];
  goal: [number, number];
  leftPath: [number, number][];
  rightPath: [number, number][];
  leftExpanded: [number, number][];
  rightExpanded: [number, number][];
  compareNonce: number;
  eventNonce: number;
  stepFloat: number;
  viewMode: ViewMode;
  cameraPreset: CameraPreset;
  fitNonce: number;
  layers: LayerVisibility;
  activeTool: FloorTool;
  onHoverCell: (cell: [number, number] | null) => void;
  onClickCell: (r: number, c: number) => void;
  onPaintStart: (r: number, c: number) => void;
  onPaintDrag: (r: number, c: number) => void;
  onPaintEnd: () => void;
  onCameraPresetBreak: (next: CameraPreset) => void;
}

/** Snippet E: Strictly ONE WebGL <Canvas> with procedural studio lightbox & PCF shadows. */
export function WarehouseCanvas(props: WarehouseCanvasProps) {
  const [orbitEnabled, setOrbitEnabled] = useState(true);

  const leftFrontierRef = useRef<THREE.InstancedMesh>(null);
  const rightFrontierRef = useRef<THREE.InstancedMesh>(null);
  const leftPathRef = useRef<THREE.Mesh>(null);
  const rightPathRef = useRef<THREE.Mesh>(null);
  const leftAgvRef = useRef<THREE.Group>(null);
  const rightAgvRef = useRef<THREE.Group>(null);

  const splitRefs: SplitSceneRefs = useMemo(
    () => ({
      leftFrontierRef,
      rightFrontierRef,
      leftPathRef,
      rightPathRef,
      leftAgvRef,
      rightAgvRef,
    }),
    [],
  );

  const radius = 0.5 * Math.hypot(Math.max(props.width, 20), Math.max(props.height, 20));
  const farEstimate = Math.max(radius * 4.5, 280);

  return (
    <WebGLErrorBoundary>
      <Canvas
        shadows="percentage"
        dpr={[1, 2]}
        camera={{ fov: 42, near: 0.5, far: farEstimate, position: [80, 110, 120] }}
        gl={{
          antialias: true,
          powerPreference: "high-performance",
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.08,
        }}
        className="h-full w-full"
      >
        <color attach="background" args={["#ECEAE4"]} />
        <fog attach="fog" args={["#ECEAE4", farEstimate * 0.45, farEstimate * 1.35]} />

        <StudioLights
          width={props.width}
          height={props.height}
          shadowsEnabled={props.layers.shadowsGrid}
        />

        {props.width > 0 && props.height > 0 && (
          <>
            <WarehouseWorld
              width={props.width}
              height={props.height}
              baseObstacles={props.baseObstacles}
              obstacles={props.obstacles}
              dynamicObstacles={props.dynamicObstacles}
              congestionCells={props.congestionCells}
              changedCells={props.changedCells}
              leftExpanded={props.leftExpanded}
              rightExpanded={props.rightExpanded}
              compareNonce={props.compareNonce}
              eventNonce={props.eventNonce}
              layers={props.layers}
              activeTool={props.activeTool}
              splitRefs={splitRefs}
              onHoverCell={props.onHoverCell}
              onClickCell={props.onClickCell}
              onPaintStart={props.onPaintStart}
              onPaintDrag={props.onPaintDrag}
              onPaintEnd={props.onPaintEnd}
              onOrbitEnabledChange={setOrbitEnabled}
            />

            <PathAndAgv
              start={props.start}
              goal={props.goal}
              leftPath={props.leftPath}
              rightPath={props.rightPath}
              stepFloat={props.stepFloat}
              layers={props.layers}
              splitRefs={splitRefs}
            />

            <CameraRig
              width={props.width}
              height={props.height}
              preset={props.cameraPreset}
              fitNonce={props.fitNonce}
              viewMode={props.viewMode}
              orbitEnabled={orbitEnabled}
              layers={props.layers}
              hasLeftPath={props.leftPath.length > 0}
              hasRightPath={props.rightPath.length > 0}
              rightPathLength={props.rightPath.length}
              splitRefs={splitRefs}
              onCameraPresetBreak={props.onCameraPresetBreak}
            />
          </>
        )}
      </Canvas>
    </WebGLErrorBoundary>
  );
}
