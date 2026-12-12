import type { RefObject } from "react";
import type { Group, InstancedMesh, Mesh } from "three";

export interface SplitSceneRefs {
  leftFrontierRef: RefObject<InstancedMesh | null>;
  rightFrontierRef: RefObject<InstancedMesh | null>;
  leftPathRef: RefObject<Mesh | null>;
  rightPathRef: RefObject<Mesh | null>;
  leftAgvRef: RefObject<Group | null>;
  rightAgvRef: RefObject<Group | null>;
}
