// Isometric projection constants
export const TILE_WIDTH = 64;
export const TILE_HEIGHT = 32;

// Convert world coordinates to screen (isometric) coordinates
export function worldToScreen(worldX: number, worldY: number): [number, number] {
  const screenX = (worldX - worldY) * (TILE_WIDTH / 2);
  const screenY = (worldX + worldY) * (TILE_HEIGHT / 2);
  return [screenX, screenY];
}

// Convert screen coordinates to world coordinates
export function screenToWorld(screenX: number, screenY: number): [number, number] {
  const worldX = (screenX / (TILE_WIDTH / 2) + screenY / (TILE_HEIGHT / 2)) / 2;
  const worldY = (screenY / (TILE_HEIGHT / 2) - screenX / (TILE_WIDTH / 2)) / 2;
  return [worldX, worldY];
}

// Direction angles (8 directions)
export const DIRECTION_ANGLES: Record<number, number> = {
  0: 0,           // North
  1: Math.PI / 4, // NE
  2: Math.PI / 2, // East
  3: (3 * Math.PI) / 4, // SE
  4: Math.PI,     // South
  5: (5 * Math.PI) / 4, // SW
  6: (3 * Math.PI) / 2, // West
  7: (7 * Math.PI) / 4, // NW
};

// Get direction from angle
export function angleToDirection(angle: number): number {
  // Normalize angle to 0-2PI
  const normalized = ((angle % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  // Convert to 0-7
  return Math.round(normalized / (Math.PI / 4)) % 8;
}

// Get angle from direction
export function directionToAngle(direction: number): number {
  return DIRECTION_ANGLES[direction] ?? 0;
}
