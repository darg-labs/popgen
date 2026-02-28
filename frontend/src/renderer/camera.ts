import { Container } from 'pixi.js';

export interface CameraState {
  x: number;
  y: number;
  zoom: number;
}

export class Camera {
  private x = 0;
  private y = 0;
  private zoom = 1;
  private targetZoom = 1;

  private isDragging = false;
  private lastMouseX = 0;
  private lastMouseY = 0;

  private onViewportChange: ((camera: CameraState) => void) | null = null;

  constructor(
    private readonly container: Container,
    private readonly canvas: HTMLCanvasElement
  ) {
    this.setupEventListeners();
  }

  private setupEventListeners(): void {
    // Mouse drag for panning
    this.canvas.addEventListener('mousedown', this.onMouseDown.bind(this));
    this.canvas.addEventListener('mousemove', this.onMouseMove.bind(this));
    this.canvas.addEventListener('mouseup', this.onMouseUp.bind(this));
    this.canvas.addEventListener('mouseleave', this.onMouseUp.bind(this));

    // Wheel for zooming
    this.canvas.addEventListener('wheel', this.onWheel.bind(this), { passive: false });

    // Touch support
    this.canvas.addEventListener('touchstart', this.onTouchStart.bind(this), { passive: false });
    this.canvas.addEventListener('touchmove', this.onTouchMove.bind(this), { passive: false });
    this.canvas.addEventListener('touchend', this.onTouchEnd.bind(this));
  }

  private onMouseDown(e: MouseEvent): void {
    if (e.button === 0 || e.button === 1) { // Left or middle click
      this.isDragging = true;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
      this.canvas.style.cursor = 'grabbing';
    }
  }

  private onMouseMove(e: MouseEvent): void {
    if (this.isDragging) {
      const dx = e.clientX - this.lastMouseX;
      const dy = e.clientY - this.lastMouseY;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;

      this.x += dx / this.zoom;
      this.y += dy / this.zoom;
      this.updateTransform();
      this.notifyViewportChange();
    }
  }

  private onMouseUp(): void {
    this.isDragging = false;
    this.canvas.style.cursor = 'grab';
  }

  private onWheel(e: WheelEvent): void {
    e.preventDefault();

    const zoomFactor = e.deltaY > 0 ? 0.9 : 1.1;
    const newZoom = Math.max(0.1, Math.min(10, this.zoom * zoomFactor));

    // Zoom towards mouse position
    const rect = this.canvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    // Calculate world position under mouse before zoom
    const worldX = (mouseX - this.container.x) / this.zoom;
    const worldY = (mouseY - this.container.y) / this.zoom;

    this.zoom = newZoom;

    // Adjust position to keep world point under mouse
    this.container.x = mouseX - worldX * this.zoom;
    this.container.y = mouseY - worldY * this.zoom;

    // Update stored position
    this.x = this.container.x / this.zoom;
    this.y = this.container.y / this.zoom;

    this.updateTransform();
    this.notifyViewportChange();
  }

  private onTouchStart(e: TouchEvent): void {
    if (e.touches.length === 1) {
      e.preventDefault();
      this.isDragging = true;
      this.lastMouseX = e.touches[0].clientX;
      this.lastMouseY = e.touches[0].clientY;
    }
  }

  private onTouchMove(e: TouchEvent): void {
    if (this.isDragging && e.touches.length === 1) {
      e.preventDefault();
      const dx = e.touches[0].clientX - this.lastMouseX;
      const dy = e.touches[0].clientY - this.lastMouseY;
      this.lastMouseX = e.touches[0].clientX;
      this.lastMouseY = e.touches[0].clientY;

      this.x += dx / this.zoom;
      this.y += dy / this.zoom;
      this.updateTransform();
      this.notifyViewportChange();
    }
  }

  private onTouchEnd(): void {
    this.isDragging = false;
  }

  private updateTransform(): void {
    this.container.scale.set(this.zoom);
    this.container.x = this.x * this.zoom;
    this.container.y = this.y * this.zoom;
  }

  private notifyViewportChange(): void {
    if (this.onViewportChange) {
      this.onViewportChange(this.getState());
    }
  }

  setViewportChangeHandler(handler: (camera: CameraState) => void): void {
    this.onViewportChange = handler;
  }

  getState(): CameraState {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: -this.x,
      y: -this.y,
      zoom: this.zoom,
    };
  }

  getViewportBounds(): { x: number; y: number; width: number; height: number; zoom: number } {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: -this.x,
      y: -this.y,
      width: rect.width / this.zoom,
      height: rect.height / this.zoom,
      zoom: this.zoom,
    };
  }

  centerOn(worldX: number, worldY: number): void {
    const rect = this.canvas.getBoundingClientRect();
    this.x = rect.width / 2 / this.zoom - worldX;
    this.y = rect.height / 2 / this.zoom - worldY;
    this.updateTransform();
    this.notifyViewportChange();
  }

  setZoom(zoom: number): void {
    this.zoom = Math.max(0.1, Math.min(10, zoom));
    this.updateTransform();
    this.notifyViewportChange();
  }
}
