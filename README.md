# Blueprint Renderer

A real-time 60 FPS GPU engineering blueprint viewer built in Python with **ModernGL**, **Pygame-ce**, **NumPy**, and **Trimesh**. It converts raw 3D meshes (`.obj`, `.stl`, `.ply`, `.glb`) into interactive CAD-style technical drawings with hidden-line occlusion, transparent X-ray views, dynamic 3D dimensions, and switchable drafting themes.

---

## Features

* **Feature Edge & Silhouette Extraction:** Strips flat-surface triangulation clutter using adjacent face normal dot products ($\vec{n}_0 \cdot \vec{n}_1 \le \cos\theta$) and computes real-time view-dependent silhouettes on curved surfaces.
* **Depth-Tested Occlusion & X-Ray Lines:** Uses a depth-only triangle mask so front edges render razor-sharp while hidden internal geometry appears as subtle, semi-transparent X-ray lines over the background grid.
* **Clip-Space Depth Bias:** Eliminates Z-fighting between edges and coplanar mesh triangles in the vertex shader (`clip.z -= depth_bias * clip.w`).
* **Drafting Sheet & Dynamic 3D Dimensions:** Renders a procedural 24×13 square drafting grid (`1–24`, `A–M`), filename title box, and camera-facing bounding-box dimensions (`W × H × D`).
* **4 Built-In Themes:** Cycle live between **Blueprint** (Deep Cyanotype), **Drafting** (Light), and height-mapped **Magma** and **Viridis** color ramps.

---

## Rendering Pipeline

Each frame runs a five-pass OpenGL 3.3 Core pipeline:

1. **Pass 1 — Procedural Drafting Grid:** Full-screen fragment shader drawing major cells with 4×4 minor subdivisions inside the sheet border.
2. **Pass 2 — Depth-Only Occlusion Mask:** Renders mesh triangles with color writes disabled (`ctx.fbo.color_mask = (False, False, False, False)`) to populate the Z-buffer without hiding the background grid.
3. **Pass 3 — Transparent X-Ray Hidden Lines:** Renders edges strictly behind the surface (`depth_func = ">"`) with depth writing disabled (`ctx.fbo.depth_mask = False`).
4. **Pass 4 — Visible Front Lines:** Renders front-facing edges (`depth_func = "<="`) with clip-space depth bias enabled.
5. **Pass 5 — Sheet Frame & 3D Dimensions:** Composites the coordinate border, filename box, and projected 3D dimension callouts as an alpha-blended overlay.

---

## Installation & Usage

Requires Python 3.10+ and an OpenGL 3.3+ compatible GPU.

```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt

python blueprint.py "model_path"

