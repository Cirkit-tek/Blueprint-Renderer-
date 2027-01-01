import math
import os
import sys
import numpy as np
import pygame
import moderngl
import trimesh

WIDTH, HEIGHT = 1280, 720
GRID_COLS, GRID_ROWS = 24, 13   # Set to 16, 9 for the wider grid layout
XRAY_ALPHA = 0.15               # Hidden-line opacity (0.10–0.20)

# Exact square grid sheet margins
MARGIN_L, MARGIN_T, MARGIN_R, MARGIN_B = 34, 26, 16, 16
CELL = min((WIDTH - MARGIN_L - MARGIN_R) // GRID_COLS, (HEIGHT - MARGIN_T - MARGIN_B) // GRID_ROWS)
FRAME_W, FRAME_H = CELL * GRID_COLS, CELL * GRID_ROWS
FRAME_L = MARGIN_L + (WIDTH - MARGIN_L - MARGIN_R - FRAME_W) // 2
FRAME_T = MARGIN_T + (HEIGHT - MARGIN_T - MARGIN_B - FRAME_H) // 2

# (name, bg_rgb, col_low, col_mid, col_high, grid_sign, ui_rgb)
THEMES = [
    ("Blueprint", (0.050, 0.235, 0.460), (1.00, 1.00, 1.00), (1.00, 1.00, 1.00), (1.00, 1.00, 1.00),  1.0, (235, 245, 255)),
    ("Drafting",  (0.935, 0.948, 0.962), (0.08, 0.13, 0.22), (0.08, 0.13, 0.22), (0.08, 0.13, 0.22), -1.0, (32,  46,  70)),
    ("Magma",     (0.045, 0.028, 0.095), (0.58, 0.16, 0.56), (0.94, 0.37, 0.38), (0.99, 0.85, 0.45),  1.0, (232, 224, 245)),
    ("Viridis",   (0.038, 0.075, 0.130), (0.13, 0.50, 0.68), (0.17, 0.74, 0.54), (0.90, 0.92, 0.18),  1.0, (215, 238, 246)),
]

GRID_VERT = """
#version 330 core
in vec2 in_pos;

void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

GRID_FRAG = """
#version 330 core
uniform vec3 bg_color;
uniform vec2 resolution;
uniform vec2 frame_origin;
uniform vec2 frame_size;
uniform float cell_size;
uniform float grid_sign;
out vec4 frag_color;

void main() {
    vec2 p = vec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y) - frame_origin;
    if (p.x < 0.0 || p.y < 0.0 || p.x > frame_size.x || p.y > frame_size.y) {
        frag_color = vec4(bg_color, 1.0);
        return;
    }
    float minor_step = cell_size / 4.0;
    vec2 minor_d = min(mod(p, minor_step), minor_step - mod(p, minor_step));
    vec2 major_d = min(mod(p, cell_size), cell_size - mod(p, cell_size));
    float minor_line = 1.0 - step(0.60, min(minor_d.x, minor_d.y));
    float major_line = 1.0 - step(0.95, min(major_d.x, major_d.y));
    vec3 col = clamp(bg_color + grid_sign * (vec3(0.025) * minor_line + vec3(0.075) * major_line), 0.0, 1.0);
    frag_color = vec4(col, 1.0);
}
"""

MASK_VERT = """
#version 330 core
in vec3 in_pos;
uniform mat4 mvp;

void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

MASK_FRAG = """
#version 330 core
uniform vec3 fill_color;
out vec4 frag_color;

void main() {
    frag_color = vec4(fill_color, 1.0);
}
"""

LINE_VERT = """
#version 330 core
in vec3 in_pos;
uniform mat4 mvp;
uniform float depth_bias;
uniform float y_min;
uniform float y_max;
out float v_h;

void main() {
    vec4 clip = mvp * vec4(in_pos, 1.0);
    clip.z -= depth_bias * clip.w;
    gl_Position = clip;
    v_h = clamp((in_pos.y - y_min) / max(y_max - y_min, 0.0001), 0.0, 1.0);
}
"""

LINE_FRAG = """
#version 330 core
uniform vec3 col_low;
uniform vec3 col_mid;
uniform vec3 col_high;
uniform float line_alpha;
in float v_h;
out vec4 frag_color;

void main() {
    vec3 rgb = v_h < 0.5
        ? mix(col_low, col_mid, v_h * 2.0)
        : mix(col_mid, col_high, (v_h - 0.5) * 2.0);
    frag_color = vec4(rgb, line_alpha);
}
"""

UI_VERT = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_uv;
}
"""

UI_FRAG = """
#version 330 core
uniform sampler2D ui_tex;
in vec2 v_uv;
out vec4 frag_color;

void main() {
    frag_color = texture(ui_tex, v_uv);
}
"""


def perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) * 0.5)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, np.array([0.0, 1.0, 0.0], dtype="f4"))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype="f4")
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye)
    return m


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    mesh.merge_vertices()
    orig_extents = mesh.extents.astype("f4").copy()
    mesh.vertices -= mesh.bounding_box.centroid
    max_ext = float(np.max(mesh.extents))
    if max_ext > 0.0:
        mesh.vertices /= max_ext * 0.5
    return mesh, orig_extents


def filter_edges(verts, adj_edges, n0, n1, dots, midpoints, boundary, angle, cam_pos, use_sil):
    if len(adj_edges) == 0:
        kept = boundary
    else:
        sharp = dots <= math.cos(math.radians(angle))
        if use_sil:
            view_dirs = cam_pos - midpoints
            d0 = np.sum(n0 * view_dirs, axis=1)
            d1 = np.sum(n1 * view_dirs, axis=1)
            mask = sharp | ((d0 * d1) <= 0.0)
        else:
            mask = sharp

        kept = adj_edges[mask]
        if len(boundary) > 0:
            kept = np.vstack([kept, boundary]) if len(kept) > 0 else boundary

    if len(kept) == 0:
        return np.empty((0, 3), dtype="f4")
    return np.ascontiguousarray(verts[kept].reshape(-1, 3), dtype="f4")


def project_point(pt, mvp):
    v = mvp @ np.array([pt[0], pt[1], pt[2], 1.0], dtype="f4")
    if v[3] <= 0.001:
        return None
    ndc = v[:3] / v[3]
    return np.array([(ndc[0] * 0.5 + 0.5) * WIDTH, (0.5 - ndc[1] * 0.5) * HEIGHT], dtype="f4")


def build_sheet(font, ui_rgb, bg_rgb, filename):
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    border_col = (*ui_rgb, 215)
    bg = tuple(int(c * 255) for c in bg_rgb)

    pygame.draw.rect(surf, border_col, (FRAME_L, FRAME_T, FRAME_W, FRAME_H), 1)
    for c in range(GRID_COLS):
        txt = font.render(str(c + 1), True, ui_rgb)
        surf.blit(txt, txt.get_rect(center=(FRAME_L + int((c + 0.5) * CELL), FRAME_T // 2)))
    for r in range(GRID_ROWS):
        txt = font.render(chr(ord("A") + r), True, ui_rgb)
        surf.blit(txt, txt.get_rect(center=(FRAME_L // 2, FRAME_T + int((r + 0.5) * CELL))))

    lbl = font.render(filename, True, ui_rgb)
    bw, bh = lbl.get_width() + 22, 26
    box = pygame.Rect(FRAME_L + FRAME_W - bw - 14, FRAME_T + FRAME_H - bh - 12, bw, bh)
    pygame.draw.rect(surf, (*bg, 235), box)
    pygame.draw.rect(surf, border_col, box, 1)
    surf.blit(lbl, lbl.get_rect(center=box.center))
    return surf


def draw_dimension(surf, font, ui_rgb, p0, p1, offset_vec, value, mvp):
    pts = [
        project_point(p0 + offset_vec * 0.05, mvp),
        project_point(p0 + offset_vec * 0.22, mvp),
        project_point(p1 + offset_vec * 0.05, mvp),
        project_point(p1 + offset_vec * 0.22, mvp),
        project_point(p0 + offset_vec * 0.16, mvp),
        project_point(p1 + offset_vec * 0.16, mvp),
    ]
    if any(p is None for p in pts):
        return

    def pt(v):
        return (int(round(float(v[0]))), int(round(float(v[1]))))

    e0, t0, e1, t1, q0, q1 = pts
    line_col = (*ui_rgb, 170)
    ext_col = (*ui_rgb, 115)

    pygame.draw.line(surf, ext_col, pt(e0), pt(t0), 1)
    pygame.draw.line(surf, ext_col, pt(e1), pt(t1), 1)

    d = q1 - q0
    length = float(np.linalg.norm(d))
    if length < 22.0:
        return
    u = d / length
    n = np.array([-u[1], u[0]], dtype="f4")

    txt = font.render(f"{value:.2f}", True, ui_rgb)
    mid = 0.5 * (q0 + q1)
    gap = max(txt.get_width(), txt.get_height()) * 0.62 + 6.0

    if length > gap * 2.0 + 18.0:
        pygame.draw.line(surf, line_col, pt(q0), pt(mid - u * gap), 1)
        pygame.draw.line(surf, line_col, pt(mid + u * gap), pt(q1), 1)
        surf.blit(txt, txt.get_rect(center=pt(mid)))
    else:
        pygame.draw.line(surf, line_col, pt(q0), pt(q1), 1)
        surf.blit(txt, txt.get_rect(center=pt(mid + n * 14.0)))

    for tip, sign in ((q0, 1.0), (q1, -1.0)):
        base = tip + u * (sign * 7.5)
        pygame.draw.polygon(surf, line_col, [pt(tip), pt(base + n * 2.8), pt(base - n * 2.8)])


if len(sys.argv) < 2:
    print("Usage: python blueprint.py path/to/model.obj")
    sys.exit(1)

if not os.path.isfile(sys.argv[1]):
    print(f"Error: file not found: {sys.argv[1]}")
    sys.exit(1)

model_name = os.path.basename(sys.argv[1])
mesh, orig_extents = load_mesh(sys.argv[1])
verts = mesh.vertices.astype("f4")
bmin, bmax = mesh.bounds[0].astype("f4"), mesh.bounds[1].astype("f4")
tri_verts = np.ascontiguousarray(verts[mesh.faces].reshape(-1, 3), dtype="f4")

adj_edges = mesh.face_adjacency_edges
adj_faces = mesh.face_adjacency
n0 = mesh.face_normals[adj_faces[:, 0]].astype("f4")
n1 = mesh.face_normals[adj_faces[:, 1]].astype("f4")
dots = np.sum(n0 * n1, axis=1)
midpoints = verts[adj_edges].mean(axis=1)

unique_e, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
boundary = unique_e[counts == 1]

pygame.init()
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
pygame.display.set_mode((WIDTH, HEIGHT), pygame.OPENGL | pygame.DOUBLEBUF)

ctx = moderngl.create_context()
ctx.enable(moderngl.BLEND)
ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

grid_prog = ctx.program(vertex_shader=GRID_VERT, fragment_shader=GRID_FRAG)
mask_prog = ctx.program(vertex_shader=MASK_VERT, fragment_shader=MASK_FRAG)
line_prog = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
ui_prog = ctx.program(vertex_shader=UI_VERT, fragment_shader=UI_FRAG)

quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
grid_vbo = ctx.buffer(quad.tobytes())
grid_vao = ctx.vertex_array(grid_prog, [(grid_vbo, "2f", "in_pos")])

ui_quad = np.array([-1, -1, 0, 1, 1, -1, 1, 1, -1, 1, 0, 0, 1, 1, 1, 0], dtype="f4")
ui_vbo = ctx.buffer(ui_quad.tobytes())
ui_vao = ctx.vertex_array(ui_prog, [(ui_vbo, "2f 2f", "in_pos", "in_uv")])
ui_tex = ctx.texture((WIDTH, HEIGHT), 4)
ui_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

tri_vbo = ctx.buffer(tri_verts.tobytes())
tri_vao = ctx.vertex_array(mask_prog, [(tri_vbo, "3f", "in_pos")])

line_vbo = ctx.buffer(reserve=max(len(adj_edges) + len(boundary), 1) * 2 * 3 * 4)
line_vao = ctx.vertex_array(line_prog, [(line_vbo, "3f", "in_pos")])

font = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
to_bytes = getattr(pygame.image, "tobytes", pygame.image.tostring)
proj = perspective(40.0, WIDTH / HEIGHT, 0.1, 50.0)
target = np.zeros(3, dtype="f4")

yaw, pitch, dist = 0.6, 0.3, 3.0
angle = 25.0
theme_idx = 0
use_sil = True
use_occlusion = True
use_xray = True
use_grid = True
use_bias = True
use_dims = True
auto_spin = False
dragging = False
dirty = True
sheet_dirty = True
num_verts = 0
sheet_surf = None
clock = pygame.time.Clock()

while True:
    dt = clock.tick(60) / 1000.0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            dragging = True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            dragging = False
        elif event.type == pygame.MOUSEMOTION and dragging:
            dx, dy = event.rel
            yaw -= dx * 0.007
            pitch = max(-1.5, min(1.5, pitch + dy * 0.007))
            dirty = True
        elif event.type == pygame.MOUSEWHEEL:
            dist = max(0.8, min(12.0, dist * (0.9 if event.y > 0 else 1.1)))
            dirty = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()
            elif event.key == pygame.K_LEFTBRACKET:
                angle = max(0.0, angle - 3.0)
                dirty = True
            elif event.key == pygame.K_RIGHTBRACKET:
                angle = min(90.0, angle + 3.0)
                dirty = True
            elif event.key == pygame.K_s:
                use_sil = not use_sil
                dirty = True
            elif event.key == pygame.K_o:
                use_occlusion = not use_occlusion
            elif event.key == pygame.K_x:
                use_xray = not use_xray
            elif event.key == pygame.K_g:
                use_grid = not use_grid
                dirty = True
            elif event.key == pygame.K_b:
                use_bias = not use_bias
            elif event.key == pygame.K_d:
                use_dims = not use_dims
                dirty = True
            elif event.key == pygame.K_t:
                theme_idx = (theme_idx + 1) % len(THEMES)
                sheet_dirty = dirty = True
            elif event.key == pygame.K_SPACE:
                auto_spin = not auto_spin

    if auto_spin:
        yaw += dt * 0.55
        dirty = True

    eye = np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ], dtype="f4")

    mvp = proj @ look_at(eye, target)
    mvp_bytes = np.ascontiguousarray(mvp.T, dtype="f4").tobytes()
    name, bg, col_low, col_mid, col_high, grid_sign, ui_rgb = THEMES[theme_idx]

    if sheet_dirty or sheet_surf is None:
        sheet_surf = build_sheet(font, ui_rgb, bg, model_name)
        sheet_dirty = False

    if dirty:
        line_verts = filter_edges(verts, adj_edges, n0, n1, dots, midpoints, boundary, angle, eye, use_sil)
        num_verts = len(line_verts)
        if num_verts > 0:
            line_vbo.write(line_verts.tobytes())

        ui_surf = sheet_surf.copy() if use_grid else pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        if use_dims:
            xf, xb = (bmax[0], bmin[0]) if eye[0] >= 0 else (bmin[0], bmax[0])
            zf = bmax[2] if eye[2] >= 0 else bmin[2]
            xd = 1.0 if eye[0] >= 0 else -1.0
            zd = 1.0 if eye[2] >= 0 else -1.0

            draw_dimension(ui_surf, font, ui_rgb, np.array([bmin[0], bmin[1], zf], "f4"), np.array([bmax[0], bmin[1], zf], "f4"), np.array([0, 0, zd], "f4"), orig_extents[0], mvp)
            draw_dimension(ui_surf, font, ui_rgb, np.array([xf, bmin[1], bmin[2]], "f4"), np.array([xf, bmin[1], bmax[2]], "f4"), np.array([xd, 0, 0], "f4"), orig_extents[2], mvp)
            draw_dimension(ui_surf, font, ui_rgb, np.array([xb, bmin[1], zf], "f4"), np.array([xb, bmax[1], zf], "f4"), np.array([-xd, 0, 0], "f4"), orig_extents[1], mvp)

        ui_tex.write(to_bytes(ui_surf, "RGBA"))
        dirty = False

    pygame.display.set_caption(
        f"Blueprint | {name} | Angle: {angle:.0f}° | [T] Theme  [X] X-Ray: {'ON' if use_xray else 'OFF'}  [D] Dim  [G] Grid  [O] Occ"
    )

    ctx.fbo.color_mask = (True, True, True, True)
    ctx.fbo.depth_mask = True
    ctx.clear(*bg, 1.0, depth=1.0)

    # Pass 1: Procedural Blueprint Drafting Grid
    if use_grid:
        ctx.disable(moderngl.DEPTH_TEST)
        grid_prog["bg_color"].value = bg
        grid_prog["resolution"].value = (float(WIDTH), float(HEIGHT))
        grid_prog["frame_origin"].value = (float(FRAME_L), float(FRAME_T))
        grid_prog["frame_size"].value = (float(FRAME_W), float(FRAME_H))
        grid_prog["cell_size"].value = float(CELL)
        grid_prog["grid_sign"].value = grid_sign
        grid_vao.render(moderngl.TRIANGLE_STRIP)

    # Pass 2: Depth-Only Occlusion Mask (fills Z-buffer without hiding the grid)
    if use_occlusion:
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<"
        ctx.fbo.depth_mask = True
        ctx.fbo.color_mask = (False, False, False, False)
        mask_prog["mvp"].write(mvp_bytes)
        mask_prog["fill_color"].value = bg
        tri_vao.render(moderngl.TRIANGLES)
        ctx.fbo.color_mask = (True, True, True, True)
    else:
        ctx.disable(moderngl.DEPTH_TEST)

    if num_verts > 0:
        line_prog["mvp"].write(mvp_bytes)
        line_prog["y_min"].value = float(bmin[1])
        line_prog["y_max"].value = float(bmax[1])
        line_prog["col_low"].value = col_low
        line_prog["col_mid"].value = col_mid
        line_prog["col_high"].value = col_high

        # Pass 3: Solid Semi-Transparent X-Ray Hidden Lines
        if use_occlusion and use_xray:
            ctx.depth_func = ">"
            ctx.fbo.depth_mask = False
            line_prog["depth_bias"].value = 0.0
            line_prog["line_alpha"].value = XRAY_ALPHA
            line_vao.render(moderngl.LINES, vertices=num_verts)

        # Pass 4: Crisp Visible Front Lines
        ctx.depth_func = "<="
        ctx.fbo.depth_mask = True
        line_prog["depth_bias"].value = 0.0004 if use_bias else 0.0
        line_prog["line_alpha"].value = 0.95
        line_vao.render(moderngl.LINES, vertices=num_verts)


    # Pass 5: Sheet Border, Filename Box & 3D Dimensions
    ctx.disable(moderngl.DEPTH_TEST)
    ui_tex.use(0)
    ui_prog["ui_tex"].value = 0
    ui_vao.render(moderngl.TRIANGLE_STRIP)

    pygame.display.flip()
