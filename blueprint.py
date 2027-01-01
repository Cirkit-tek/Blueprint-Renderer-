import math
import os
import sys
import numpy as np
import pygame
import moderngl
import trimesh

WIDTH, HEIGHT = 1280, 720
GRID_MAJOR_COLS = 24.0
GRID_SUBDIV = 4.0
DASH_LENGTH = 3.2
DASH_GAP = 1.6

THEMES = [
    {
        "name": "DEEP CYANOTYPE",
        "bg": (0.050, 0.235, 0.460),
        "fill": (0.058, 0.255, 0.495),
        "line": (1.00, 1.00, 1.00, 0.95),
        "xray": (0.78, 0.92, 1.00, 0.14),
        "dim": (0.72, 0.88, 1.00, 0.55),
        "minor_delta": 0.032,
        "major_delta": 0.085,
        "hud_fg": (240, 246, 255),
        "hud_bg": (10, 36, 72, 205),
    },
    {
        "name": "WHITE DRAFTING",
        "bg": (0.945, 0.955, 0.965),
        "fill": (0.920, 0.935, 0.950),
        "line": (0.08, 0.11, 0.16, 0.95),
        "xray": (0.16, 0.22, 0.30, 0.18),
        "dim": (0.14, 0.30, 0.52, 0.65),
        "minor_delta": -0.035,
        "major_delta": -0.085,
        "hud_fg": (22, 30, 42),
        "hud_bg": (235, 240, 246, 215),
    },
    {
        "name": "MAGMA",
        "bg": (0.055, 0.028, 0.085),
        "fill": (0.075, 0.038, 0.115),
        "line": (1.00, 0.64, 0.26, 0.96),
        "xray": (0.95, 0.28, 0.44, 0.18),
        "dim": (1.00, 0.46, 0.38, 0.55),
        "minor_delta": 0.032,
        "major_delta": 0.075,
        "hud_fg": (255, 210, 155),
        "hud_bg": (22, 10, 34, 210),
    },
    {
        "name": "VIRIDIS",
        "bg": (0.035, 0.105, 0.135),
        "fill": (0.045, 0.128, 0.162),
        "line": (0.58, 0.95, 0.58, 0.95),
        "xray": (0.22, 0.74, 0.74, 0.16),
        "dim": (0.45, 0.88, 0.72, 0.55),
        "minor_delta": 0.026,
        "major_delta": 0.068,
        "hud_fg": (195, 250, 210),
        "hud_bg": (10, 32, 40, 210),
    },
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
uniform float grid_major_cols;
uniform float grid_subdiv;
uniform float minor_delta;
uniform float major_delta;
out vec4 frag_color;

void main() {
    vec2 p = gl_FragCoord.xy;
    float major_step = resolution.x / grid_major_cols;
    float minor_step = major_step / grid_subdiv;
    vec2 minor_d = min(mod(p, minor_step), minor_step - mod(p, minor_step));
    vec2 major_d = min(mod(p, major_step), major_step - mod(p, major_step));
    float minor_line = 1.0 - step(0.65, min(minor_d.x, minor_d.y));
    float major_line = 1.0 - step(1.05, min(major_d.x, major_d.y));
    vec3 col = clamp(
        bg_color + vec3(minor_delta) * minor_line + vec3(major_delta) * major_line,
        0.0, 1.0
    );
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
flat out vec2 v_start;
noperspective out vec2 v_pos;

void main() {
    vec4 clip = mvp * vec4(in_pos, 1.0);
    clip.z -= depth_bias * clip.w;
    gl_Position = clip;
    vec2 ndc = clip.xy / max(clip.w, 0.0001);
    v_start = ndc;
    v_pos = ndc;
}
"""

LINE_FRAG = """
#version 330 core
uniform vec4 line_color;
uniform vec2 resolution;
uniform int dashed;
uniform float dash_period;
uniform float dash_len;
flat in vec2 v_start;
noperspective in vec2 v_pos;
out vec4 frag_color;

void main() {
    if (dashed == 1) {
        float px = length((v_pos - v_start) * resolution * 0.5);
        if (mod(px, dash_period) > dash_len) discard;
    }
    frag_color = line_color;
}
"""

HUD_VERT = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_uv;
}
"""

HUD_FRAG = """
#version 330 core
uniform sampler2D hud_tex;
in vec2 v_uv;
out vec4 frag_color;

void main() {
    frag_color = texture(hud_tex, v_uv);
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


def build_demo_mesh():
    """Built-in stepped mechanical flange so the viewer works with no CLI arguments."""
    profile = [
        (0.95, -0.95), (0.95, -0.62), (0.60, -0.62), (0.60, -0.18),
        (0.88, -0.18), (0.88,  0.18), (0.48,  0.18), (0.48,  0.66),
        (0.76,  0.66), (0.76,  0.95),
    ]
    sections = 36
    verts, ring_starts = [], []
    for r, y in profile:
        ring_starts.append(len(verts))
        for j in range(sections):
            phi = 2.0 * math.pi * j / sections
            verts.append([r * math.cos(phi), y, r * math.sin(phi)])

    bot_pole = len(verts)
    verts.append([0.0, profile[0][1], 0.0])
    top_pole = len(verts)
    verts.append([0.0, profile[-1][1], 0.0])

    faces = []
    r0 = ring_starts[0]
    for j in range(sections):
        nj = (j + 1) % sections
        faces.append([bot_pole, r0 + j, r0 + nj])
    for k in range(len(profile) - 1):
        ra, rb = ring_starts[k], ring_starts[k + 1]
        for j in range(sections):
            nj = (j + 1) % sections
            faces.append([ra + j, rb + j, rb + nj])
            faces.append([ra + j, rb + nj, ra + nj])
    rl = ring_starts[-1]
    for j in range(sections):
        nj = (j + 1) % sections
        faces.append([top_pole, rl + nj, rl + j])

    return trimesh.Trimesh(vertices=np.array(verts, dtype="f4"), faces=np.array(faces, dtype=np.int32), process=True)


def load_mesh(path):
    if path is None:
        mesh = build_demo_mesh()
        name = "DEMO_ROTOR.PROCEDURAL"
    else:
        if not os.path.isfile(path):
            print(f"Error: file not found: {path}")
            sys.exit(1)
        mesh = trimesh.load(path, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        name = os.path.basename(path).upper()

    mesh.merge_vertices()
    orig_extents = mesh.extents.astype("f4").copy()
    mesh.vertices -= mesh.bounding_box.centroid
    max_ext = float(np.max(mesh.extents))
    if max_ext > 0.0:
        mesh.vertices /= max_ext * 0.5
    return mesh, name, orig_extents


def build_dimension_lines(bounds):
    """Build 3D CAD-style offset dimension bars with extension lines and end ticks."""
    bmin, bmax = bounds[0].astype("f4"), bounds[1].astype("f4")
    off = 0.16
    tick = 0.055
    segs = []

    def add_bar(a, b, ext_dir, tick_dir):
        a, b = np.array(a, dtype="f4"), np.array(b, dtype="f4")
        ext_dir = np.array(ext_dir, dtype="f4")
        tick_dir = np.array(tick_dir, dtype="f4")
        pa, pb = a + ext_dir * off, b + ext_dir * off
        segs.extend([pa, pb])
        segs.extend([a + ext_dir * 0.04, pa + ext_dir * 0.04])
        segs.extend([b + ext_dir * 0.04, pb + ext_dir * 0.04])
        segs.extend([pa - tick_dir * tick, pa + tick_dir * tick])
        segs.extend([pb - tick_dir * tick, pb + tick_dir * tick])

    # Width (X) along bottom-front
    add_bar([bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]], [0, 0, 1], [0, 1, 0])
    # Height (Y) along right-front
    add_bar([bmax[0], bmin[1], bmax[2]], [bmax[0], bmax[1], bmax[2]], [1, 0, 0], [0, 0, 1])
    # Depth (Z) along bottom-right
    add_bar([bmax[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmax[2]], [1, 0, 0], [0, 1, 0])

    return np.ascontiguousarray(np.array(segs, dtype="f4"))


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


def render_hud_surface(width, height, font_b, font_s, theme, model_name, extents, edge_count, stage, angle, use_sil, use_xray, show_dims):
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    fg = theme["hud_fg"]
    bg = theme["hud_bg"]
    border = (*fg, 190)

    # Bottom-right CAD title block
    box_w, box_h = 370, 96
    rect = pygame.Rect(width - box_w - 24, height - box_h - 22, box_w, box_h)
    pygame.draw.rect(surf, bg, rect)
    pygame.draw.rect(surf, border, rect, 1)
    pygame.draw.line(surf, border, (rect.left, rect.top + 32), (rect.right, rect.top + 32), 1)
    pygame.draw.line(surf, border, (rect.left, rect.top + 64), (rect.right, rect.top + 64), 1)

    r1 = f"DWG : {model_name[:28]}"
    r2 = f"STAGE {stage}  |  {theme['name']}  |  {angle:.0f} deg"
    r3 = f"DIM : {extents[0]:.2f} x {extents[1]:.2f} x {extents[2]:.2f}   EDGES : {edge_count:,}"

    surf.blit(font_b.render(r1, True, fg), (rect.left + 12, rect.top + 8))
    surf.blit(font_s.render(r2, True, fg), (rect.left + 12, rect.top + 41))
    surf.blit(font_s.render(r3, True, fg), (rect.left + 12, rect.top + 73))

    # Compact bottom-left controls hint
    hint = f"[1/2/3] Stage  [T] Theme  [X] X-Ray:{'ON' if use_xray else 'OFF'}  [S] Sil:{'ON' if use_sil else 'OFF'}  [D] Dim:{'ON' if show_dims else 'OFF'}  [H] HUD"
    hs = font_s.render(hint, True, fg)
    h_rect = hs.get_rect(bottomleft=(24, height - 24)).inflate(16, 10)
    pygame.draw.rect(surf, bg, h_rect)
    pygame.draw.rect(surf, border, h_rect, 1)
    surf.blit(hs, (h_rect.left + 8, h_rect.top + 5))
    return surf


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    mesh, model_name, orig_extents = load_mesh(model_path)

    verts = mesh.vertices.astype("f4")
    tri_verts = np.ascontiguousarray(verts[mesh.faces].reshape(-1, 3), dtype="f4")
    raw_edge_verts = np.ascontiguousarray(verts[mesh.edges_unique].reshape(-1, 3), dtype="f4")
    dim_verts = build_dimension_lines(mesh.bounds)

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
    pygame.display.set_caption(f"3D Blueprint Engine — {model_name}")

    ctx = moderngl.create_context()
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    grid_prog = ctx.program(vertex_shader=GRID_VERT, fragment_shader=GRID_FRAG)
    mask_prog = ctx.program(vertex_shader=MASK_VERT, fragment_shader=MASK_FRAG)
    line_prog = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
    hud_prog = ctx.program(vertex_shader=HUD_VERT, fragment_shader=HUD_FRAG)

    quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
    grid_vbo = ctx.buffer(quad.tobytes())
    grid_vao = ctx.vertex_array(grid_prog, [(grid_vbo, "2f", "in_pos")])

    hud_quad = np.array([-1, -1, 0, 1, 1, -1, 1, 1, -1, 1, 0, 0, 1, 1, 1, 0], dtype="f4")
    hud_vbo = ctx.buffer(hud_quad.tobytes())
    hud_vao = ctx.vertex_array(hud_prog, [(hud_vbo, "2f 2f", "in_pos", "in_uv")])
    hud_tex = ctx.texture((WIDTH, HEIGHT), 4)
    hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

    tri_vbo = ctx.buffer(tri_verts.tobytes())
    tri_vao = ctx.vertex_array(mask_prog, [(tri_vbo, "3f", "in_pos")])

    dim_vbo = ctx.buffer(dim_verts.tobytes())
    dim_vao = ctx.vertex_array(line_prog, [(dim_vbo, "3f", "in_pos")])

    max_edges = max(len(mesh.edges_unique), len(adj_edges) + len(boundary), 1)
    line_vbo = ctx.buffer(reserve=max_edges * 2 * 3 * 4)
    line_vao = ctx.vertex_array(line_prog, [(line_vbo, "3f", "in_pos")])

    font_b = pygame.font.SysFont("consolas,dejavusansmono,monospace", 14, bold=True)
    font_s = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
    to_bytes = getattr(pygame.image, "tobytes", pygame.image.tostring)

    yaw, pitch, dist = 0.65, 0.32, 3.0
    stage = 3
    theme_idx = 0
    angle = 25.0
    use_sil = True
    use_occlusion = True
    use_xray = True
    use_grid = True
    use_bias = True
    show_dims = True
    show_hud = True
    auto_spin = False
    dragging = False
    edges_dirty = True
    hud_dirty = True
    num_line_verts = 0

    proj = perspective(40.0, WIDTH / HEIGHT, 0.1, 50.0)
    target = np.zeros(3, dtype="f4")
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
                edges_dirty = True
            elif event.type == pygame.MOUSEWHEEL:
                dist = max(0.8, min(12.0, dist * (0.9 if event.y > 0 else 1.1)))
                edges_dirty = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_1:
                    stage, use_occlusion, use_xray, use_grid = 1, False, False, False
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_2:
                    stage, use_occlusion, use_xray, use_grid = 2, False, False, False
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_3:
                    stage, use_occlusion, use_xray, use_grid = 3, True, True, True
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_LEFTBRACKET:
                    angle = max(0.0, angle - 3.0)
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_RIGHTBRACKET:
                    angle = min(90.0, angle + 3.0)
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_s:
                    use_sil = not use_sil
                    edges_dirty = hud_dirty = True
                elif event.key == pygame.K_o:
                    use_occlusion = not use_occlusion
                    hud_dirty = True
                elif event.key == pygame.K_x:
                    use_xray = not use_xray
                    hud_dirty = True
                elif event.key == pygame.K_g:
                    use_grid = not use_grid
                elif event.key == pygame.K_b:
                    use_bias = not use_bias
                elif event.key == pygame.K_t:
                    theme_idx = (theme_idx + 1) % len(THEMES)
                    hud_dirty = True
                elif event.key == pygame.K_d:
                    show_dims = not show_dims
                    hud_dirty = True
                elif event.key == pygame.K_h:
                    show_hud = not show_hud
                elif event.key == pygame.K_SPACE:
                    auto_spin = not auto_spin
                elif event.key == pygame.K_r:
                    yaw, pitch, dist = 0.65, 0.32, 3.0
                    edges_dirty = True

        if auto_spin:
            yaw += dt * 0.55
            edges_dirty = True

        eye = np.array(
            [
                dist * math.cos(pitch) * math.sin(yaw),
                dist * math.sin(pitch),
                dist * math.cos(pitch) * math.cos(yaw),
            ],
            dtype="f4",
        )

        if edges_dirty:
            if stage == 1:
                line_verts = raw_edge_verts
            else:
                line_verts = filter_edges(verts, adj_edges, n0, n1, dots, midpoints, boundary, angle, eye, use_sil)
            num_line_verts = len(line_verts)
            if num_line_verts > 0:
                line_vbo.write(line_verts.tobytes())
            edges_dirty = False
            hud_dirty = True

        theme = THEMES[theme_idx]
        if show_hud and hud_dirty:
            hud_surf = render_hud_surface(
                WIDTH, HEIGHT, font_b, font_s, theme, model_name, orig_extents,
                num_line_verts // 2, stage, angle, use_sil, use_xray, show_dims,
            )
            hud_tex.write(to_bytes(hud_surf, "RGBA"))
            hud_dirty = False

        mvp = proj @ look_at(eye, target)
        mvp_bytes = np.ascontiguousarray(mvp.T, dtype="f4").tobytes()

        ctx.depth_mask = True
        ctx.clear(*theme["bg"], 1.0, depth=1.0)

        # Pass 1: Procedural 24-column engineering drafting grid
        if use_grid:
            ctx.disable(moderngl.DEPTH_TEST)
            grid_prog["bg_color"].value = theme["bg"]
            grid_prog["resolution"].value = (float(WIDTH), float(HEIGHT))
            grid_prog["grid_major_cols"].value = GRID_MAJOR_COLS
            grid_prog["grid_subdiv"].value = GRID_SUBDIV
            grid_prog["minor_delta"].value = theme["minor_delta"]
            grid_prog["major_delta"].value = theme["major_delta"]
            grid_vao.render(moderngl.TRIANGLE_STRIP)

        # Pass 2: Solid depth-buffer occlusion mask
        if use_occlusion:
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.depth_func = "<"
            ctx.depth_mask = True
            mask_prog["mvp"].write(mvp_bytes)
            mask_prog["fill_color"].value = theme["fill"]
            tri_vao.render(moderngl.TRIANGLES)
        else:
            ctx.disable(moderngl.DEPTH_TEST)

        line_prog["mvp"].write(mvp_bytes)
        line_prog["resolution"].value = (float(WIDTH), float(HEIGHT))
        line_prog["dash_period"].value = DASH_LENGTH + DASH_GAP
        line_prog["dash_len"].value = DASH_LENGTH

        if num_line_verts > 0:
            # Pass 3: Semi-transparent dashed X-ray hidden lines
            if use_occlusion and use_xray:
                ctx.depth_func = ">"
                ctx.depth_mask = False
                line_prog["depth_bias"].value = 0.0
                line_prog["dashed"].value = 1
                line_prog["line_color"].value = theme["xray"]
                line_vao.render(moderngl.LINES, vertices=num_line_verts)

            # Pass 4: Crisp visible front lines with clip-space depth bias
            ctx.depth_func = "<="
            ctx.depth_mask = True
            line_prog["depth_bias"].value = 0.0004 if use_bias else 0.0
            line_prog["dashed"].value = 0
            line_prog["line_color"].value = theme["line"]
            line_vao.render(moderngl.LINES, vertices=num_line_verts)

        # Optional 3D bounding-box dimension brackets
        if show_dims and stage == 3:
            ctx.depth_func = "<="
            ctx.depth_mask = False
            line_prog["depth_bias"].value = 0.0
            line_prog["dashed"].value = 0
            line_prog["line_color"].value = theme["dim"]
            dim_vao.render(moderngl.LINES)

        # Optional CAD title block HUD
        if show_hud:
            ctx.disable(moderngl.DEPTH_TEST)
            hud_tex.use(0)
            hud_prog["hud_tex"].value = 0
            hud_vao.render(moderngl.TRIANGLE_STRIP)

        pygame.display.flip()


if __name__ == "__main__":
    main()
