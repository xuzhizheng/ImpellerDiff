"""Orthographic views of the Bibeau four-blade impeller."""

import numpy as np
from matplotlib.patches import Arc, Polygon


def draw_impeller(ax):
    ax.set(xlim=(-1.18, 1.25), ylim=(-1.27, 1.04), aspect="equal")
    ax.axis("off")
    # R048025: radius normalized to 1; blade pitch measured from the shaft direction.
    w = 2 / 3.5
    thick = 0.15 * w
    tilt = np.deg2rad(30)
    az, el = np.deg2rad([26, 21])
    right = np.array([-np.sin(az), np.cos(az), 0])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    eye = np.cross(right, up)

    def project(p):
        return np.asarray(p) @ np.column_stack((right, up)) + [-0.12, 0.22]

    def draw_face(points, color, edge="#39565f", lw=0.35):
        ax.add_patch(
            Polygon(
                project(points),
                closed=True,
                facecolor=color,
                edgecolor=edge,
                lw=lw,
                joinstyle="round",
            )
        )

    def blade(k):
        angle = k * np.pi / 2
        radial = np.array([np.cos(angle), np.sin(angle), 0])
        tangent = np.array([-np.sin(angle), np.cos(angle), 0])
        vert = np.array([0.0, 0.0, 1.0])
        wide = vert * np.cos(tilt) - tangent * np.sin(tilt)
        depth = vert * np.sin(tilt) + tangent * np.cos(tilt)

        def p(r, s, t):
            radial_start = np.sqrt(
                max(0, (w / 2) ** 2 - ((wide * s * w / 2 + depth * t * thick / 2) @ tangent) ** 2)
            )
            return radial * (r if r else radial_start) + wide * s * w / 2 + depth * t * thick / 2

        # Width and thickness axes are perpendicular; radial faces meet the shaft.
        faces = []
        for s in (-1, 1):
            if (s * wide) @ eye > 0:
                faces.append(
                    ([p(r, s, t) for r, t in [(0, -1), (1, -1), (1, 1), (0, 1)]], "#b6d1d7")
                )
            if (s * depth) @ eye > 0:
                faces.append(
                    (
                        [p(r, t, s) for r, t in [(0, -1), (1, -1), (1, 1), (0, 1)]],
                        "#69a4b1" if s == 1 else "#8bbac4",
                    )
                )
        if radial @ eye > 0:
            faces.append(([p(1, s, t) for s, t in [(-1, -1), (1, -1), (1, 1), (-1, 1)]], "#457c89"))
        for pts, col in faces:
            draw_face(pts, col)

    def shaft():
        ts = np.linspace(0, 2 * np.pi, 121)
        rad = w / 2
        rings = [
            np.column_stack((rad * np.cos(ts), rad * np.sin(ts), np.full(len(ts), z)))
            for z in [-w / 2, 0.71]
        ]
        for i in np.argsort(np.cos((ts[:-1] + ts[1:]) / 2 - az)):
            c = 0.76 + 0.10 * np.cos(ts[i] - az + 0.7)
            draw_face(
                [rings[0][i], rings[0][i + 1], rings[1][i + 1], rings[1][i]],
                (c * 0.88, c * 0.96, c),
                edge="none",
                lw=0,
            )
        draw_face(rings[1], "#d5e2e4")

    for k in [2, 3]:
        blade(k)
    shaft()
    for k in [1, 0]:
        blade(k)
    # Opposite tips of the y-axis pair; extension lines parallel in projection.
    tips = project([[0, -1, 0], [0, 1, 0]])
    end = tips + np.array([0, -0.60])
    for p, q in zip(tips, end):
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#607078", lw=0.4, ls=":")
    ax.annotate(
        "",
        end[1],
        end[0],
        arrowprops=dict(arrowstyle="<->", lw=0.65, shrinkA=0, shrinkB=0, mutation_scale=5),
    )
    mid = end.mean(0)
    ax.text(
        *mid,
        "D",
        fontsize=6,
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
    )
    # A blade-tip section, viewed along the radial direction; theta=0 is vertical.
    c = np.array([0.22, -0.94])
    v = np.array([0.5, 0.8660254])
    n = np.array([v[1], -v[0]])
    pts = np.array(
        [c + v * s * 0.32 + n * t * 0.048 for s, t in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    )
    ax.add_patch(Polygon(pts, closed=True, fc="#8bbac4", ec="#39565f", lw=0.45))
    base = c - v * 0.32
    ax.plot([base[0], base[0]], [base[1], base[1] + 0.67], ls="--", lw=0.45, color="#47555b")
    ax.add_patch(Arc(base, 0.66, 0.66, theta1=60, theta2=90, lw=0.65, color="#b75f27"))
    ax.text(base[0] + 0.05, base[1] + 0.42, "θ", fontsize=6, color="black")
    q = base + n * 0.16
    ax.annotate(
        "",
        q + v * 0.64,
        q,
        arrowprops=dict(arrowstyle="<->", lw=0.55, shrinkA=0, shrinkB=0, mutation_scale=4),
    )
    ax.text(*(c + n * 0.33), "W", fontsize=6, ha="center", va="center")
    ax.text(-1.14, -0.98, "Blade-tip\nsection", fontsize=5.5, va="center")
