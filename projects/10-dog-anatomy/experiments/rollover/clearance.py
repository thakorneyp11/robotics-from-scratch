"""Do two parts of the robot pass through each other? Luwu's MJCF cannot say: its collision
shapes touch the floor only. Turning self-collision on does not help either, because MuJoCo wraps
each mesh in its convex hull, and the hull of the body swallows the space the thighs move in.

So this tests the real surfaces: two meshes intersect when an edge of one crosses a triangle of
the other. Neighbouring parts (joined by a joint) are skipped, they overlap by design.
"""

from functools import cached_property

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import dog


def edges_cross_triangles(p: np.ndarray, q: np.ndarray, tri: np.ndarray, eps=1e-12) -> bool:
    """Does any segment p[i]-q[i] cross any triangle tri[j] (3 corners)? Moller-Trumbore."""
    if not len(p) or not len(tri):
        return False
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    for s in range(0, len(p), 256):
        o, d = p[s : s + 256, None], (q[s : s + 256] - p[s : s + 256])[:, None]
        h = np.cross(d, e2[None])
        det = np.einsum("ijk,jk->ij", h, e1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = 1.0 / det
            t0 = o - a[None]
            u = f * np.einsum("ijk,ijk->ij", t0, h)
            qv = np.cross(t0, e1[None])
            v = f * np.einsum("ijk,ijk->ij", np.broadcast_to(d, qv.shape), qv)
            t = f * np.einsum("ijk,jk->ij", qv, e2)
            hit = (abs(det) > eps) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
        if hit.any():
            return True
    return False


class Clearance:
    """The robot's surfaces, ready to test at any pose."""

    def __init__(self, model: mujoco.MjModel, slow: bool = False):
        self.model, self.slow = model, slow  # slow: plain numpy, to test the fast path against
        self.geoms = [g for g in range(model.ngeom) if model.geom(g).name.endswith("_collision")]
        self.surface = {g: self._surface(g) for g in self.geoms}
        self.box = {g: (v.min(0), v.max(0)) for g, (v, _, _) in self.surface.items()}

    def name(self, g: int) -> str:
        return self.model.geom(g).name.removesuffix("_collision")

    def _surface(self, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vertices, triangles, edges) in the geom's own frame."""
        m = self.model
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[k], m.mesh_vertnum[k]
            f0, nf = m.mesh_faceadr[k], m.mesh_facenum[k]
            verts, faces = m.mesh_vert[v0 : v0 + nv].astype(float), m.mesh_face[f0 : f0 + nf]
        else:  # a wheel: a 32-sided prism
            r, half = m.geom_size[g][:2]
            ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            ring = np.c_[r * np.cos(ang), r * np.sin(ang)]
            verts = np.r_[np.c_[ring, np.full(32, -half)], np.c_[ring, np.full(32, half)],
                          [[0, 0, -half], [0, 0, half]]]  # fmt: skip
            i, j = np.arange(32), (np.arange(32) + 1) % 32
            faces = np.r_[np.c_[i, j, i + 32], np.c_[j, j + 32, i + 32],
                          np.c_[i, j, np.full(32, 64)],
                          np.c_[i + 32, j + 32, np.full(32, 65)]]  # fmt: skip
        e = np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)
        return verts, np.asarray(faces), np.unique(e, axis=0)

    @cached_property
    def pairs(self) -> list[tuple[int, int]]:
        """Geom pairs that could meet: different bodies not joined by one joint."""
        m, out = self.model, []
        for i, a in enumerate(self.geoms):
            for b in self.geoms[i + 1 :]:
                ba, bb = m.geom_bodyid[a], m.geom_bodyid[b]
                if ba != bb and m.body_parentid[ba] != bb and m.body_parentid[bb] != ba:
                    out.append((a, b))
        return out

    def crossings(self, data: mujoco.MjData, first_only: bool = False) -> list[tuple[str, str]]:
        """Names of the part pairs whose surfaces cross at ``data``'s pose."""
        out = []
        for a, b in self.pairs:
            # hulls apart means surfaces apart; touching hulls prove nothing, so look closer
            if not self.slow and mujoco.mj_geomDistance(self.model, data, a, b, 0.001, None) > 0:
                continue
            if self._cross(data, a, b) or self._cross(data, b, a):
                out.append((self.name(a), self.name(b)))
                if first_only:
                    break
        return out

    def _cross(self, data, e, t) -> bool:
        """Does an edge of geom e cross the surface of geom t?"""
        verts, _, edges = self.surface[e]
        other, faces, _ = self.surface[t]
        rot_t, pos_t = data.geom_xmat[t].reshape(3, 3), data.geom_xpos[t]
        world = verts @ data.geom_xmat[e].reshape(3, 3).T + data.geom_xpos[e]
        local = (world - pos_t) @ rot_t  # e's vertices in t's frame, where t's box is tight
        lo, hi = self.box[t]
        # a vertex beyond one face of the box; an edge with both ends beyond the same face is out
        below, above = local < lo, local > hi
        i, j = edges[:, 0], edges[:, 1]
        keep = ~((below[i] & below[j]) | (above[i] & above[j])).any(1)
        i, j = i[keep], j[keep]
        if not len(i):
            return False
        if self.model.geom_type[t] == mujoco.mjtGeom.mjGEOM_MESH and not self.slow:
            # the same test through MuJoCo's ray tree: a hit closer than the edge is long
            ray = mujoco.mj_rayMesh
            return any(
                0 <= ray(self.model, data, t, p, v) <= 1
                for p, v in zip(world[i], world[j] - world[i], strict=True)
            )
        return edges_cross_triangles(local[i], local[j], other[faces])


def part_pairs_in_pose(pose: dict[str, float]) -> list[tuple[str, str]]:
    model = dog.load(floor=False)
    data = mujoco.MjData(model)
    dog.set_pose(model, data, pose)
    return Clearance(model).crossings(data)
