"""The ground as it is made (tiles/made/ground), for what stands or runs on it. Apart from the scripts that use
it, as source/make.py makes a layer again when a module it imports changes."""
import math, struct

import numpy as np
import shapely
from scipy.spatial import cKDTree

ORIGIN = (2600000, 1200000)   # as the city's tiles (build/build.mjs)


class Ground:
    """Heights of the city's ground (tiles/made/ground/E-N.bin) at points in LV95."""

    def __init__(self, folder):
        self.squares, self.walls = {}, []   # of the walls those that only the scan shows (tiles/walls.json), as areas
        for f in sorted(folder.glob('*.bin')):
            e, n = map(int, f.stem.split('-'))
            data = f.read_bytes()
            assert data[:4] == b'CGND' and struct.unpack_from('<I', data, 4)[0] == 2, f
            nc, nt = struct.unpack_from('<II', data, 8)
            corners = np.frombuffer(data, '<i4', nc * 3, 16).reshape(-1, 3) / 1000.0
            tris = np.frombuffer(data, '<u4', nt * 3, 16 + nc * 12).reshape(-1, 3)
            self.squares[e, n] = (corners, tris, None)
            self.walls += shapely.get_parts(shapely.from_wkb(data[16 + 12 * (nc + nt) + 2 * nt:])).tolist()

    def inside(self, e, n):
        return (math.floor(e / 1000), math.floor(n / 1000)) in self.squares

    def heights(self, pts):
        """The ground's height at each (e, n), NaN outside the squares."""
        out = np.full(len(pts), np.nan)
        if not len(pts):
            return out
        cell = np.floor(pts / 1000).astype(int)
        for key in {tuple(c) for c in cell}:
            if key not in self.squares:
                continue
            corners, tris, flat = self.squares[key]
            if flat is None:
                # without the upright faces of kerbs and walls, which hold no point in plan
                (ae, an), (be, bn), (ce, cn) = corners[tris, :2].transpose(1, 2, 0)
                seen = tris[np.abs((be - ae) * (cn - an) - (ce - ae) * (bn - an)) > 1e-9]
                flat = seen, cKDTree(corners[seen, :2].mean(1))
                self.squares[key] = (corners, tris, flat)
            tris, tree = flat
            pick = np.where((cell[:, 0] == key[0]) & (cell[:, 1] == key[1]))[0]
            local = pts[pick] - np.array(key) * 1000
            _, near = tree.query(local, k=24)
            a, b, c = (corners[tris[near][..., k]] for k in range(3))
            # barycentric weights in plan; a point inside has all three at least 0
            v0, v1, v2 = b[..., :2] - a[..., :2], c[..., :2] - a[..., :2], local[:, None, :] - a[..., :2]
            den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
            w1 = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den
            w2 = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
            w0 = 1 - w1 - w2
            hit = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            z = w0 * a[..., 2] + w1 * b[..., 2] + w2 * c[..., 2]
            # on an edge with two heights (a kerb, a wall's step) more than one holds the point: the highest
            z = np.where(hit, z, -np.inf).max(1)
            nearest = corners[tris[near[:, 0], 0], 2]
            out[pick] = np.where(np.isfinite(z), z, nearest)
        return out
