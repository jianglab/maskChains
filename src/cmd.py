from chimerax.core.commands import CmdDesc, StringArg
from chimerax.atomic import AtomicStructureArg
from chimerax.map import MapArg

desc = CmdDesc(
    required=[("map", MapArg)],
    keyword=[("model", AtomicStructureArg),
             ("chainIds", StringArg)],
    required_arguments=["model", "chainIds"],
    synopsis='Mask density map based on closest chains. Example: maskChains #2 model #1 chainIds E,F'
)

_C8_IJK = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
           (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
_C8_KJI = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
           (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))


def _max_workers() -> int:
    import os
    import psutil

    cpu = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or os.cpu_count() or 1
    return max(1, min(32, int(cpu)))


def _pick_workers(n_points: int, max_workers: int) -> int:
    if n_points < 4096:
        return 1
    return min(max_workers, max(1, n_points // 2048))


def _build_subboxes(coords, max_boxes: int = 16):
    import numpy as np

    boxes = [coords]
    while len(boxes) < max_boxes:
        new_boxes = []
        changed = False
        for pts in boxes:
            if len(pts) <= 4 or len(boxes) + len(new_boxes) >= max_boxes:
                new_boxes.append(pts)
                continue
            ext = pts.max(axis=0) - pts.min(axis=0)
            axis = int(np.argmax(ext))
            if ext[axis] <= 0.0:
                new_boxes.append(pts)
                continue
            mid = len(pts) // 2
            part = np.argpartition(pts[:, axis], mid)
            new_boxes.append(pts[part[:mid]])
            new_boxes.append(pts[part[mid:]])
            changed = True
        boxes = new_boxes
        if not changed:
            break
    bmin = np.array([b.min(axis=0) for b in boxes], dtype=np.float64)
    bmax = np.array([b.max(axis=0) for b in boxes], dtype=np.float64)
    return bmin, bmax


def _multi_bbox_dominates(v0, v1, witness, bmin, bmax):
    """Return True for boxes [v0, v1] where witness is strictly closer than all b in union(bmin, bmax)."""
    import numpy as np

    m = len(v0)
    out = np.ones(m, dtype=bool)
    alive = np.arange(m, dtype=np.intp)
    w0_sq = (v0 - witness) ** 2
    w1_sq = (v1 - witness) ** 2
    eps = 1e-11 * (1.0 + w0_sq.sum(axis=1) + w1_sq.sum(axis=1))

    for k in range(len(bmin)):
        if len(alive) == 0:
            break
        v0a = v0[alive]
        v1a = v1[alive]
        bm = bmin[k]
        bx = bmax[k]
        d0 = np.maximum(0.0, np.maximum(bm - v0a, v0a - bx))
        m0 = d0 * d0 - w0_sq[alive]
        d1 = np.maximum(0.0, np.maximum(bm - v1a, v1a - bx))
        m1 = d1 * d1 - w1_sq[alive]
        ok = np.minimum(m0, m1).sum(axis=1) > eps[alive]
        if not np.all(ok):
            out[alive[~ok]] = False
            alive = alive[ok]
    return out


def _build_nonzero_pyramid(data, b0: int, min_b: int = 4):
    """Build conservative block-nonzero pyramid from min_b up to b0 if map has >=10% exact zeros."""
    import numpy as np

    sample = data[::8, ::8, ::8]
    if sample.size == 0 or np.count_nonzero(sample) > 0.90 * sample.size:
        return None
    if not data.flags.c_contiguous:
        return None

    nz, ny, nx = data.shape
    b = min_b
    fk, fj, fi = (nz // b) * b, (ny // b) * b, (nx // b) * b
    if fk == 0 or fj == 0 or fi == 0:
        return None

    r1 = data[:fk, :fj, :fi].reshape(fk, fj, nx // b, b).any(axis=3)
    r2 = r1.reshape(fk, ny // b, b, nx // b).any(axis=2)
    r3 = r2.reshape(nz // b, b, ny // b, nx // b).any(axis=1)

    nbk = (nz + b - 1) // b
    nbj = (ny + b - 1) // b
    nbi = (nx + b - 1) // b
    if fk == nz and fj == ny and fi == nx:
        cur = r3
    else:
        cur = np.ones((nbk, nbj, nbi), dtype=bool)
        cur[:nz // b, :ny // b, :nx // b] = r3

    pyr = {b: cur}
    while b < b0:
        b *= 2
        ck, cj, ci = cur.shape
        nk, nj, ni = (ck + 1) // 2, (cj + 1) // 2, (ci + 1) // 2
        fk2, fj2, fi2 = (ck // 2) * 2, (cj // 2) * 2, (ci // 2) * 2
        if fk2 == ck and fj2 == cj and fi2 == ci:
            nxt = cur.reshape(ck // 2, 2, cj // 2, 2, ci // 2, 2).any(axis=(1, 3, 5))
        else:
            nxt = np.ones((nk, nj, ni), dtype=bool)
            if fk2 > 0 and fj2 > 0 and fi2 > 0:
                nxt[:ck // 2, :cj // 2, :ci // 2] = (
                    cur[:fk2, :fj2, :fi2].reshape(ck // 2, 2, cj // 2, 2, ci // 2, 2).any(axis=(1, 3, 5))
                )
        cur = nxt
        pyr[b] = cur
    return pyr


def _mask_volume_data(data, tf_matrix, target_coords, other_coords, max_workers=None, skip_zero: bool = True):
    import numpy as np
    from scipy.spatial import KDTree

    if data.size == 0:
        return data.copy()
    if len(target_coords) == 0:
        return data * np.bool_(False)
    if len(other_coords) == 0:
        return data * np.bool_(True)

    if max_workers is None:
        max_workers = _max_workers()

    a_mat = tf_matrix[:, :3]
    t_vec = tf_matrix[:, 3]
    step = np.linalg.norm(a_mat, axis=0)
    is_orthogonal = bool(np.all(step > 0.0))
    if is_orthogonal:
        q_mat = a_mat / step
        is_orthogonal = bool(np.allclose(q_mat.T @ q_mat, np.eye(3), atol=1e-6))

    if is_orthogonal:
        target_local = (target_coords - t_vec) @ q_mat
        other_local = (other_coords - t_vec) @ q_mat
    else:
        target_local = np.asarray(target_coords, dtype=np.float64)
        other_local = np.asarray(other_coords, dtype=np.float64)

    all_coords = np.vstack((target_local, other_local))
    is_target = np.zeros(len(all_coords), dtype=bool)
    is_target[:len(target_local)] = True

    tree_all = KDTree(all_coords)
    nz, ny, nx = data.shape

    def ijk_to_points(vi, vj, vk):
        pts = np.empty((len(vi), 3), dtype=np.float64)
        if is_orthogonal:
            pts[:, 0] = vi * step[0]
            pts[:, 1] = vj * step[1]
            pts[:, 2] = vk * step[2]
            return pts
        pts[:, 0] = vi
        pts[:, 1] = vj
        pts[:, 2] = vk
        return pts @ a_mat.T + t_vec

    # Small volumes: single direct KDTree query without octree overhead
    if data.size <= 32768 or max(nz, ny, nx) < 4:
        kk, jj, ii = np.indices(data.shape)
        pts = ijk_to_points(ii.ravel(), jj.ravel(), kk.ravel())
        _, idx = tree_all.query(pts, workers=_pick_workers(len(pts), max_workers))
        return data * is_target[idx].reshape(data.shape)

    tree_t = KDTree(target_local)
    tree_o = KDTree(other_local)
    t_bmin, t_bmax = _build_subboxes(target_local, max_boxes=16)
    o_bmin, o_bmax = _build_subboxes(other_local, max_boxes=16)

    b0 = 2
    max_dim = max(nz, ny, nx)
    while b0 * 2 <= 32 and b0 * 2 <= max_dim:
        b0 *= 2

    nonzero_pyr = _build_nonzero_pyramid(data, b0, min_b=4) if (skip_zero and b0 >= 4) else None

    mask = np.zeros(data.shape, dtype=bool)
    if nonzero_pyr is not None:
        active = nonzero_pyr[b0].copy()
    else:
        active = np.ones(((nz + b0 - 1) // b0, (ny + b0 - 1) // b0, (nx + b0 - 1) // b0), dtype=bool)

    bk0, bj0, bi0 = active.shape
    v_idx = np.full((bk0 + 1, bj0 + 1, bi0 + 1), -1, dtype=np.int32)
    v_dist = np.empty((bk0 + 1, bj0 + 1, bi0 + 1), dtype=np.float32) if b0 >= 4 else None
    c8_ijk_arr = np.array(_C8_IJK, dtype=np.int64) if not is_orthogonal else None

    b = b0
    while b >= 2 and np.any(active):
        bk, bj, bi = active.shape
        need = np.zeros((bk + 1, bj + 1, bi + 1), dtype=bool)
        need[:-1, :-1, :-1] |= active
        need[:-1, :-1, 1:] |= active
        need[:-1, 1:, :-1] |= active
        need[:-1, 1:, 1:] |= active
        need[1:, :-1, :-1] |= active
        need[1:, :-1, 1:] |= active
        need[1:, 1:, :-1] |= active
        need[1:, 1:, 1:] |= active
        need &= (v_idx < 0)

        nk_idx, nj_idx, ni_idx = np.nonzero(need)
        if len(nk_idx) > 0:
            vk = np.minimum(nk_idx * b, nz - 1)
            vj = np.minimum(nj_idx * b, ny - 1)
            vi = np.minimum(ni_idx * b, nx - 1)
            pts = ijk_to_points(vi, vj, vk)
            d_q, i_q = tree_all.query(pts, workers=_pick_workers(len(pts), max_workers))
            v_idx[nk_idx, nj_idx, ni_idx] = i_q
            if v_dist is not None:
                v_dist[nk_idx, nj_idx, ni_idx] = d_q

        ak, aj, ai = np.nonzero(active)
        n_act = len(ak)
        c_idx = np.empty((n_act, 8), dtype=np.int32)
        for c, (dk, dj, di) in enumerate(_C8_KJI):
            c_idx[:, c] = v_idx[ak + dk, aj + dj, ai + di]
        c_cls = is_target[c_idx]

        # Test 1: Exact Voronoi cell convexity across all 8 shared vertices
        same_atom = np.all(c_idx == c_idx[:, :1], axis=1)
        resolved = same_atom.copy()
        fill_true = same_atom & c_cls[:, 0]

        k0 = ak * b
        j0 = aj * b
        i0 = ai * b
        k1_vox = np.minimum((ak + 1) * b, nz) - 1
        j1_vox = np.minimum((aj + 1) * b, ny) - 1
        i1_vox = np.minimum((ai + 1) * b, nx) - 1

        # Tests 3 & 2 at coarse levels (B >= 4)
        if b >= 4:
            c_dist = np.empty((n_act, 8), dtype=np.float32)
            for c, (dk, dj, di) in enumerate(_C8_KJI):
                c_dist[:, c] = v_dist[ak + dk, aj + dj, ai + di]

            for want_true, bmin, bmax, opp_tree in (
                (False, t_bmin, t_bmax, tree_t),
                (True, o_bmin, o_bmax, tree_o),
            ):
                cand = (~resolved) & (np.all(c_cls, axis=1) if want_true else np.all(~c_cls, axis=1))
                idx_b = np.flatnonzero(cand)
                if len(idx_b) == 0:
                    continue

                best_c = np.argmin(c_dist[idx_b], axis=1)
                witness = all_coords[c_idx[idx_b, best_c]]

                if is_orthogonal:
                    v0 = np.column_stack((i0[idx_b] * step[0], j0[idx_b] * step[1], k0[idx_b] * step[2]))
                    v1 = np.column_stack((i1_vox[idx_b] * step[0], j1_vox[idx_b] * step[1], k1_vox[idx_b] * step[2]))
                    centers = 0.5 * (v0 + v1)
                    radius = 0.5 * np.linalg.norm(v1 - v0, axis=1)
                    max_d_w = np.linalg.norm(np.maximum(np.abs(v0 - witness), np.abs(v1 - witness)), axis=1)
                else:
                    ci = np.where(c8_ijk_arr[None, :, 0] == 0, i0[idx_b, None], i1_vox[idx_b, None])
                    cj = np.where(c8_ijk_arr[None, :, 1] == 0, j0[idx_b, None], j1_vox[idx_b, None])
                    ck = np.where(c8_ijk_arr[None, :, 2] == 0, k0[idx_b, None], k1_vox[idx_b, None])
                    c_xyz = np.stack((ci, cj, ck), axis=-1) @ a_mat.T + t_vec
                    v0 = c_xyz.min(axis=1)
                    v1 = c_xyz.max(axis=1)
                    centers = 0.5 * (c_xyz[:, 0] + c_xyz[:, 7])
                    radius = np.linalg.norm(c_xyz - centers[:, None, :], axis=2).max(axis=1)
                    max_d_w = np.linalg.norm(c_xyz - witness[:, None, :], axis=2).max(axis=1)

                dom = _multi_bbox_dominates(v0, v1, witness, bmin, bmax)
                if np.any(dom):
                    win = idx_b[dom]
                    resolved[win] = True
                    if want_true:
                        fill_true[win] = True

                rem_mask = ~dom
                if np.any(rem_mask):
                    rem_idx = idx_b[rem_mask]
                    rem_centers = centers[rem_mask]
                    d_opp_c, _ = opp_tree.query(rem_centers, workers=_pick_workers(len(rem_centers), max_workers))
                    ok = (d_opp_c - radius[rem_mask]) > max_d_w[rem_mask] * (1.0 + 1e-12) + 1e-9
                    if np.any(ok):
                        win2 = rem_idx[ok]
                        resolved[win2] = True
                        if want_true:
                            fill_true[win2] = True

        if np.any(fill_true):
            ft = np.flatnonzero(fill_true)
            if b == 2:
                fk0, fj0, fi0 = k0[ft], j0[ft], i0[ft]
                fk1, fj1, fi1 = k1_vox[ft], j1_vox[ft], i1_vox[ft]
                for dk in (0, 1):
                    kk_ = fk0 if dk == 0 else fk1
                    for dj in (0, 1):
                        jj_ = fj0 if dj == 0 else fj1
                        for di in (0, 1):
                            ii_ = fi0 if di == 0 else fi1
                            mask[kk_, jj_, ii_] = True
            else:
                for idx_b in ft:
                    mask[k0[idx_b]:k1_vox[idx_b] + 1, j0[idx_b]:j1_vox[idx_b] + 1, i0[idx_b]:i1_vox[idx_b] + 1] = True

        amb = ~resolved
        if not np.any(amb):
            break

        if b == 2:
            ak_a = k0[amb]
            aj_a = j0[amb]
            ai_a = i0[amb]
            mask[ak_a, aj_a, ai_a] = c_cls[amb, 0]

            offs = np.array(_C8_KJI[1:], dtype=np.int64)
            fk = (ak_a[:, None] + offs[None, :, 0]).ravel()
            fj = (aj_a[:, None] + offs[None, :, 1]).ravel()
            fi = (ai_a[:, None] + offs[None, :, 2]).ravel()
            if (nz & 1) or (ny & 1) or (nx & 1):
                valid = (fk < nz) & (fj < ny) & (fi < nx)
                fk, fj, fi = fk[valid], fj[valid], fi[valid]
            if nonzero_pyr is not None:
                nz_vox = data[fk, fj, fi] != 0
                fk, fj, fi = fk[nz_vox], fj[nz_vox], fi[nz_vox]
            if len(fk) > 0:
                pts = ijk_to_points(fi, fj, fk)
                _, idx_f = tree_all.query(pts, workers=_pick_workers(len(pts), max_workers))
                mask[fk, fj, fi] = is_target[idx_f]
            break

        b_next = b // 2
        nbk2 = (nz + b_next - 1) // b_next
        nbj2 = (ny + b_next - 1) // b_next
        nbi2 = (nx + b_next - 1) // b_next
        new_active = np.zeros((nbk2, nbj2, nbi2), dtype=bool)
        ak_a, aj_a, ai_a = ak[amb], aj[amb], ai[amb]
        for dk in (0, 1):
            kk_ = ak_a * 2 + dk
            vk_ = kk_ < nbk2
            for dj in (0, 1):
                jj_ = aj_a * 2 + dj
                vj_ = vk_ & (jj_ < nbj2)
                for di in (0, 1):
                    ii_ = ai_a * 2 + di
                    v_ = vj_ & (ii_ < nbi2)
                    new_active[kk_[v_], jj_[v_], ii_[v_]] = True
        if nonzero_pyr is not None and b_next >= 4:
            new_active &= nonzero_pyr[b_next]

        new_v_idx = np.full((nbk2 + 1, nbj2 + 1, nbi2 + 1), -1, dtype=np.int32)
        sk = min(v_idx.shape[0], (nbk2 // 2) + 1)
        sj = min(v_idx.shape[1], (nbj2 // 2) + 1)
        si = min(v_idx.shape[2], (nbi2 // 2) + 1)
        new_v_idx[0:2 * sk:2, 0:2 * sj:2, 0:2 * si:2] = v_idx[:sk, :sj, :si]
        if b_next >= 4:
            new_v_dist = np.empty((nbk2 + 1, nbj2 + 1, nbi2 + 1), dtype=np.float32)
            new_v_dist[0:2 * sk:2, 0:2 * sj:2, 0:2 * si:2] = v_dist[:sk, :sj, :si]
        else:
            new_v_dist = None
        v_idx, v_dist, active, b = new_v_idx, new_v_dist, new_active, b_next

    return data * mask


def maskChains(session, map, model, chainIds):
    target_chains = chainIds.split(',')
    target_set = set(target_chains)

    chains = {}
    for _, chain_id, atoms in model.atoms.by_chain:
        chains[chain_id] = atoms.scene_coords

    if len(chains) < 3 * len(target_chains):
        session.logger.warning(f"\tWARNING: the maskChains command assumes that there are additional chains surrounding the specified chains. However, you have specified {len(target_chains)} out of {len(chains)} chains in the model. If you are working on an amyloid structure, make sure that there are at least one additional layer of chains below and above the layer of the specified chains?")

    new_model = model.copy()
    new_model.name = f"{model.name} Chain {chainIds}"
    new_model.display = True
    for chain in new_model.chains:
        if chain.chain_id in target_chains:
            chain.display = True
        else:
            chain.display = False
    session.models.add([new_model])
    model.display = False

    import numpy as np
    data = map.data.matrix()
    target_list = [coords for cid, coords in chains.items() if cid in target_set]
    other_list = [coords for cid, coords in chains.items() if cid not in target_set]
    target_coords = (
        np.vstack(target_list).astype(np.float64, copy=False)
        if target_list else np.empty((0, 3), dtype=np.float64)
    )
    other_coords = (
        np.vstack(other_list).astype(np.float64, copy=False)
        if other_list else np.empty((0, 3), dtype=np.float64)
    )
    tf = map.position * map.data.ijk_to_xyz_transform
    tf_matrix = np.asarray(tf.matrix, dtype=np.float64)
    masked_data = _mask_volume_data(data, tf_matrix, target_coords, other_coords)

    from chimerax.map import Volume
    from chimerax.map_data import ArrayGridData
    data = ArrayGridData(masked_data, origin=map.data.origin, step=map.data.step,
                         cell_angles=map.data.cell_angles, rotation=map.data.rotation)
    masked_map = Volume(session, data, region=None, rendering_options=map.rendering_options)
    masked_map.name = map.name + " masked"
    session.models.add([masked_map])
    map.display = False

    session.logger.info(f"Created masked map: {masked_map.name}")

    return new_model, masked_map
