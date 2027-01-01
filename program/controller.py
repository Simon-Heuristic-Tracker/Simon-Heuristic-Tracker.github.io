"""Whole-body tracker for a floating-base humanoid. Fixed calculation on an encoder and IMU stream.

The same program serves every robot. A robot enters through its MuJoCo model and its table (robot.json):
motor limits, the 14 tracked bodies, the joints that are not driven. Everything else that the kernels
need is derived here from the model: which joints are legs, waist and arms, the sagittal joints and their
signs, the sole, the standing heights, the leg length and the mass.
"""

import ctypes as ct
import hashlib
import math
import operator
import os
import time
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from cbwbt import plant
from gtrack import contract

ROOT = Path(__file__).resolve().parent
LEG, WAIST_YAW, WAIST, ARM, PASSIVE = range(5)
# The X2, on which the gains were fitted: leg length, mass, height of the centre of mass at stance (m, kg, m).
X2_LEG, X2_MASS, X2_COM = .6752, 41.968, .6813
# Level 0 keeps every constant of the X2 program. Level 1 scales them with the robot's legs, mass and stance.
LEVEL = int(os.environ.get("CBWBT_LEVEL", "1"))


GAP = 15  # frames before and after over which a gap under the reference must last
REACH = 8  # frames before and after over which the correction of a kneeling posture is smoothed
SMOOTH = np.hanning(2 * REACH + 3)[1:-1] / np.hanning(2 * REACH + 3)[1:-1].sum()


def check(ok):
    if not ok:
        raise ValueError("Invalid model, packet or reference")


def dense(x):
    a = np.asarray(x, float, "C")
    return a if a.flags.aligned else a.copy()


def robot_struct(nj):
    class Robot(ct.Structure):
        _fields_ = [("legs", ct.c_int), ("brake_limited", ct.c_int), ("torso", ct.c_int), ("pelvis", ct.c_int),
                    ("ps", ct.c_int), ("ts", ct.c_int), ("foot", ct.c_int * 2), ("track", ct.c_int * 14),
                    ("motor", ct.c_int * nj), ("column", ct.c_int * nj), ("kind", ct.c_int * nj),
                    ("hip", ct.c_int * 2), ("knee", ct.c_int * 2), ("ankle", ct.c_int * 2), ("shoulder", ct.c_int * 2),
                    ("sole", ct.c_int), ("imu", ct.c_int), ("bias", ct.c_int * nj),
                    ("sign_hip", ct.c_double * 2), ("sign_knee", ct.c_double * 2), ("sign_ankle", ct.c_double * 2),
                    ("sign_shoulder", ct.c_double * 2),
                    ("effort", ct.c_double * nj), ("speed", ct.c_double * nj), ("taper", ct.c_double * nj),
                    ("x0", ct.c_double), ("x1", ct.c_double), ("hw", ct.c_double), ("depth", ct.c_double), ("cx", ct.c_double),
                    ("heel", ct.c_double), ("toe", ct.c_double), ("edge", ct.c_double),
                    ("len", ct.c_double), ("mass", ct.c_double), ("tau", ct.c_double), ("w2", ct.c_double), ("mh", ct.c_double),
                    ("width", ct.c_double), ("thigh", ct.c_double), ("hip_z", ct.c_double), ("chest_z", ct.c_double),
                    ("base_z", ct.c_double), ("hip_x", ct.c_double)]
    return Robot


def sole_rows(m, body):
    """The thin capsules under a foot, sorted from right to left: (y, radius, x of both ends, z of the axis)."""
    rows = []
    for g in range(m.body_geomadr[body], m.body_geomadr[body] + m.body_geomnum[body]):
        if m.geom_priority[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = np.zeros(9)
            mujoco.mju_quat2Mat(axis, m.geom_quat[g])
            ends = m.geom_pos[g][0] + np.array([-1, 1]) * m.geom_size[g, 1] * abs(axis[2])
            rows.append((m.geom_pos[g][1], m.geom_size[g, 0], ends[0], ends[1], m.geom_pos[g][2], g))
    return sorted(rows)


def describe(m, table=None, level=None):
    """Derive the kernels' description of the robot from its model and table."""
    table = plant.TABLE if table is None else table
    level = LEVEL if level is None else level
    nj = m.nv - 6
    check(m.nq == m.nv + 1 and m.nu == nj and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[0] == 1
          and (m.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE).all() and (m.actuator_trnid[:, 0] == np.arange(1, nj + 1)).all())
    r = robot_struct(nj)()
    track = [m.body(n).id for n in table["tracked"]]
    check(track[0] == 1)
    parent = m.body_parentid

    def chain(body):  # from a body up to the floating base
        out = [body]
        while out[-1] > 1:
            out.append(parent[out[-1]])
        return out

    def carrier(body):  # which end of the waist a limb hangs on: slot 0 or 7
        return next(7 if b == track[7] and track[7] != track[0] else 0 for b in chain(body) if b in (track[0], track[7]))

    ps, ts = carrier(track[1]), carrier(track[8])
    pelvis, torso = track[ps], track[ts]
    kind = np.full(nj, ARM)
    joints_of = lambda bodies: [j - 1 for j in range(1, m.njnt) if m.jnt_bodyid[j] in bodies]
    subtree = lambda root: {b for b in range(m.nbody) if root in chain(b)}
    below = lambda top, leaf: chain(leaf)[:chain(leaf).index(top)]  # bodies from the leaf up to the child of `top`
    sides = [joints_of(subtree(below(pelvis, track[3 + 3 * b])[-1])) for b in range(2)]
    for side in sides:
        kind[side] = LEG
    # Upright with every joint at zero: the legs are straight, so each joint's axis names its role.
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_kinematics(m, d)
    axis = d.xaxis[1:]
    waist = joints_of(below(pelvis, torso) if ps == 0 else below(torso, pelvis)) if ps != ts else []
    for j in waist:
        kind[j] = WAIST_YAW if abs(axis[j, 2]) > .7 else WAIST
    passive = [plant.JOINTS.index(n) for n in table["passive"]] if table is plant.TABLE else [
        [x["name"] for x in table["joints"]].index(n) for n in table["passive"]]
    kind[passive] = PASSIVE
    order = [j for side in sides for j in side] + waist + [j for j in range(nj) if kind[j] == ARM]
    check(len(order) + len(passive) == nj and len(sides[0]) == len(sides[1]))
    r.legs, r.brake_limited, r.torso, r.pelvis, r.ps, r.ts = len(sides[0]) * 2, int(table["motor"]["brake_limited"]), torso, pelvis, ps, ts
    r.foot[:], r.track[:] = [track[3], track[6]], track
    r.motor[:len(order)] = order
    r.column[:] = [order.index(j) if j in order else -1 for j in range(nj)]
    r.kind[:] = kind.tolist()
    for b, side in enumerate(sides):
        pitch = [j for j in side if abs(axis[j, 1]) > .7]
        roll = [j for j in side if abs(axis[j, 0]) > .7]
        check(len(pitch) >= 3)
        r.hip[b], r.knee[b], r.ankle[b] = pitch[:3]
        r.sign_hip[b], r.sign_knee[b], r.sign_ankle[b] = np.sign(axis[pitch[:3], 1])
        # Hip and ankle offsets share one mode along each axis, as their errors are hard to tell apart.
        r.bias[pitch[0]] = r.bias[pitch[2]] = 1 + 3 * b
        r.bias[pitch[1]] = 3 + 3 * b
        for j in [x for x in (roll[0], roll[-1]) if x < pitch[0] or x > pitch[1] or x == roll[0]] if roll else []:
            r.bias[j] = 2 + 3 * b
        arm = joints_of(subtree(below(torso, track[10 + 3 * b])[-1]))
        lift = [j for j in arm if abs(axis[j, 1]) > .7]
        r.shoulder[b] = lift[0] if lift else -1
        r.sign_shoulder[b] = np.sign(axis[lift[0], 1]) if lift else 1
    joints = table["joints"]
    r.effort[:], r.speed[:] = [j["effort"] for j in joints], [j["speed"] for j in joints]
    r.taper[:] = [j["stall"] / j["effort"] if "stall" in j else 10. for j in joints]
    r.imu = m.site(table["imus"][0]).id
    check(m.site_bodyid[r.imu] == 1)

    # The sole. Contact is sampled at the ends of the second row from each edge, the
    # rows that the planner's own floor leaves out; the outline is the outermost row.
    rows = sole_rows(m, track[3])
    check(len(rows) >= 2)
    inner = rows[1] if len(rows) >= 5 else rows[0]
    r.sole = rows[0][5]
    r.x0, r.x1, r.hw = inner[2], inner[3], abs(inner[0]) + inner[1]
    r.depth = max(row[1] - row[4] for row in rows)
    r.cx = r.x0 + .46 * (r.x1 - r.x0)
    r.heel, r.toe, r.edge = rows[0][2], rows[0][3], abs(rows[0][0]) + rows[0][1]

    # Stance: the table's default pose with the soles on the floor.
    d.qpos[:] = table["default_qpos"]
    d.qpos[:2] = 0
    d.qpos[3:7] = 1, 0, 0, 0
    mujoco.mj_kinematics(m, d)
    d.qpos[2] -= min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in range(m.ngeom) if m.geom_priority[g])
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    hips = .5 * (d.xpos[track[1]] + d.xpos[track[4]])
    r.hip_z, r.chest_z, r.base_z, r.hip_x = hips[2], d.xpos[torso, 2], d.qpos[2], hips[0]
    com, mass = d.subtree_com[1, 2], m.body_subtreemass[1]
    stance = .5 * abs(d.xpos[track[3], 1] - d.xpos[track[6], 1])
    # Leg segments between the hip, knee and ankle axes with the leg straight.
    d.qpos[7:] = 0
    mujoco.mj_kinematics(m, d)
    anchor = d.xanchor[1:]
    thigh, shank = (np.linalg.norm((anchor[a] - anchor[b])[[0, 2]]) for a, b in ((r.hip[0], r.knee[0]), (r.knee[0], r.ankle[0])))
    leg = thigh + shank + r.depth
    if level:
        r.len, r.mass = leg / X2_LEG, mass / X2_MASS
        # The X2's tuned 0.26 s, 9.81/0.67 s^-2 and 30 kg m, moved to this robot's pendulum.
        r.tau, r.w2, r.mh = .26 * np.sqrt(com / X2_COM), 9.81 / .67 * X2_COM / com, 30 * mass * com / (X2_MASS * X2_COM)
        r.width = .875 * stance
        r.thigh = np.arctan2(shank * np.sin(.67), thigh + shank * np.cos(.67)) / .67
    else:
        r.len, r.mass, r.tau, r.w2, r.mh, r.width, r.thigh = 1, 1, .26, 9.81 / .67, 30, .12, .47
    return r


def compiled(m, u):
    """Both kernels in one library, for this number of degrees of freedom and driven joints."""
    sources = [ROOT / n for n in ("plan.c", "estimator.c", "robot.h")]
    trial = os.environ.get("CBWBT_TRIAL", "").split()  # extra -D flags, for experiments during development only
    key = hashlib.sha256(b"".join(s.read_bytes() for s in sources) + " ".join(trial).encode()).hexdigest()[:16]
    library = ROOT / f"kernel.{mujoco.__version__}.{key}.{m.nv}.{u}.so"
    if not library.exists():
        package = Path(mujoco.__file__).parent
        temp = library.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", f"-DV={m.nv}", f"-DU={u}", *trial, "-shared", "-fPIC", "-I", package / "include",
                        *sources[:2], next(p for p in package.glob("libmujoco.*") if ".so" in p.name or p.suffix == ".dylib"), f"-Wl,-rpath,{package}", "-lm", "-o", temp], check=True)
        temp.replace(library)
    return ct.CDLL(str(library))


def measured_pelvis(a, ref_p, ref_q):
    """Position and full orientation of the measured pelvis from the global delta. Unlike a yaw angle, it is regular at any pitch."""
    u, v = a[25:28].tolist(), a[28:31].tolist()
    w = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    R, q, out = np.zeros(9), np.zeros(4), np.zeros(7)
    mujoco.mju_quat2Mat(R, ref_q)
    mujoco.mju_mat2Quat(q, (R.reshape(3, 3) @ np.array((u, v, w))).ravel())  # the rows are the columns of R^T R_ref
    heading = lambda q: math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))
    psi = heading(ref_q.tolist()) - math.atan2(a[7], a[8])
    c, s = math.cos(psi), math.sin(psi)
    out[:3] = ref_p[0] - c * a[5] + s * a[6], ref_p[1] - s * a[5] - c * a[6], ref_p[2] - a[0]
    out[3:] = q
    return out


def reference(p, m):
    n = len(p)
    fields = [dense(x) for x in (p.qpos, p.qvel, p.pos, p.quat, p.lin)]
    check(n and [x.shape for x in fields] == [(n, m.nq), (n, m.nv), (n, 14, 3), (n, 14, 4), (n, 14, 3)])
    check(all(np.isfinite(x).all() for x in fields))
    return fields


class Controller:
    """Validate a serial stream, estimate state and plan the next motor targets."""

    SENSORS = "stream"
    previous = None

    def __init__(self, model, robot=None):
        check(model.na == 0 and model.nsite and not mujoco.mj_isSparse(model) and not model.nflex and model.opt.timestep == .005)
        self.robot = describe(model) if robot is None else robot
        self.nj = model.nv - 6
        self.driven = np.array(self.robot.motor[:self.nj - sum(k == PASSIVE for k in self.robot.kind)])
        self.lib = compiled(model, len(self.driven))
        check(self.lib.robot_size() == ct.sizeof(self.robot))
        self.planner = Planner(model.__copy__(), self)
        self.nominal = model.__copy__()
        self.lib.kneel.argtypes, self.lib.kneel.restype = [ct.c_void_p] * 5, None
        self.lib.lower_feet.argtypes, self.lib.lower_feet.restype = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 4, None
        self.f = self.lib.f
        self.f.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 3 + [ct.c_void_p]
        self.lib.filter_size.restype = ct.c_size_t

    def reset(self, obs, preview):
        self.previous = None
        self.planner.faults = self.guards = 0
        self.planner.initial_len = len(preview)
        self.planner.reset()
        q, v, pos, quat, _ = reference(preview, self.nominal)
        self.model = self.nominal.__copy__()  # receives the calibration
        self.state = mujoco.MjData(self.model)
        self.filter = (ct.c_double * (self.lib.filter_size() // 8 + 1))()
        self.state.qpos[:], self.state.qvel[:] = q[0], v[0]  # the first guess
        self.state.ctrl[:] = self.state.qpos[7:]
        self.previous, self.step = bytearray(), -1
        self.seen, self.past, self.scratch = {}, [], mujoco.MjData(self.nominal)

    def settle(self, fields):
        """The preview with the feet of a kneeling robot on the floor (`kneel` and `lower_feet` in plan.c). Each frame is worked out once."""
        raw, vel, pos, quat, lin = fields
        seen, rows = self.seen, {}
        for q in raw:
            key = q.tobytes()
            if key not in rows:
                row = seen.get(key)
                if row is None:
                    row = np.zeros(4)
                    self.lib.kneel(self.nominal._address, self.scratch._address, ct.addressof(self.robot), q.ctypes.data, row.ctypes.data)
                rows[key] = row
        self.past = (self.past + [row for key, row in seen.items() if key not in rows])[-GAP:]
        self.seen = rows
        x = np.array(self.past + [rows[q.tobytes()] for q in raw])
        gap = np.pad(x[:, 3], GAP, constant_values=9.)
        x[:, 3] = np.maximum(np.lib.stride_tricks.sliding_window_view(gap, 2 * GAP + 1).min(-1), 0)
        if not (abs(x) > [0, 0, 0, 1e-3]).any():
            return fields
        x = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((REACH, REACH), (0, 0)), mode="edge"), 2 * REACH + 1, axis=0) @ SMOOTH
        x = dense(x[len(self.past):])
        x[abs(x) < 1e-3] = 0
        q, p, r = raw.copy(), pos.copy(), quat.copy()
        self.lib.lower_feet(self.nominal._address, self.scratch._address, ct.addressof(self.robot), len(q), *(a.ctypes.data for a in (q, p, r, x)))
        if len(q) > 1:
            rate = lambda a: np.gradient(a, .02, axis=0)
            vel, lin = vel.copy(), lin + rate(p - pos)
            vel[:, :3] += rate(q[:, :3] - raw[:, :3])
            vel[:, 6:] += rate(q[:, 7:] - raw[:, 7:])
        return [dense(a) for a in (q, vel, p, r, lin)]

    def act(self, obs, preview):
        start = time.thread_time()
        fields = reference(preview, self.nominal)
        origin, fields = fields[0][0], self.settle(fields)
        sent = dense(obs.issued)
        samples = obs.gyro, obs.accel, obs.quat, obs.joint_pos, obs.joint_vel
        k, n, step, nj = len(obs.gyro), len(sent), operator.index(obs.step), self.nj
        check(self.previous is not None and self.step < step < 2**26)
        # Exact append-only history. One row of doubles per successful call.
        history = self.previous
        check(sent.shape == (n, nj) and len(history) == 8 * nj * max(n - 1, 0)
              and history.startswith(sent[:-1]))
        check((step, n, k) == (0, 0, 1) if self.step < 0 else n and k == 4 * (step - self.step))
        check(samples[0].shape == samples[1].shape == (k, 3) and samples[2].shape == (k, 4)
              and samples[3].shape == samples[4].shape == (k, nj))
        rows = dense(np.concatenate(samples, axis=1))
        if not n:
            rows[:, 3:6] = 0
        check(np.isfinite(rows).all() and np.isfinite(sent[-1:]).all())
        # A native failure requires a reset. Preflight errors can be retried.
        self.previous, self.step = None, step
        history.extend(sent[-1:])
        base = measured_pelvis(np.asarray(obs.anchor, float), origin[:3], origin[3:7])
        check(np.isfinite(base).all())
        lag = self.f(self.model._address, self.state._address, ct.addressof(self.robot), self.filter, rows.ctypes.data,
                     sent.ctypes.data, step * 4, k, n, base.ctypes.data)
        check(0 <= lag <= 122 and lag % 16 <= 10 and not self.state.warning.number.any())
        d = self.state
        check(abs(d.qpos).max() <= 1e5 and abs(d.qpos[7:]).max() <= 10 and abs(d.qvel).max() <= 1000
              and abs(d.ctrl).max() <= 100 and abs(d.qpos[3:7] @ d.qpos[3:7] - 1) <= .002)
        result = self.planner.act(self, sent, fields, lag, start)
        self.previous = history
        return result


class Planner:
    """Run one single-threaded planning sweep for each observed state."""

    def __init__(self, m, owner):
        lib = owner.lib
        self.run = lib.run
        self.run.argtypes = [ct.c_void_p] * 12 + [ct.c_int] * 4 + [ct.c_double]
        lib.work_size.restype = ct.c_size_t
        self.nominal, self.robot, self.driven = m, owner.robot, owner.driven
        self.d = mujoco.MjData(m)
        self.work = np.zeros(lib.work_size() + 31, np.uint8)
        self.work = self.work[-self.work.ctypes.data % 32:]
        self.out = np.zeros(m.nv - 6)

    def reset(self):
        self.m = self.nominal.__copy__()
        # Keep self-collisions and reduce redundant sole contacts on the private floor.
        m = self.m
        m.geom_conaffinity[m.geom_conaffinity == 1] = 3
        m.geom_contype[0], m.geom_conaffinity[0] = 2, 0
        for foot in self.robot.foot:
            rows = sole_rows(m, foot)
            if len(rows) < 5:
                continue
            for row in (rows[1], rows[-2]):
                m.geom_conaffinity[row[5]] = 1
            # Lost parallel rows increase compliance. Preserve the total
            # stiffness by increasing the impedance of the retained rows.
            for row in rows[:1] + rows[2:-2] + rows[-1:]:
                a = m.geom_solimp[row[5], :2]
                a[:] = a / (a + (1 - a) * (len(rows) - 2) / len(rows))
        self.d, self.scratch = mujoco.MjData(self.m), mujoco.MjData(self.m)
        self.work.fill(0)
        self.out.fill(0)
        mujoco.mj_resetData(self.m, self.d)

    def act(self, estimator, sent, fields, lag, start):
        state, d = estimator.state, self.d
        model = estimator.model
        d.qpos[:], d.qvel[:], d.ctrl[:] = state.qpos, state.qvel, state.ctrl
        d.qacc_warmstart.fill(0)
        self.m.body_ipos[:] = model.body_ipos
        self.m.body_mass[:], self.m.body_inertia[:], self.m.body_subtreemass[:] = model.body_mass, model.body_inertia, model.body_subtreemass  # with the load in the palms
        self.m.geom_friction[:] = model.geom_friction
        self.m.dof_frictionloss[:] = model.dof_frictionloss
        # The drives as the filter knows them; the planner has already scaled its own by the reserve that it keeps.
        reserve = self.m.actuator_forcerange[self.driven[0], 1] / self.robot.effort[self.driven[0]]
        self.m.actuator_gainprm[:, 0] = model.actuator_gainprm[:, 0] * reserve
        self.m.actuator_biasprm[:, 1:3] = model.actuator_biasprm[:, 1:3] * reserve
        q, v, p, r, l = fields
        for again in range(2):  # a plan that breaks down is made once more without its warm start
            phase = self.run(
                self.m._address,
                d._address,
                self.scratch._address,
                ct.addressof(self.robot),
                self.work.ctypes.data, self.out.ctypes.data, sent.ctypes.data,
                q.ctypes.data, v.ctypes.data, p.ctypes.data, r.ctypes.data, l.ctypes.data,
                lag,
                len(sent),
                min(len(fields[0]), 51),
                self.initial_len,
                start,
            )
            if phase != -89 or d.warning.number.any():
                break
            d.qpos[:], d.qvel[:], d.ctrl[:] = state.qpos, state.qvel, state.ctrl
            d.qacc_warmstart.fill(0)
            start = time.thread_time()
        if phase == -90 and not d.warning.number.any():
            estimator.guards += 1
            if not len(sent):
                self.out[self.driven] = state.qpos[7:][self.driven]
            phase = -1
        if phase < -88 or d.warning.number.any() or not abs(self.out).max() <= 100:
            # With no reliable interval, neutralize the spring at the
            # estimated position. Retain passive drive damping for one call.
            self.reset()
            self.faults += 1
            self.out[self.driven] = state.qpos[7:][self.driven]
        return self.out.copy()
