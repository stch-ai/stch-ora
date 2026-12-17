"""The tee alone on the table in Newton's VBD cloth solver, in place of ClothDojo's Style3D: twin.py ghost --solver vbd.

It is a second Newton model that holds only the cloth and a ground plane at the table's height. There are no arms in
it, so it serves the arm-free fold only. It works in centimetres and grams, as Newton's own shirt-folding example does
(newton/examples/cloth/example_cloth_franka.py), and its default numbers are that example's. Positions go in and come
out in the rig's frame, in metres.
"""
import numpy as np

# Newton's shirt example, in centimetres and grams. Override with twin.py --vbd name=value.
DEFAULTS = dict(
    iterations=5,
    density=0.02,              # g/cm2 (0.2 kg/m2)
    tri_ke=1.0e4, tri_ka=1.0e4, tri_kd=1.5e-2,
    bend=5.0, bend_kd=0.5,
    particle_radius=0.8,       # cm: how far the cloth keeps from the table
    self_radius=0.2,           # cm: how far cloth keeps from cloth
    self_margin=0.2,
    contact_ke=1.0e4, contact_kd=10.0,
    friction=0.25,             # cloth on cloth
    table_friction=0.8,
    vertex_buffer=32, edge_buffer=64,
    detect_every=-1,           # look for new cloth-on-cloth contacts every this many iterations (-1: once a step)
    self_contact=1,            # 0: cloth passes through cloth (a test setting: vbd_rest.py)
    friction_epsilon=1.0e-2,   # cm/s: sliding slower than this gets less than full friction (Newton's default)
    bound_relaxation=0.85,     # how much of the gap to other cloth a particle may cross in one pass (Newton's default)
)


class VbdCloth:
    def __init__(self, rest_xyz, triangles, start_xyz, table_z, fps, substeps, **options):
        """rest_xyz: the garment's rest shape (metres, anywhere). start_xyz: where its particles lie now (rig frame,
        metres). One step() is 1/fps s in `substeps` physics steps."""
        import newton
        import warp as wp
        unknown = set(options) - set(DEFAULTS)
        if unknown: raise SystemExit(f"--vbd: unknown {sorted(unknown)}; known {sorted(DEFAULTS)}")
        o = self.options = {**DEFAULTS, **options}
        self.wp, self.table_z, self.substeps, self.dt = wp, table_z, substeps, 1.0 / fps / substeps
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -981.0))
        b.add_cloth_mesh(pos=wp.vec3(0.0, 0.0, 50.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                         vertices=[wp.vec3(*v) for v in (np.asarray(rest_xyz, float) * 100).tolist()],
                         indices=np.asarray(triangles, np.int32).reshape(-1).tolist(),
                         density=o["density"], tri_ke=o["tri_ke"], tri_ka=o["tri_ka"], tri_kd=o["tri_kd"],
                         edge_ke=o["bend"], edge_kd=o["bend_kd"], particle_radius=o["particle_radius"])
        b.color()
        b.add_ground_plane()
        self.model = m = b.finalize(requires_grad=False)
        m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = o["contact_ke"], o["contact_kd"], o["friction"]
        mu = m.shape_material_mu.numpy(); mu[...] = o["table_friction"]
        m.shape_material_mu = wp.array(mu, dtype=m.shape_material_mu.dtype, device=m.shape_material_mu.device)
        m.edge_rest_angle.zero_()                           # the rest shape is the worn shirt; flat cloth is the rest
        self.state_0, self.state_1, self.control = m.state(), m.state(), m.control()
        self.pipeline = newton.CollisionPipeline(m, soft_contact_margin=o["particle_radius"])
        self.contacts = self.pipeline.contacts()
        self.solver = newton.solvers.SolverVBD(
            m, iterations=int(o["iterations"]), particle_enable_self_contact=bool(o["self_contact"]),
            friction_epsilon=o["friction_epsilon"], particle_conservative_bound_relaxation=o["bound_relaxation"],
            particle_self_contact_radius=o["self_radius"], particle_self_contact_margin=o["self_margin"],
            particle_topological_contact_filter_threshold=1, particle_rest_shape_contact_exclusion_radius=0.5,
            particle_vertex_contact_buffer_size=int(o["vertex_buffer"]), particle_edge_contact_buffer_size=int(o["edge_buffer"]),
            particle_collision_detection_interval=int(o["detect_every"]))
        self._active = int(newton.ParticleFlags.ACTIVE)
        self._flags = m.particle_flags.numpy().copy()
        self._held = np.zeros(0, int)
        q = self._to_sim(start_xyz).astype(np.float32)
        for s in (self.state_0, self.state_1):
            s.particle_q.assign(q); s.particle_qd.zero_()

    def _to_sim(self, xyz):
        p = np.asarray(xyz, float) * 100
        p[:, 2] -= self.table_z * 100
        return p

    def cloth(self):
        """The particles now, (N, 3) metres in the rig's frame."""
        p = self.state_0.particle_q.numpy().astype(np.float64) / 100
        p[:, 2] += self.table_z
        return p

    def _hold(self, held):
        """Make the held particles kinematic and put them where they must be; free the ones let go."""
        ids = np.zeros(0, int) if held is None else np.asarray(held[0], int)
        if len(ids) != len(self._held) or (ids != self._held).any():
            flags = self._flags.copy()
            flags[ids] &= ~self._active
            self.model.particle_flags.assign(flags)
            self._held = ids
        if held is None: return
        where = self._to_sim(held[1]).astype(np.float32)
        for s in (self.state_0, self.state_1):
            q, qd = s.particle_q.numpy(), s.particle_qd.numpy()
            q[ids], qd[ids] = where, 0.0
            s.particle_q.assign(q); s.particle_qd.assign(qd)

    def step(self, pins_at):
        """One frame. pins_at(k) gives the held particles at the end of physics step k (0-based): (ids, positions in
        the rig's frame) or None."""
        self.solver.rebuild_bvh(self.state_0)
        for k in range(self.substeps):
            self.state_0.clear_forces(); self.state_1.clear_forces()
            self._hold(pins_at(k))
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
