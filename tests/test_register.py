import numpy as np
from scipy.spatial.transform import Rotation

from mcf.camera import Pinhole, se3, upright_frame
from mcf.register import register
from tests.test_align import raycast


def test_recovers_wobble():
    oak = Pinhole("oak", 320, 200, np.array([[180, 0, 159.5], [0, 180, 99.5], [0, 0, 1.0]]),
                  se3(upright_frame([1, 0.4, -0.35]), [0.1, 0.0, 0.9]))
    z = raycast(oak)
    v, u = np.mgrid[0:200, 0:320]
    P_opt = oak.rays(np.stack([u.ravel(), v.ravel()], 1)) * z.reshape(-1, 1)
    truth = P_opt @ oak.base_from_optical[:3, :3].T + oak.base_from_optical[:3, 3]
    wob = se3(Rotation.from_euler("xyz", [1.5, -2.0, 2.5], degrees=True).as_matrix(), [0.01, -0.015, 0.01])
    c = se3(np.eye(3), oak.base_from_optical[:3, 3])
    T_bad = c @ wob @ np.linalg.inv(c) @ oak.base_from_optical  # rotation about the camera + 1-2 cm shift
    seen = P_opt @ T_bad[:3, :3].T + T_bad[:3, 3]
    # target: the room as reconstructed by other cameras (wider than the OAK's view)
    wide = Pinhole("w", 320, 200, np.array([[90, 0, 159.5], [0, 90, 99.5], [0, 0, 1.0]]), oak.base_from_optical)
    zw = raycast(wide)
    tgt = wide.rays(np.stack([u.ravel(), v.ravel()], 1)) * zw.reshape(-1, 1) @ wide.base_from_optical[:3, :3].T + wide.base_from_optical[:3, 3]
    C, fit, rmse = register(seen, tgt, pivot=T_bad[:3, 3])
    err_before = np.median(np.linalg.norm(seen - truth, axis=1))
    err_after = np.median(np.linalg.norm(seen @ C[:3, :3].T + C[:3, 3] - truth, axis=1))
    print(f"median point error {err_before*100:.1f} cm -> {err_after*100:.1f} cm (fitness {fit:.2f})")
    assert err_after < 0.35 * err_before
