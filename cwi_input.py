"""Student ONNX input adapter. Requires only NumPy, no simulator or motion files."""
import numpy as np


def hand_features(poses):
  poses = np.asarray(poses, dtype=np.float32)
  if poses.shape != (2, 7) or not np.isfinite(poses).all():
    raise ValueError("Expected two finite xyz,wxyz palm poses")
  p, q = poses[:, :3], poses[:, 3:]
  norm = np.linalg.norm(q, axis=1, keepdims=True)
  if np.any(norm < 1e-6):
    raise ValueError("Invalid quaternion")
  w,x,y,z = (q/norm).T
  ex = np.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), 1)
  ey = np.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), 1)
  return np.concatenate((p, p+.1*ex, p+.1*ey), 1).flatten()


class StudentInput:
  """One instance per robot. Recreate on reset. Input joints are relative to home."""
  def __init__(self):
    self.history = None

  def __call__(self, gyro, gravity, joint_delta, joint_velocity, last_action, twist, poses, height=None):
    parts = [np.asarray(v, dtype=np.float32) for v in
             (gyro, gravity, joint_delta, joint_velocity, last_action, twist)]
    for v,n in zip(parts, (3,3,27,27,27,3)):
      if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {n} finite components")
    hands = hand_features(poses)
    cmd = np.clip(parts.pop(), [-.5,-.5,-1.2], [1.,.5,1.2])
    if height is not None and not .72 <= height <= 1.02:
      raise ValueError("Height outside training range")
    if self.history is None:
      self.history = [np.tile(v, (4,1)) for v in parts]
    for buf,v in zip(self.history, parts):
      buf[:-1] = buf[1:]
      buf[-1] = v
    fields = [buf.flatten() for buf in self.history]
    fields.insert(2, cmd)
    fields.append(hands)
    if height is not None:
      fields.append([height])
    return np.concatenate(fields).astype(np.float32)[None]
