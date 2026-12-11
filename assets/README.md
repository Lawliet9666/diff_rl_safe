# Robot models

Used by the MuJoCo environment (`env=mujoco_social_nav`) only; the analytic environment does not
read them. Only the walking G1 changes results; the other models are drawn in videos and the
physics stays the reduced robot model.

| Folder | Robot in this repo | Used for | Source | Licence |
| --- | --- | --- | --- | --- |
| [`unitree_g1/`](unitree_g1/NOTICE.md) | `humanoid` | Physics of the walking G1 (`g1_mjx_feetonly.xml`, `velocity_tracker.npz`) and its drawing (`g1.xml`, meshes) | DODGER, MuJoCo Playground, mjlab, MuJoCo Menagerie | Apache-2.0 / BSD-3-Clause, see the notice |
| `skydio_x2/` | `quadrotor` | Drawing only | MuJoCo Menagerie `skydio_x2` | Apache-2.0 (`LICENSE`) |
| `pal_tiago/` | `unicycle` | Drawing only | MuJoCo Menagerie `pal_tiago` | Apache-2.0 (`LICENSE`) |

The Skydio X2 and TIAGo files are unchanged copies from MuJoCo Menagerie
(https://github.com/google-deepmind/mujoco_menagerie) at commit
`526cc497b73413ecd990200b926be9357c6e6b26`.
