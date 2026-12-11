# Walking Unitree G1 assets

Both files are copied unchanged from DODGER (arXiv 2609.38873),
https://github.com/psh0823/dodger at commit `02dd5a965bdaa2e9ab60da3f3255b9acf5d45feb`,
which is licensed under Apache-2.0.

| File here | File in DODGER | What it is |
| --- | --- | --- |
| `g1_mjx_feetonly.xml` | `training/training/_src/locomotion/g1/xmls/g1_mjx_feetonly.xml` | Unitree G1 (29 joints) for MuJoCo MJX with foot-floor contacts. It comes from MuJoCo Playground (Apache-2.0), which adapted the Unitree G1 model of MuJoCo Menagerie (BSD-3-Clause). |
| `velocity_tracker.npz` | `training/training/_src/locomotion/g1/multi_obstacle_navigation/assets/low_level_policy.npz` | Weights of the frozen velocity-tracking policy (MLP 98 -> 512 -> 256 -> 128 -> 29, ELU). DODGER's code describes it as the Unitree RL MjLab G1 velocity policy converted from ONNX; the license of that original policy file was not checked. |

The PD gains, default joint pose, action scale, observation layout and rates in
`env/mjx_env/g1_walking.py` follow DODGER's `low_level_policy.py` and `navigation.py`.

The model file references display meshes that are not stored here. The physics leaves them
out; videos read them from the folder of `env.render.humanoid_model` when it exists.
