"""Navigation policy inputs shared by the JAX and MJX environments."""

import jax.numpy as jnp


def _observed_human_order(relative_positions, mask, num_slots):
    """Scene indices for the occupied observation slots, before zero padding."""
    if num_slots == mask.shape[1]:
        return jnp.broadcast_to(jnp.arange(num_slots, dtype=jnp.int32), mask.shape)
    distances = jnp.linalg.norm(relative_positions, axis=-1)
    return jnp.argsort(jnp.where(mask > 0.5, distances, jnp.inf), axis=1)[:, :num_slots]


def qp_scene_ids(state, num_slots, slot_ids):
    """Translate QP observation slots to scene indices at decision time."""
    relative_positions = state.robot_state[:, None, :2] - state.human_positions
    order = _observed_human_order(relative_positions, state.human_mask, num_slots)
    active = jnp.take_along_axis(state.human_mask, order, axis=1) > 0.5
    scene_ids = jnp.where(active, order, -1)
    scene_ids = jnp.pad(scene_ids, ((0, 0), (0, num_slots - order.shape[1])), constant_values=-1)
    return jnp.take_along_axis(scene_ids, slot_ids, axis=1)


def planar_observation(state, robot_radius, num_slots):
    """Pack planar robot and pedestrian features for a batch of environments."""
    batch_size = state.robot_state.shape[0]
    robot = jnp.concatenate(
        [
            state.robot_state[:, 0:2] - state.goal_pos,
            state.robot_vel,
            state.robot_state[:, 2:3],
            jnp.full((batch_size, 1), robot_radius, dtype=state.robot_state.dtype),
        ],
        axis=1,
    )
    relative_positions = state.robot_state[:, None, :2] - state.human_positions
    blocks = jnp.concatenate(
        [
            relative_positions,
            state.human_vels,
            state.human_radii[..., None],
            state.human_mask[..., None],
        ],
        axis=-1,
    )
    if num_slots != blocks.shape[1]:
        if num_slots <= 0:
            raise ValueError("model.num_humans must be > 0")
        # Prefer nearby active pedestrians when adapting the crowd to a different size.
        order = _observed_human_order(relative_positions, state.human_mask, num_slots)
        blocks = jnp.take_along_axis(blocks, order[..., None], axis=1)
        if num_slots > blocks.shape[1]:
            blocks = jnp.pad(blocks, ((0, 0), (0, num_slots - blocks.shape[1]), (0, 0)))
    return jnp.concatenate([robot, blocks.reshape((batch_size, -1))], axis=1).astype(jnp.float32)
