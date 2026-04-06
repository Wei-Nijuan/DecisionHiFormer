import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import animation
from PIL import Image
import gym

def display_frames_to_video(frames, filename):
    plt.figure(figsize=(frames[0].shape[1] / 72.0, frames[0].shape[0] / 72.0), dpi=72)
    patch = plt.imshow(frames[0])
    plt.axis("off")

    def animate(i):
        patch.set_data(frames[i])

    anim = animation.FuncAnimation(plt.gcf(), animate, frames=len(frames), interval=50)
    # anim.save(path, writer="ffmpeg")
    anim.save(filename, writer="pillow")
    return anim


def evaluate_episode_rtg_parallel(
        env_name,
        state_dim,
        act_dim,
        model,
        batch_num,
        max_ep_len=1000,
        scale=1000.,
        state_mean=0.,
        state_std=1.,
        device='cuda',
        target_return=None,
        mode='normal',
):
    """
    批量化并行评估多条Episode。
    返回:
      episode_returns: np.ndarray[float32]，形状 (num_eval,)
      episode_lengths: np.ndarray[int32]，形状 (num_eval,)
    """
    model.eval()
    model.to(device=device)
    num_eval = batch_num
    print(f"Evaluating {num_eval} episodes in parallel on {device}...")

    state_mean = torch.as_tensor(state_mean, device=device)
    state_std = torch.as_tensor(state_std, device=device)

    # 1) 创建环境并重置
    envs = [gym.make(env_name) for _ in range(num_eval)]
    init_states = []
    for e in envs:
        s = e.reset()
        if mode == 'noise':
            s = s + np.random.normal(0, 0.1, size=s.shape)
        init_states.append(s)

    # 2) 批次张量（批次维在最前）
    # states: (B, T, S)  这里T从1开始，后续每步追加
    states = torch.from_numpy(np.stack(init_states, axis=0)).to(device, dtype=torch.float32).unsqueeze(1)
    actions = torch.zeros((num_eval, 0, act_dim), device=device, dtype=torch.float32)  # (B, 0, A)
    rewards = torch.zeros((num_eval, 0), device=device, dtype=torch.float32)          # (B, 0)
    rtg = torch.full((num_eval, 1), float(target_return), device=device, dtype=torch.float32)  # (B, 1)
    timesteps = torch.zeros((num_eval, 1), device=device, dtype=torch.long)  # (B, 1)

    episode_returns = np.zeros(num_eval, dtype=np.float32)
    episode_lengths = np.zeros(num_eval, dtype=np.int32)
    dones = np.zeros(num_eval, dtype=bool)

    for t in range(max_ep_len):
        # 3) 追加padding位
        actions = torch.cat([actions, torch.zeros((num_eval, 1, act_dim), device=device)], dim=1)
        rewards = torch.cat([rewards, torch.zeros((num_eval, 1), device=device)], dim=1)

        norm_states = (states.to(dtype=torch.float32) - state_mean) / state_std  # (B, T, S)

        # 4) 批量预测动作（优先尝试单次前向；不支持则回退逐样本）
        # --- DEBUG: 打印输入形状 ---
        # print(f"[DEBUG] Step t={t}, Calling model with states shape: {norm_states.shape}")
        # print("states.shape", states.shape)
        act_pred = model.get_actions(
            states=norm_states,
            actions=actions,
            returns_to_go=rtg.to(dtype=torch.float32),
            timesteps=timesteps,
        )
        # --- DEBUG: 打印输入形状 ---
        # print(f"[DEBUG] Step t={t}, Calling model with states shape: {act_pred.shape}")
        # 兼容返回 (B, A) 或 (B, T, A)
        # print("act_pred", act_pred.shape)
        if act_pred.dim() == 3:
            act_pred = act_pred[:, -1, :]
            # print(f"[DEBUG] Step t={t}, Model returned 3D actions, using last timestep: {act_pred.shape}")
        # print("act_pred", act_pred.shape)
        # print("actions", actions.shape)
        # print(f"[DEBUG] Step t={t}, act_pred shape: {act_pred.shape}, actions shape: {actions.shape}")
        actions[:, -1, :] = act_pred  # 写入本步动作

        # 5) 与各环境交互（对已结束的环境跳过step）
        next_states = []
        rewards_np = np.zeros(num_eval, dtype=np.float32)
        dones_np = np.zeros(num_eval, dtype=bool)

        act_np = act_pred.detach().cpu().numpy()
        # print("act_np shape", act_np.shape)
        # print(f"[DEBUG] Step t={t}, Looping with num_eval={num_eval} and act_np shape: {act_np.shape}")
        for i, env in enumerate(envs):
            if not dones[i]:
                ns, r, d, _ = env.step(act_np[i])
                next_states.append(ns)
                rewards_np[i] = r
                dones_np[i] = d
                episode_returns[i] += r
                episode_lengths[i] += 1
            else:
                # 维持形状一致，复用上一步状态
                next_states.append(states[i, -1].detach().cpu().numpy())
                rewards_np[i] = 0.0
                dones_np[i] = True

        dones |= dones_np
        # 打印还在运行的环境数量
        if t % 100 == 0 and t > 0:
            print(f"Step {t}: {np.sum(~dones)} / {num_eval} envs still running")

        # 6) 追加新状态与奖励
        cur_state = torch.from_numpy(np.stack(next_states, axis=0)).to(device, dtype=torch.float32).unsqueeze(1)  # (B,1,S)
        states = torch.cat([states, cur_state], dim=1)
        rewards[:, -1] = torch.from_numpy(rewards_np).to(device, dtype=torch.float32)

        # 7) 更新RTG与时间步
        if mode == 'normal':
            next_rtg = rtg[:, -1] - (rewards[:, -1] / scale)
        else:
            next_rtg = rtg[:, -1]
        rtg = torch.cat([rtg, next_rtg.reshape(num_eval, 1)], dim=1)

        next_t = torch.full((num_eval, 1), t + 1, device=device, dtype=torch.long)
        timesteps = torch.cat([timesteps, next_t], dim=1)

        if dones.all():
            break

    # 8) 关闭环境
    for env in envs:
        try:
            env.close()
        except Exception:
            pass

    return episode_returns, episode_lengths



# 贪心策略
def evaluate_episode_rtg_reward(
        env,
        state_dim,
        act_dim,
        model,
        max_ep_len=1000,
        scale=1000.,
        state_mean=0.,
        state_std=1.,
        device='cuda',
        target_return=None,
        mode='normal',
):
    """注意action和reward的填充并不会影响states, states并没有填充"""
    model.eval()
    model.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    state = env.reset()
    if mode == 'noise':
        state = state + np.random.normal(0, 0.1, size=state.shape)

    # we keep all the histories on the device
    # note that the latest action and reward will be "padding"
    states = torch.from_numpy(state).reshape(1, state_dim).to(device=device, dtype=torch.float32)
    actions = torch.zeros((0, act_dim), device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)

    ep_return = target_return
    target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(1, 1)
    # 加上随机噪声
    batch_returns = target_return.to(dtype=torch.float32).reshape(1, -1, 1).repeat(32, 1, 1)
    batch_returns = batch_returns + torch.randn_like(batch_returns) * 0.1
    timesteps = torch.tensor(0, device=device, dtype=torch.long).reshape(1, 1)

    sim_states = []

    episode_return, episode_length = 0, 0
    for t in range(max_ep_len):

        # add padding
        actions = torch.cat([actions, torch.zeros((1, act_dim), device=device)], dim=0)
        rewards = torch.cat([rewards, torch.zeros(1, device=device)])

        batch_states = (states.to(dtype=torch.float32) - state_mean) / state_std
        batch_states = batch_states.reshape(1, -1, state_dim).repeat(32, 1, 1)
        batch_actions = actions.reshape(1, -1, act_dim).repeat(32, 1, 1)
        batch_timesteps = timesteps.to(dtype=torch.long).reshape(1, -1).repeat(32, 1)

        actions_pred, rewards_pred = model.get_action_with_reward(
            states=batch_states,
            actions=batch_actions,
            returns_to_go=batch_returns,
            timesteps=batch_timesteps,
        )
        # 将rewards_pred视作概率分布选择idx。后面可以尝试不使用概率分布，直接选择最大值
        # rewards_prob = torch.softmax(rewards_pred[:, -1, 0], dim=0)
        # idx = torch.multinomial(rewards_prob, 1)[0]  # 选择一个动作
        idx = torch.argmax(rewards_pred[:, -1, 0])
        action = actions_pred[idx, -1, :]
        actions[-1] = action
        action = action.detach().cpu().numpy()

        state, reward, done, _ = env.step(action)

        cur_state = torch.from_numpy(state).to(device=device).reshape(1, state_dim)
        states = torch.cat([states, cur_state], dim=0)
        rewards[-1] = reward

        if mode == 'normal':
            pred_return = batch_returns[:,-1, 0] - (reward/scale)
        else:
            pred_return = batch_returns[:,-1, 0]
        batch_returns = torch.cat([batch_returns, pred_return.reshape(-1, 1, 1)], dim=1)

        timesteps = torch.cat(
            [timesteps,
             torch.ones((1, 1), device=device, dtype=torch.long) * (t+1)], dim=1)
        episode_return += reward
        episode_length += 1

        if done:
            break

    return episode_return, episode_length

def evaluate_episode_rtg(
        env,
        state_dim,
        act_dim,
        model,
        max_ep_len=1000,
        scale=1000.,
        state_mean=0.,
        state_std=1.,
        device='cuda',
        target_return=None,
        mode='normal',
    ):
    """注意action和reward的填充并不会影响states, states并没有填充"""
    model.eval()
    model.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    state = env.reset()
    if mode == 'noise':
        state = state + np.random.normal(0, 0.1, size=state.shape)

    # we keep all the histories on the device
    # note that the latest action and reward will be "padding"
    states = torch.from_numpy(state).reshape(1, state_dim).to(device=device, dtype=torch.float32)
    actions = torch.zeros((0, act_dim), device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)

    ep_return = target_return
    
    target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(1, 1)
    timesteps = torch.tensor(0, device=device, dtype=torch.long).reshape(1, 1)

    sim_states = []

    episode_return, episode_length = 0, 0
    for t in range(max_ep_len):

        # add padding
        actions = torch.cat([actions, torch.zeros((1, act_dim), device=device)], dim=0)
        rewards = torch.cat([rewards, torch.zeros(1, device=device)])

        action = model.get_action(
            states=(states.to(dtype=torch.float32) - state_mean) / state_std,
            actions=actions,
            returns_to_go=target_return.to(dtype=torch.float32),
            timesteps=timesteps,
        )
        actions[-1] = action
        action = action.detach().cpu().numpy()

        state, reward, done, _ = env.step(action)

        cur_state = torch.from_numpy(state).to(device=device).reshape(1, state_dim)
        states = torch.cat([states, cur_state], dim=0)
        rewards[-1] = reward
        
        if mode == 'normal':
            pred_return = target_return[0,-1] - (reward/scale)
        else:
            pred_return = target_return[0,-1]
        target_return = torch.cat([target_return, pred_return.reshape(1, 1)], dim=1)

        timesteps = torch.cat(
            [timesteps,
             torch.ones((1, 1), device=device, dtype=torch.long) * (t+1)], dim=1)

        episode_return += reward
        episode_length += 1

        if done:
            break
    
    return episode_return, episode_length







def visualize_episode_rtg(
        env,
        state_dim,
        act_dim,
        model,
        max_ep_len=1000,
        scale=1000.,
        state_mean=0.,
        state_std=1.,
        device='cuda',
        target_return=None,
        mode='normal',
):
    """注意action和reward的填充并不会影响states, states并没有填充"""
    model.eval()
    model.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    state = env.reset()
    if mode == 'noise':
        state = state + np.random.normal(0, 0.1, size=state.shape)

    # we keep all the histories on the device
    # note that the latest action and reward will be "padding"
    states = torch.from_numpy(state).reshape(1, state_dim).to(device=device, dtype=torch.float32)
    actions = torch.zeros((0, act_dim), device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)

    ep_return = target_return

    target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(1, 1)
    timesteps = torch.tensor(0, device=device, dtype=torch.long).reshape(1, 1)

    frames = []

    episode_return, episode_length = 0, 0
    action_space = env.action_space
    print("Action space:", action_space)
    print("State space:", env.observation_space)

    for t in range(max_ep_len):

        # add padding
        actions = torch.cat([actions, torch.zeros((1, act_dim), device=device)], dim=0)
        rewards = torch.cat([rewards, torch.zeros(1, device=device)])

        action = model.get_action(
            states=(states.to(dtype=torch.float32) - state_mean) / state_std,
            actions=actions,
            returns_to_go=target_return.to(dtype=torch.float32),
            timesteps=timesteps,
        )
        actions[-1] = action
        action = action.detach().cpu().numpy()

        frames.append(env.render(mode="rgb_array"))
        state, reward, done, _ = env.step(action)

        cur_state = torch.from_numpy(state).to(device=device).reshape(1, state_dim)
        states = torch.cat([states, cur_state], dim=0)
        rewards[-1] = reward

        if mode == 'normal':
            pred_return = target_return[0,-1] - (reward/scale)
        else:
            pred_return = target_return[0,-1]
        target_return = torch.cat([target_return, pred_return.reshape(1, 1)], dim=1)

        timesteps = torch.cat(
            [timesteps,
             torch.ones((1, 1), device=device, dtype=torch.long) * (t+1)], dim=1)

        episode_return += reward
        episode_length += 1
        print("-"*25)
        print(done)
        print(action)
        print(state)
        print("-"*25)

        if done:
            break

    return episode_return, episode_length, frames


