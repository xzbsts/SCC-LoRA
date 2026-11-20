# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import math


class WarmupCosineSchedule(object):
    """
    Warmup + Cosine LR schedule that PRESERVES per-param_group LR differences.

    原版会把所有 param_group 的 lr 都写成同一个 new_lr，导致 adapter_lr 失效。
    这个版本会：
      1) 在 __init__ 里记录每个 param_group 的 initial_lr（即各组的“基准lr”）
      2) step() 里计算一个“参考lr(ref_new_lr)”的 warmup+cosine 值
      3) 用 scale = ref_new_lr / ref_lr 去缩放每组： group_lr = initial_lr * scale
    这样 adapter group 和 classifier group 的 lr 会一直不一致（比例保持）。
    """

    def __init__(
        self,
        optimizer,
        warmup_steps,
        start_lr,
        ref_lr,
        T_max,
        last_epoch=-1,
        final_lr=0.0
    ):
        self.optimizer = optimizer
        self.start_lr = float(start_lr)
        self.ref_lr = float(ref_lr)
        self.final_lr = float(final_lr)

        self.warmup_steps = int(warmup_steps)
        self.T_max = int(T_max) - int(warmup_steps)
        self._step = 0.0

        # ---- record per-group initial lr (base lr) once ----
        default_lr = optimizer.defaults.get("lr", self.ref_lr)
        self.base_lrs = []
        for g in self.optimizer.param_groups:
            # 优先用已有的 initial_lr（比如从 checkpoint 恢复时）
            base = g.get("initial_lr", g.get("lr", default_lr))
            g["initial_lr"] = float(base)  # 写回去，便于保存/恢复
            self.base_lrs.append(float(base))

    def step(self):
        self._step += 1.0

        # --- compute reference lr schedule (for the "ref_lr" scale) ---
        if self.warmup_steps > 0 and self._step < self.warmup_steps:
            progress = float(self._step) / float(max(1, self.warmup_steps))
            ref_new_lr = self.start_lr + progress * (self.ref_lr - self.start_lr)
        else:
            # progress after warmup
            denom = float(max(1, self.T_max))
            progress = float(self._step - self.warmup_steps) / denom
            # clamp to [0, 1] to avoid overshooting if step exceeds total
            progress = max(0.0, min(1.0, progress))
            ref_new_lr = self.final_lr + (self.ref_lr - self.final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
            ref_new_lr = max(self.final_lr, ref_new_lr)

        # --- apply scaled lr to each group, preserving relative differences ---
        scale = (ref_new_lr / self.ref_lr) if self.ref_lr != 0.0 else 0.0
        for i, group in enumerate(self.optimizer.param_groups):
            group["lr"] = self.base_lrs[i] * scale

        return ref_new_lr


class CosineWDSchedule(object):

    def __init__(
        self,
        optimizer,
        ref_wd,
        T_max,
        final_wd=0.0
    ):
        self.optimizer = optimizer
        self.ref_wd = ref_wd
        self.final_wd = final_wd
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1.0
        progress = self._step / self.T_max
        # clamp to [0, 1]
        progress = max(0.0, min(1.0, progress))

        new_wd = self.final_wd + (self.ref_wd - self.final_wd) * 0.5 * (1.0 + math.cos(math.pi * progress))

        if self.final_wd <= self.ref_wd:
            new_wd = max(self.final_wd, new_wd)
        else:
            new_wd = min(self.final_wd, new_wd)

        for group in self.optimizer.param_groups:
            if ("WD_exclude" not in group) or (not group["WD_exclude"]):
                group["weight_decay"] = new_wd
        return new_wd
