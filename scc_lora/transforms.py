# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torchvision.transforms as transforms

from src.datasets.utils.video import transforms as video_transforms, volume_transforms
from src.datasets.utils.video.randerase import RandomErasing


def _parse_channel_order(channel_order):
    if channel_order is None:
        return (0, 1, 2)
    text = str(channel_order).strip()
    if not text or text.lower() in ('none', 'identity', 'original', 'default'):
        return (0, 1, 2)

    compact = (
        text.replace('[', '')
        .replace(']', '')
        .replace('(', '')
        .replace(')', '')
        .replace(',', '')
        .replace('-', '')
        .replace('_', '')
        .replace(' ', '')
        .upper()
    )
    aliases = {
        'LCR': (0, 1, 2),
        'RGB': (0, 1, 2),
    }
    if compact in aliases:
        return aliases[compact]

    if len(compact) != 3:
        raise ValueError(
            f'input_channel_order="{channel_order}" must have exactly 3 channels, '
            'for example LCR, RCL, CCR, RGB, BGR, or 2,1,0'
        )

    if all(ch in '012' for ch in compact):
        order = tuple(int(ch) for ch in compact)
    elif any(ch in 'LC' for ch in compact):
        lcr_map = {'L': 0, 'C': 1, 'R': 2}
        if not all(ch in lcr_map for ch in compact):
            raise ValueError(f'Unsupported L/C/R channel order "{channel_order}"')
        order = tuple(lcr_map[ch] for ch in compact)
    else:
        rgb_map = {'R': 0, 'G': 1, 'B': 2}
        if not all(ch in rgb_map for ch in compact):
            raise ValueError(f'Unsupported RGB channel order "{channel_order}"')
        order = tuple(rgb_map[ch] for ch in compact)

    if not all(0 <= idx < 3 for idx in order):
        raise ValueError(f'input_channel_order="{channel_order}" resolved to invalid indices {order}')
    return order


class ChannelRemap(object):
    """Reorder or duplicate 3-channel clip tensors before normalization."""

    def __init__(self, channel_order='LCR'):
        self.order = _parse_channel_order(channel_order)

    def __call__(self, clip):
        if self.order == (0, 1, 2):
            return clip
        if not torch.is_tensor(clip):
            raise TypeError(f'ChannelRemap expects a torch.Tensor, got {type(clip)}')
        if clip.dim() < 1 or int(clip.shape[0]) != 3:
            raise ValueError(f'ChannelRemap expects channel-first tensor with C=3, got shape={tuple(clip.shape)}')
        index = torch.as_tensor(self.order, dtype=torch.long, device=clip.device)
        return clip.index_select(0, index)


def _remap_channel_last(tensor, channel_order='LCR'):
    order = _parse_channel_order(channel_order)
    if order == (0, 1, 2):
        return tensor
    if not torch.is_tensor(tensor):
        raise TypeError(f'_remap_channel_last expects a torch.Tensor, got {type(tensor)}')
    if tensor.dim() < 1 or int(tensor.shape[-1]) != 3:
        raise ValueError(f'_remap_channel_last expects channel-last tensor with C=3, got shape={tuple(tensor.shape)}')
    index = torch.as_tensor(order, dtype=torch.long, device=tensor.device)
    return tensor.index_select(-1, index)


class VideoTransform(object):

    def __init__(
        self,
        training=True,
        random_horizontal_flip=True,
        random_resize_aspect_ratio=(3/4, 4/3),
        random_resize_scale=(0.3, 1.0),
        reprob=0.0,
        auto_augment=False,
        motion_shift=False,
        crop_size=224,
        input_channel_order='LCR',
        normalize=((0.485, 0.456, 0.406),
                   (0.229, 0.224, 0.225))
    ):

        self.training = training

        short_side_size = int(crop_size * 256 / 224)
        self.eval_transform = video_transforms.Compose([
            video_transforms.Resize(short_side_size, interpolation='bilinear'),
            video_transforms.CenterCrop(size=(crop_size, crop_size)),
            volume_transforms.ClipToTensor(),
            ChannelRemap(input_channel_order),
            video_transforms.Normalize(mean=normalize[0], std=normalize[1])
        ])

        self.random_horizontal_flip = random_horizontal_flip
        self.random_resize_aspect_ratio = random_resize_aspect_ratio
        self.random_resize_scale = random_resize_scale
        self.auto_augment = auto_augment
        self.motion_shift = motion_shift
        self.crop_size = crop_size
        self.input_channel_order = input_channel_order
        self.normalize = torch.tensor(normalize)

        self.autoaug_transform = video_transforms.create_random_augment(
            input_size=(crop_size, crop_size),
            auto_augment='rand-m7-n4-mstd0.5-inc1',
            interpolation='bicubic',
        )

        self.spatial_transform = video_transforms.random_resized_crop_with_shift \
            if motion_shift else video_transforms.random_resized_crop

        self.reprob = reprob
        self.erase_transform = RandomErasing(
            reprob,
            mode='pixel',
            max_count=1,
            num_splits=1,
            device='cpu',
        )

    def __call__(self, buffer):

        if not self.training:
            return self.eval_transform(buffer)

        buffer = [transforms.ToPILImage()(frame) for frame in buffer]

        if self.auto_augment:
            buffer = self.autoaug_transform(buffer)

        buffer = [transforms.ToTensor()(img) for img in buffer]
        buffer = torch.stack(buffer)  # T C H W
        buffer = buffer.permute(0, 2, 3, 1)  # T H W C

        buffer = _remap_channel_last(buffer, self.input_channel_order)
        buffer = tensor_normalize(buffer, self.normalize[0], self.normalize[1])
        buffer = buffer.permute(3, 0, 1, 2)  # T H W C -> C T H W

        buffer = self.spatial_transform(
            images=buffer,
            target_height=self.crop_size,
            target_width=self.crop_size,
            scale=self.random_resize_scale,
            ratio=self.random_resize_aspect_ratio,
        )
        if self.random_horizontal_flip:
            buffer, _ = video_transforms.horizontal_flip(0.5, buffer)

        if self.reprob > 0:
            buffer = buffer.permute(1, 0, 2, 3)
            buffer = self.erase_transform(buffer)
            buffer = buffer.permute(1, 0, 2, 3)

        return buffer


def tensor_normalize(tensor, mean, std):
    """
    Normalize a given tensor by subtracting the mean and dividing the std.
    Args:
        tensor (tensor): tensor to normalize.
        mean (tensor or list): mean value to subtract.
        std (tensor or list): std to divide.
    """
    if tensor.dtype == torch.uint8:
        tensor = tensor.float()
        tensor = tensor / 255.0
    if type(mean) == list:
        mean = torch.tensor(mean)
    if type(std) == list:
        std = torch.tensor(std)
    tensor = tensor - mean
    tensor = tensor / std
    return tensor
