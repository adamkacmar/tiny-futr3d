# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.parallel import MMDistributedDataParallel


class CompatibleMMDistributedDataParallel(MMDistributedDataParallel):
    """Keep MMCV input scattering on PyTorch versions without replicated tensors."""

    def _run_ddp_forward(self, *inputs, **kwargs):
        if hasattr(self, '_use_replicated_tensor_module'):
            return super()._run_ddp_forward(*inputs, **kwargs)

        # MMCV 1.6 reads the removed attribute before scattering inputs.
        if self.device_ids:
            inputs, kwargs = self.to_kwargs(inputs, kwargs, self.device_ids[0])
            return self.module(*inputs[0], **kwargs[0])

        return self.module(*inputs, **kwargs)
