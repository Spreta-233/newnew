# -*-coding:utf8-*-

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

import utils


SNAPSHOT_PERCENTAGES = (20, 40, 60, 80, 100)


class SnapshotTrajectoryDataset(Dataset):
    def __init__(self, cur_x, cur_y, transforms):
        if not isinstance(cur_x, torch.Tensor) or not isinstance(cur_y, torch.Tensor):
            raise TypeError('trajectory candidate inputs and labels must be torch tensors')
        if cur_x.shape[0] != cur_y.shape[0]:
            raise ValueError(
                'trajectory candidate/label count mismatch: {} != {}'.format(
                    cur_x.shape[0], cur_y.shape[0]
                )
            )
        if transforms is None:
            raise ValueError('trajectory evaluation transforms must not be None')
        self.cur_x = cur_x
        self.cur_y = cur_y
        self.transforms = transforms
        self.to_pil = torchvision.transforms.ToPILImage()

    def __getitem__(self, local_index):
        sample = self.to_pil(self.cur_x[local_index])
        return local_index, self.transforms(sample), self.cur_y[local_index]

    def __len__(self):
        return int(self.cur_x.shape[0])


def _capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def _restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def _validate_output(result):
    candidate_count = result['candidate_count']
    expected_matrix_shape = (candidate_count, len(SNAPSHOT_PERCENTAGES))
    if tuple(result['snapshot_losses'].shape) != expected_matrix_shape:
        raise RuntimeError('invalid trajectory snapshot loss shape')
    if tuple(result['true_label_confidences'].shape) != expected_matrix_shape:
        raise RuntimeError('invalid trajectory true-label confidence shape')
    if tuple(result['base_loss'].shape) != (candidate_count,):
        raise RuntimeError('invalid trajectory base loss shape')
    if tuple(result['labels'].shape) != (candidate_count,):
        raise RuntimeError('invalid trajectory label shape')
    if tuple(result['local_indices'].shape) != (candidate_count,):
        raise RuntimeError('invalid trajectory local-index shape')
    if tuple(result['global_sample_ids'].shape) != (candidate_count,):
        raise RuntimeError('invalid trajectory global-sample-ID shape')
    expected_local_indices = torch.arange(candidate_count, dtype=torch.long)
    if not torch.equal(result['local_indices'], expected_local_indices):
        raise RuntimeError('trajectory local indices are missing, duplicated, or out of order')
    expected_global_ids = expected_local_indices + int(result['global_sample_ids'][0]) \
        if candidate_count else expected_local_indices
    if not torch.equal(result['global_sample_ids'], expected_global_ids):
        raise RuntimeError('trajectory global sample IDs are not unique and continuous')
    for key, value in result.items():
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu':
                raise RuntimeError('trajectory output tensor {} is not on CPU'.format(key))
            if value.requires_grad:
                raise RuntimeError('trajectory output tensor {} requires gradients'.format(key))


def observe_snapshot_trajectories(task_id, cur_x, cur_y, snapshots, model_params, transforms,
                                  use_cuda, base_quantile, eval_batch_size, id_bias, output_path):
    if set(snapshots.keys()) != set(SNAPSHOT_PERCENTAGES):
        raise RuntimeError(
            'trajectory observer requires snapshot keys exactly {}; got {}'.format(
                list(SNAPSHOT_PERCENTAGES), sorted(snapshots.keys())
            )
        )
    if not 0.0 <= base_quantile <= 1.0:
        raise ValueError('trajectory base_quantile must be between 0.0 and 1.0 inclusive')
    if eval_batch_size <= 0:
        raise ValueError('trajectory eval_batch_size must be greater than 0')

    rng_state = _capture_rng_state()
    eval_model = None
    try:
        dataset = SnapshotTrajectoryDataset(cur_x=cur_x, cur_y=cur_y, transforms=transforms)
        candidate_count = len(dataset)
        if candidate_count == 0:
            raise ValueError('trajectory candidate pool must not be empty')
        data_loader = DataLoader(
            dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False
        )
        device = torch.device('cuda') if use_cuda else torch.device('cpu')
        eval_model = utils.build_model(model_params=model_params)
        eval_model.to(device)
        eval_model.eval()

        snapshot_losses = torch.empty(
            (candidate_count, len(SNAPSHOT_PERCENTAGES)), dtype=torch.float32
        )
        true_label_confidences = torch.empty_like(snapshot_losses)
        expected_labels = cur_y.detach().to(device='cpu', dtype=torch.long).clone()

        print(
            '[TRVG-TRAJECTORY-CONFIG] task={} candidates={} snapshots={} quantile={} batch_size={}'.format(
                task_id, candidate_count, list(SNAPSHOT_PERCENTAGES), base_quantile, eval_batch_size
            )
        )
        with torch.no_grad():
            for column, percentage in enumerate(SNAPSHOT_PERCENTAGES):
                eval_model.load_state_dict(snapshots[percentage], strict=True)
                eval_model.eval()
                seen = torch.zeros(candidate_count, dtype=torch.bool)
                for local_indices, inputs, labels in data_loader:
                    local_indices = local_indices.to(dtype=torch.long)
                    if local_indices.ndim != 1:
                        raise RuntimeError('trajectory local indices must be one-dimensional')
                    if bool(seen[local_indices].any()):
                        raise RuntimeError('duplicate trajectory local index')
                    labels_cpu = labels.to(device='cpu', dtype=torch.long)
                    if not torch.equal(labels_cpu, expected_labels[local_indices]):
                        raise RuntimeError('trajectory labels do not match candidate row order')
                    inputs = inputs.to(device)
                    labels = labels.to(device=device, dtype=torch.long)
                    logits = eval_model(inputs)
                    losses = F.cross_entropy(logits, labels, reduction='none')
                    probabilities = torch.softmax(logits, dim=1)
                    confidences = probabilities.gather(
                        dim=1, index=labels.unsqueeze(1)
                    ).squeeze(1)
                    snapshot_losses[local_indices, column] = losses.detach().cpu()
                    true_label_confidences[local_indices, column] = confidences.detach().cpu()
                    seen[local_indices] = True
                if not bool(seen.all()):
                    raise RuntimeError(
                        'trajectory snapshot {} did not observe every candidate exactly once'.format(
                            percentage
                        )
                    )

        local_indices = torch.arange(candidate_count, dtype=torch.long)
        global_sample_ids = local_indices + int(id_bias)
        base_loss = torch.quantile(
            snapshot_losses,
            q=float(base_quantile),
            dim=1,
            interpolation='linear'
        )
        result = {
            'task_id': int(task_id),
            'candidate_count': int(candidate_count),
            'snapshot_percentages': torch.tensor(SNAPSHOT_PERCENTAGES, dtype=torch.long),
            'local_indices': local_indices,
            'global_sample_ids': global_sample_ids,
            'labels': expected_labels,
            'snapshot_losses': snapshot_losses,
            'true_label_confidences': true_label_confidences,
            'base_quantile': float(base_quantile),
            'base_loss': base_loss
        }
        _validate_output(result)
        if int(global_sample_ids[0]) != int(id_bias):
            raise RuntimeError('trajectory first global sample ID does not match buffer id_bias')
        if int(global_sample_ids[-1]) != int(id_bias) + candidate_count - 1:
            raise RuntimeError('trajectory last global sample ID does not match buffer id_bias range')

        output_dir = os.path.dirname(output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        torch.save(result, output_path)
        print(
            '[TRVG-TRAJECTORY] task={} candidates={} loss_shape={} confidence_shape={} '
            'base_min={:.8f} base_mean={:.8f} base_max={:.8f} path={}'.format(
                task_id,
                candidate_count,
                tuple(snapshot_losses.shape),
                tuple(true_label_confidences.shape),
                float(base_loss.min()),
                float(base_loss.mean()),
                float(base_loss.max()),
                output_path
            )
        )
        return result
    finally:
        if eval_model is not None:
            del eval_model
        _restore_rng_state(rng_state)
