# -*-coding:utf8-*-

import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F


GRADIENT_EPSILON = 1e-12


def capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def parse_enabled_task_numbers(task_spec, total_task_count):
    if not isinstance(task_spec, str):
        raise TypeError('trvg_grad_replace_tasks must be a string')
    if type(total_task_count) is not int or total_task_count <= 0:
        raise ValueError('total_task_count must be a positive integer')
    stripped = task_spec.strip()
    if not stripped:
        raise ValueError('trvg_grad_replace_tasks must not be empty')
    lowered = stripped.lower()
    if lowered == 'all':
        return set(range(total_task_count))
    if lowered == 'none':
        return set()

    tokens = stripped.split(',')
    if any(not token.strip() for token in tokens):
        raise ValueError('trvg_grad_replace_tasks contains an empty task token')
    if any(token.strip().lower() in ('all', 'none') for token in tokens):
        raise ValueError(
            'trvg_grad_replace_tasks all/none cannot be combined with task numbers'
        )

    user_numbers = []
    for token in tokens:
        value = token.strip()
        if not value.isdigit():
            raise ValueError(
                'trvg_grad_replace_tasks contains invalid task number: {}'.format(value)
            )
        number = int(value)
        if number < 1 or number > total_task_count:
            raise ValueError(
                'trvg_grad_replace_tasks task {} is outside valid range 1..{}'.format(
                    number, total_task_count
                )
            )
        if number in user_numbers:
            raise ValueError(
                'trvg_grad_replace_tasks contains duplicate task number: {}'.format(number)
            )
        user_numbers.append(number)
    return {number - 1 for number in user_numbers}


def is_gradient_replacement_enabled_for_task(gradient_params, selected_task_id):
    if gradient_params is None:
        return False
    return bool(
        gradient_params.get('enabled', False)
        and int(gradient_params.get('observe_n', 0)) > 0
        and int(selected_task_id) in gradient_params.get('enabled_task_ids', set())
    )


def validate_gradient_inputs(enabled, explicit_topk, use_trajectory_loss,
                             save_main_snapshots, trajectory_observer, buffer_type,
                             runner_type, ref_sample_per_task, topk, observe_n,
                             selection_steps, buffer_size, similarity_threshold,
                             rvg_gap_tolerance):
    topk = int(topk)
    observe_n = int(observe_n)
    similarity_threshold = float(similarity_threshold)
    rvg_gap_tolerance = float(rvg_gap_tolerance)
    if topk < 1:
        raise ValueError('trvg_topk must be greater than or equal to 1')
    if observe_n < 0:
        raise ValueError('trvg_observe_n must be greater than or equal to 0')
    if not math.isfinite(similarity_threshold) or not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError('trvg_grad_similarity_threshold must be finite and within [-1, 1]')
    if not math.isfinite(rvg_gap_tolerance) or rvg_gap_tolerance < 0.0:
        raise ValueError('trvg_rvg_gap_tolerance must be finite and greater than or equal to 0')
    if not enabled:
        if observe_n != 0:
            raise ValueError('trvg_grad_replace=0 requires trvg_observe_n=0')
        return
    if not explicit_topk:
        raise ValueError('trvg_grad_replace requires trvg_explicit_topk=1')
    if not use_trajectory_loss:
        raise ValueError('trvg_grad_replace requires trvg_use_trajectory_loss=1')
    if not save_main_snapshots:
        raise ValueError('trvg_grad_replace requires save_main_snapshots=1')
    if not trajectory_observer:
        raise ValueError('trvg_grad_replace requires trajectory_observer=1')
    if buffer_type != 'coreset':
        raise ValueError('trvg_grad_replace requires buffer_type=coreset')
    if runner_type != 'coreset':
        raise ValueError('trvg_grad_replace requires runner_type=coreset')
    if int(ref_sample_per_task) != 0:
        raise ValueError('trvg_grad_replace requires ref_sample_per_task=0')
    if int(selection_steps) <= 0:
        raise ValueError('trvg_grad_replace requires selection_steps greater than 0')
    if topk > int(buffer_size):
        raise ValueError('trvg_grad_replace requires trvg_topk<=buffer_size')


class TransformOutputCapture(object):
    """Transparent wrapper that retains the exact tensors used during RVG ranking."""

    def __init__(self, transform, ordered_ids):
        if transform is None:
            raise ValueError('TransformOutputCapture requires a transform')
        self.transform = transform
        self.ordered_ids = [int(d_id) for d_id in ordered_ids]
        self.position = 0
        self.outputs = {}

    def __call__(self, sample):
        if self.position >= len(self.ordered_ids):
            raise RuntimeError('ranking transform called more often than candidate count')
        output = self.transform(sample)
        d_id = self.ordered_ids[self.position]
        self.position += 1
        if d_id in self.outputs:
            raise RuntimeError('duplicate candidate ID during ranking transform capture')
        if not isinstance(output, torch.Tensor):
            raise TypeError('selection transform must return a torch tensor')
        self.outputs[d_id] = output.detach().clone()
        return output

    def validate_complete(self):
        if self.position != len(self.ordered_ids):
            raise RuntimeError(
                'ranking transform call count mismatch: expected {}, got {}'.format(
                    len(self.ordered_ids), self.position
                )
            )


def compute_per_sample_gradient(model, sample, label):
    if not isinstance(sample, torch.Tensor):
        raise TypeError('gradient sample must be a preprocessed torch tensor')
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise ValueError('selection model has no trainable parameters')
    original_training = bool(model.training)
    rng_state = capture_rng_state()
    try:
        device = named_parameters[0][1].device
        model.eval()
        if sample.ndim == 0:
            raise ValueError('gradient sample must not be scalar')
        input_tensor = sample.unsqueeze(0)
        input_tensor = input_tensor.to(device=device)
        target = torch.tensor([int(label)], dtype=torch.long, device=device)
        with torch.enable_grad():
            loss = F.cross_entropy(model(input_tensor), target)
            gradients = torch.autograd.grad(
                loss,
                [parameter for _, parameter in named_parameters],
                create_graph=False,
                retain_graph=False,
                allow_unused=True
            )
        flat_parts = []
        for (_, parameter), gradient in zip(named_parameters, gradients):
            if gradient is None:
                flat_parts.append(torch.zeros(parameter.numel(), dtype=torch.float32))
            else:
                flat_parts.append(
                    gradient.detach().reshape(-1).to(device='cpu', dtype=torch.float32)
                )
        flat_gradient = torch.cat(flat_parts, dim=0)
        if not bool(torch.isfinite(flat_gradient).all()):
            raise ValueError('per-sample gradient contains NaN or Inf')
        return flat_gradient
    finally:
        model.train(original_training)
        restore_rng_state(rng_state)


def cosine_similarity_safe(candidate_gradient, primary_gradient, epsilon=GRADIENT_EPSILON):
    candidate = candidate_gradient.reshape(-1).to(dtype=torch.float64)
    primary = primary_gradient.reshape(-1).to(dtype=torch.float64)
    if candidate.numel() != primary.numel():
        raise ValueError('gradient vectors must have equal lengths')
    candidate_norm = float(torch.linalg.vector_norm(candidate).item())
    primary_norm = float(torch.linalg.vector_norm(primary).item())
    if candidate_norm <= epsilon or primary_norm <= epsilon:
        return 0.0
    similarity = float(
        (torch.dot(candidate, primary) / (candidate_norm * primary_norm + epsilon)).item()
    )
    if not math.isfinite(similarity):
        raise ValueError('gradient cosine similarity is NaN or Inf')
    return max(-1.0, min(1.0, similarity))


def apply_gradient_replacement(primary_ids, observed_ids, rvg_by_id, gradient_provider,
                               similarity_threshold, rvg_gap_tolerance,
                               epsilon=GRADIENT_EPSILON):
    primary = [int(d_id) for d_id in primary_ids]
    observed = [int(d_id) for d_id in observed_ids]
    if not primary:
        raise ValueError('gradient replacement requires a non-empty primary set')
    if len(set(primary + observed)) != len(primary) + len(observed):
        raise ValueError('primary and observed IDs must be unique and disjoint')
    for d_id in primary + observed:
        if d_id not in rvg_by_id or not math.isfinite(float(rvg_by_id[d_id])):
            raise ValueError('missing or non-finite RVG for ID {}'.format(d_id))

    gradient_cache = {}

    def get_gradient(d_id):
        if d_id not in gradient_cache:
            gradient = gradient_provider(d_id)
            if not isinstance(gradient, torch.Tensor) or gradient.ndim != 1:
                raise TypeError('gradient_provider must return a one-dimensional torch tensor')
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError('gradient for ID {} contains NaN or Inf'.format(d_id))
            gradient_cache[d_id] = gradient.detach().to(device='cpu', dtype=torch.float32)
        return gradient_cache[d_id]

    candidate_records = []
    replacement_count = 0
    try:
        for d_id in primary:
            get_gradient(d_id)
        for candidate_id in observed:
            mutable_id = primary[-1]
            candidate_gradient = get_gradient(candidate_id)
            candidate_norm = float(torch.linalg.vector_norm(
                candidate_gradient.to(dtype=torch.float64)
            ).item())
            similarities = [
                cosine_similarity_safe(candidate_gradient, get_gradient(primary_id), epsilon)
                for primary_id in primary
            ]
            max_similarity = max(similarities)
            candidate_rvg = float(rvg_by_id[candidate_id])
            mutable_rvg = float(rvg_by_id[mutable_id])
            rvg_gap = mutable_rvg - candidate_rvg
            if candidate_norm <= epsilon:
                decision = 'reject_zero_gradient'
            elif max_similarity > float(similarity_threshold):
                decision = 'reject_similarity'
            elif rvg_gap > float(rvg_gap_tolerance):
                decision = 'reject_rvg_gap'
            else:
                decision = 'replace'
                primary[-1] = candidate_id
                replacement_count += 1
            candidate_records.append({
                'candidate_id': candidate_id,
                'mutable_id_before': mutable_id,
                'candidate_rvg': candidate_rvg,
                'mutable_rvg': mutable_rvg,
                'rvg_gap': float(rvg_gap),
                'max_similarity': float(max_similarity),
                'candidate_gradient_norm': float(candidate_norm),
                'decision': decision,
                'replaced': decision == 'replace'
            })
        return primary, candidate_records, replacement_count
    finally:
        gradient_cache.clear()


def atomic_save_audit(audit, output_path):
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    temporary_path = output_path + '.tmp'
    try:
        torch.save(audit, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
