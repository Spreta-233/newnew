# -*-coding:utf8-*-

import math
import os

import torch


CONFIDENCE_EPSILON = 1e-12
_VALIDATION_TOLERANCE = 1e-6


def parse_enabled_task_numbers(task_spec, total_task_count):
    if not isinstance(task_spec, str):
        raise TypeError('trvg_confidence_gate_tasks must be a string')
    if type(total_task_count) is not int or total_task_count <= 0:
        raise ValueError('total_task_count must be a positive integer')
    stripped = task_spec.strip()
    if not stripped:
        raise ValueError('trvg_confidence_gate_tasks must not be empty')
    lowered = stripped.lower()
    if lowered == 'all':
        return set(range(total_task_count))
    if lowered == 'none':
        return set()

    tokens = stripped.split(',')
    if any(not token.strip() for token in tokens):
        raise ValueError('trvg_confidence_gate_tasks contains an empty task token')
    if any(token.strip().lower() in ('all', 'none') for token in tokens):
        raise ValueError(
            'trvg_confidence_gate_tasks all/none cannot be combined with task numbers'
        )

    user_numbers = []
    for token in tokens:
        value = token.strip()
        if not value.isdigit():
            raise ValueError(
                'trvg_confidence_gate_tasks contains invalid task number: {}'.format(value)
            )
        number = int(value)
        if number < 1 or number > total_task_count:
            raise ValueError(
                'trvg_confidence_gate_tasks task {} is outside valid range 1..{}'.format(
                    number, total_task_count
                )
            )
        if number in user_numbers:
            raise ValueError(
                'trvg_confidence_gate_tasks contains duplicate task number: {}'.format(number)
            )
        user_numbers.append(number)
    return {number - 1 for number in user_numbers}


def validate_confidence_gate_inputs(enabled, save_main_snapshots, trajectory_observer,
                                    use_trajectory_loss, buffer_type, runner_type,
                                    ref_sample_per_task, base_quantile, high_quantile,
                                    gate_threshold):
    base_quantile = float(base_quantile)
    high_quantile = float(high_quantile)
    gate_threshold = float(gate_threshold)
    if not math.isfinite(base_quantile) or not 0.0 <= base_quantile <= 1.0:
        raise ValueError('trajectory_base_quantile must be finite and within [0, 1]')
    if not math.isfinite(high_quantile) or not base_quantile <= high_quantile <= 1.0:
        raise ValueError(
            'trvg_confidence_high_quantile must be finite and within '
            '[trajectory_base_quantile, 1]'
        )
    if not math.isfinite(gate_threshold) or not 0.0 <= gate_threshold < 1.0:
        raise ValueError(
            'trvg_confidence_gate_threshold must be finite and within [0, 1)'
        )
    if not enabled:
        return
    if not save_main_snapshots:
        raise ValueError('trvg_confidence_gate requires save_main_snapshots=1')
    if not trajectory_observer:
        raise ValueError('trvg_confidence_gate requires trajectory_observer=1')
    if not use_trajectory_loss:
        raise ValueError('trvg_confidence_gate requires trvg_use_trajectory_loss=1')
    if buffer_type != 'coreset':
        raise ValueError('trvg_confidence_gate requires buffer_type=coreset')
    if runner_type != 'coreset':
        raise ValueError('trvg_confidence_gate requires runner_type=coreset')
    if int(ref_sample_per_task) != 0:
        raise ValueError('trvg_confidence_gate requires ref_sample_per_task=0')


def is_confidence_gate_enabled_for_task(confidence_params, task_id):
    if confidence_params is None:
        return False
    return bool(
        confidence_params.get('enabled', False)
        and int(task_id) in confidence_params.get('enabled_task_ids', set())
    )


def _require_cpu_finite_tensor(value, name, shape=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError('{} must be a torch tensor'.format(name))
    if value.device.type != 'cpu':
        raise ValueError('{} must be on CPU'.format(name))
    if value.requires_grad:
        raise ValueError('{} must not require gradients'.format(name))
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(
            '{} shape mismatch: expected {}, got {}'.format(
                name, tuple(shape), tuple(value.shape)
            )
        )
    if not bool(torch.isfinite(value).all()):
        raise ValueError('{} contains NaN or Inf'.format(name))


def rowwise_linear_quantile(losses, quantiles):
    if not isinstance(losses, torch.Tensor) or not isinstance(quantiles, torch.Tensor):
        raise TypeError('losses and quantiles must be torch tensors')
    if losses.device.type != 'cpu' or quantiles.device.type != 'cpu':
        raise ValueError('rowwise_linear_quantile requires CPU tensors')
    if losses.requires_grad or quantiles.requires_grad:
        raise ValueError('rowwise_linear_quantile inputs must not require gradients')
    if losses.ndim != 2:
        raise ValueError('losses must have shape (N, S)')
    if quantiles.ndim != 1 or quantiles.shape[0] != losses.shape[0]:
        raise ValueError('quantiles must have shape (N,)')
    if losses.shape[1] < 1:
        raise ValueError('losses must contain at least one snapshot per row')
    if not losses.is_floating_point() or not quantiles.is_floating_point():
        raise TypeError('losses and quantiles must use floating-point dtypes')
    if not bool(torch.isfinite(losses).all()) or not bool(torch.isfinite(quantiles).all()):
        raise ValueError('losses and quantiles must be finite')
    if bool(((quantiles < 0.0) | (quantiles > 1.0)).any()):
        raise ValueError('quantiles must be within [0, 1]')

    sorted_losses = torch.sort(losses.detach(), dim=1).values
    q = quantiles.detach().to(dtype=losses.dtype)
    positions = q * (losses.shape[1] - 1)
    lower_indices = torch.floor(positions).to(dtype=torch.long)
    upper_indices = torch.ceil(positions).to(dtype=torch.long)
    weights = positions - lower_indices.to(dtype=positions.dtype)
    lower = sorted_losses.gather(1, lower_indices.unsqueeze(1)).squeeze(1)
    upper = sorted_losses.gather(1, upper_indices.unsqueeze(1)).squeeze(1)
    result = (1.0 - weights) * lower + weights * upper
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError('rowwise linear quantile produced NaN or Inf')
    return result.detach()


def _clone_cpu(value, dtype=None):
    if dtype is None:
        return value.detach().cpu().clone()
    return value.detach().to(device='cpu', dtype=dtype).clone()


def compute_confidence_gate(observer, high_quantile, gate_threshold,
                            epsilon=CONFIDENCE_EPSILON):
    if not isinstance(observer, dict):
        raise TypeError('trajectory observer must be a dictionary')
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError('confidence epsilon must be finite and greater than 0')
    candidate_count = int(observer.get('candidate_count', -1))
    if candidate_count <= 0:
        raise ValueError('confidence gate candidate pool must not be empty')
    task_id = int(observer.get('task_id', -1))
    if task_id < 0:
        raise ValueError('confidence gate task_id must be non-negative')

    required_keys = (
        'snapshot_percentages', 'global_sample_ids', 'labels', 'snapshot_losses',
        'true_label_confidences', 'base_quantile', 'base_loss'
    )
    missing_keys = [key for key in required_keys if key not in observer]
    if missing_keys:
        raise KeyError('trajectory observer is missing keys: {}'.format(missing_keys))

    snapshot_losses = observer['snapshot_losses']
    if not isinstance(snapshot_losses, torch.Tensor) or snapshot_losses.ndim != 2:
        raise TypeError('snapshot_losses must be a torch tensor with shape (N, S)')
    snapshot_count = int(snapshot_losses.shape[1])
    if snapshot_count < 1:
        raise ValueError('confidence gate requires at least one snapshot')
    matrix_shape = (candidate_count, snapshot_count)
    _require_cpu_finite_tensor(snapshot_losses, 'snapshot_losses', matrix_shape)
    if not snapshot_losses.is_floating_point():
        raise TypeError('snapshot_losses must use a floating-point dtype')
    if bool((snapshot_losses < 0.0).any()):
        raise ValueError('snapshot_losses must be non-negative')

    confidences = observer['true_label_confidences']
    _require_cpu_finite_tensor(confidences, 'true_label_confidences', matrix_shape)
    if not confidences.is_floating_point():
        raise TypeError('true_label_confidences must use a floating-point dtype')
    if bool(((confidences < 0.0) | (confidences > 1.0)).any()):
        raise ValueError('true_label_confidences must be within [0, 1]')

    global_sample_ids = observer['global_sample_ids']
    labels = observer['labels']
    base_loss = observer['base_loss']
    _require_cpu_finite_tensor(global_sample_ids, 'global_sample_ids', (candidate_count,))
    _require_cpu_finite_tensor(labels, 'labels', (candidate_count,))
    _require_cpu_finite_tensor(base_loss, 'base_loss', (candidate_count,))
    if global_sample_ids.dtype != torch.long or labels.dtype != torch.long:
        raise TypeError('global_sample_ids and labels must use torch.long')
    if not base_loss.is_floating_point():
        raise TypeError('base_loss must use a floating-point dtype')
    if bool((base_loss < 0.0).any()):
        raise ValueError('base_loss must be non-negative')
    if int(torch.unique(global_sample_ids).numel()) != candidate_count:
        raise ValueError('global_sample_ids must be complete and unique')

    snapshot_percentages = observer['snapshot_percentages']
    _require_cpu_finite_tensor(
        snapshot_percentages, 'snapshot_percentages', (snapshot_count,)
    )
    base_quantile = float(observer['base_quantile'])
    validate_confidence_gate_inputs(
        enabled=False,
        save_main_snapshots=True,
        trajectory_observer=True,
        use_trajectory_loss=True,
        buffer_type='coreset',
        runner_type='coreset',
        ref_sample_per_task=0,
        base_quantile=base_quantile,
        high_quantile=high_quantile,
        gate_threshold=gate_threshold
    )
    high_quantile = float(high_quantile)
    gate_threshold = float(gate_threshold)

    with torch.no_grad():
        losses = _clone_cpu(snapshot_losses)
        confidence_values = _clone_cpu(confidences)
        original_base_loss = _clone_cpu(base_loss)
        alpha_values = torch.full(
            (candidate_count,), base_quantile, dtype=losses.dtype
        )
        recomputed_base_loss = rowwise_linear_quantile(losses, alpha_values)
        if not torch.allclose(
                recomputed_base_loss, original_base_loss,
                rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
            raise ValueError('observer base_loss does not match snapshot loss base quantile')

        mean_confidence = confidence_values.mean(dim=1)
        clipped_mean_confidence = torch.clamp(mean_confidence, min=epsilon, max=1.0)
        log_low_confidence = -torch.log(clipped_mean_confidence)
        score_min = log_low_confidence.min()
        score_max = log_low_confidence.max()
        score_range = score_max - score_min
        if float(score_range) <= epsilon:
            normalized_score = torch.zeros_like(log_low_confidence)
        else:
            normalized_score = (log_low_confidence - score_min) / score_range
        gate_strength = torch.clamp(
            (normalized_score - gate_threshold) / (1.0 - gate_threshold),
            min=0.0,
            max=1.0
        )
        effective_quantile = (
            base_quantile + gate_strength * (high_quantile - base_quantile)
        )
        high_quantiles = torch.full(
            (candidate_count,), high_quantile, dtype=losses.dtype
        )
        high_loss = rowwise_linear_quantile(losses, high_quantiles)
        if high_quantile == base_quantile:
            adjusted_loss = original_base_loss.clone()
        else:
            adjusted_loss = rowwise_linear_quantile(losses, effective_quantile)
            adjusted_loss = torch.where(
                gate_strength == 0.0, original_base_loss, adjusted_loss
            )

        if bool((original_base_loss - high_loss > _VALIDATION_TOLERANCE).any()):
            raise RuntimeError('confidence high loss is below observer base loss')
        if bool((original_base_loss - adjusted_loss > _VALIDATION_TOLERANCE).any()):
            raise RuntimeError('confidence adjusted loss is below observer base loss')
        if bool((adjusted_loss - high_loss > _VALIDATION_TOLERANCE).any()):
            raise RuntimeError('confidence adjusted loss exceeds high loss')
        adjusted_loss = torch.maximum(adjusted_loss, original_base_loss)
        adjusted_loss = torch.minimum(adjusted_loss, high_loss)
        adjustment_delta = adjusted_loss - original_base_loss
        adjustment_delta = torch.clamp(adjustment_delta, min=0.0)
        adjusted_loss = original_base_loss + adjustment_delta
        shifted_mask = adjustment_delta > epsilon

    result = {
        'task_id': task_id,
        'candidate_count': candidate_count,
        'snapshot_percentages': _clone_cpu(snapshot_percentages),
        'global_sample_ids': _clone_cpu(global_sample_ids, dtype=torch.long),
        'labels': _clone_cpu(labels, dtype=torch.long),
        'base_quantile': base_quantile,
        'high_quantile': high_quantile,
        'gate_threshold': gate_threshold,
        'epsilon': epsilon,
        'mean_true_label_confidence': mean_confidence.detach().clone(),
        'log_low_confidence_score': log_low_confidence.detach().clone(),
        'normalized_log_low_confidence': normalized_score.detach().clone(),
        'confidence_gate_strength': gate_strength.detach().clone(),
        'effective_quantile': effective_quantile.detach().clone(),
        'base_loss': original_base_loss,
        'high_loss': high_loss.detach().clone(),
        'confidence_adjusted_loss': adjusted_loss.detach().clone(),
        'adjustment_delta': adjustment_delta.detach().clone(),
        'shifted_mask': shifted_mask.detach().clone(),
        'shifted_count': int(shifted_mask.sum().item())
    }
    validate_confidence_gate_result(result)
    return result


def validate_confidence_gate_result(result):
    if not isinstance(result, dict):
        raise TypeError('confidence gate result must be a dictionary')
    candidate_count = int(result.get('candidate_count', -1))
    if candidate_count <= 0:
        raise ValueError('confidence gate result candidate_count must be positive')
    vector_keys = (
        'global_sample_ids', 'labels', 'mean_true_label_confidence',
        'log_low_confidence_score', 'normalized_log_low_confidence',
        'confidence_gate_strength', 'effective_quantile', 'base_loss', 'high_loss',
        'confidence_adjusted_loss', 'adjustment_delta', 'shifted_mask'
    )
    for key in vector_keys:
        _require_cpu_finite_tensor(result.get(key), key, (candidate_count,))

    alpha = float(result['base_quantile'])
    beta = float(result['high_quantile'])
    threshold = float(result['gate_threshold'])
    validate_confidence_gate_inputs(
        enabled=False,
        save_main_snapshots=True,
        trajectory_observer=True,
        use_trajectory_loss=True,
        buffer_type='coreset',
        runner_type='coreset',
        ref_sample_per_task=0,
        base_quantile=alpha,
        high_quantile=beta,
        gate_threshold=threshold
    )
    mean_confidence = result['mean_true_label_confidence']
    log_score = result['log_low_confidence_score']
    normalized = result['normalized_log_low_confidence']
    gate = result['confidence_gate_strength']
    effective_quantile = result['effective_quantile']
    base_loss = result['base_loss']
    high_loss = result['high_loss']
    adjusted_loss = result['confidence_adjusted_loss']
    delta = result['adjustment_delta']
    shifted_mask = result['shifted_mask']
    if bool(((mean_confidence < 0.0) | (mean_confidence > 1.0)).any()):
        raise ValueError('mean confidence is outside [0, 1]')
    if bool((log_score < 0.0).any()):
        raise ValueError('log low-confidence score must be non-negative')
    for name, value in (('normalized score', normalized), ('gate strength', gate)):
        if bool(((value < 0.0) | (value > 1.0)).any()):
            raise ValueError('{} is outside [0, 1]'.format(name))
    if bool(((effective_quantile < alpha) | (effective_quantile > beta)).any()):
        raise ValueError('effective quantile is outside [alpha, beta]')
    if bool((adjusted_loss + _VALIDATION_TOLERANCE < base_loss).any()):
        raise ValueError('confidence adjusted loss is below base loss')
    if bool((adjusted_loss > high_loss + _VALIDATION_TOLERANCE).any()):
        raise ValueError('confidence adjusted loss exceeds high loss')
    if bool((delta < 0.0).any()):
        raise ValueError('confidence adjustment delta must be non-negative')
    if not torch.allclose(
            delta, adjusted_loss - base_loss,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('confidence adjustment delta does not equal adjusted minus base')
    expected_shifted_mask = delta > float(result['epsilon'])
    if shifted_mask.dtype != torch.bool or not torch.equal(
            shifted_mask, expected_shifted_mask):
        raise ValueError('confidence shifted mask does not match adjustment delta')
    if int(result['shifted_count']) != int(shifted_mask.sum().item()):
        raise ValueError('confidence shifted count does not match shifted mask')
    for key, value in result.items():
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu' or value.requires_grad:
                raise ValueError('{} must be a detached CPU tensor'.format(key))
            if value.dtype != torch.bool and not bool(torch.isfinite(value).all()):
                raise ValueError('{} contains NaN or Inf'.format(key))


def atomic_save_confidence_audit(audit, output_path):
    validate_confidence_gate_result(audit)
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
