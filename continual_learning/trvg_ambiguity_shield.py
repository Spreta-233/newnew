# -*-coding:utf8-*-

import math
import os

import torch

from continual_learning import trvg_confidence_gate


CAS_EPSILON = 1e-12
_VALIDATION_TOLERANCE = 1e-6


def parse_enabled_task_numbers(task_spec, total_task_count):
    if not isinstance(task_spec, str):
        raise TypeError('trvg_cas_tasks must be a string')
    if type(total_task_count) is not int or total_task_count <= 0:
        raise ValueError('total_task_count must be a positive integer')
    stripped = task_spec.strip()
    if not stripped:
        raise ValueError('trvg_cas_tasks must not be empty')
    lowered = stripped.lower()
    if lowered == 'all':
        return set(range(total_task_count))
    if lowered == 'none':
        return set()

    tokens = stripped.split(',')
    if any(not token.strip() for token in tokens):
        raise ValueError('trvg_cas_tasks contains an empty task token')
    if any(token.strip().lower() in ('all', 'none') for token in tokens):
        raise ValueError('trvg_cas_tasks all/none cannot be combined with task numbers')

    user_numbers = []
    for token in tokens:
        value = token.strip()
        if not value.isdigit():
            raise ValueError(
                'trvg_cas_tasks contains invalid task number: {}'.format(value)
            )
        number = int(value)
        if number < 1 or number > total_task_count:
            raise ValueError(
                'trvg_cas_tasks task {} is outside valid range 1..{}'.format(
                    number, total_task_count
                )
            )
        if number in user_numbers:
            raise ValueError(
                'trvg_cas_tasks contains duplicate task number: {}'.format(number)
            )
        user_numbers.append(number)
    return {number - 1 for number in user_numbers}


def validate_cas_inputs(enabled, confidence_enabled, save_main_snapshots,
                        trajectory_observer, use_trajectory_loss, buffer_type,
                        runner_type, ref_sample_per_task, tail_quantile,
                        shield_strength, cas_task_ids=None,
                        confidence_task_ids=None):
    tail_quantile = float(tail_quantile)
    shield_strength = float(shield_strength)
    if not math.isfinite(tail_quantile) or not 0.0 <= tail_quantile < 1.0:
        raise ValueError('trvg_cas_tail_quantile must be finite and within [0, 1)')
    if not math.isfinite(shield_strength) or not 0.0 <= shield_strength <= 1.0:
        raise ValueError('trvg_cas_shield_strength must be finite and within [0, 1]')
    if not enabled:
        return
    if not confidence_enabled:
        raise ValueError('trvg_cas requires trvg_confidence_gate=1')
    if not save_main_snapshots:
        raise ValueError('trvg_cas requires save_main_snapshots=1')
    if not trajectory_observer:
        raise ValueError('trvg_cas requires trajectory_observer=1')
    if not use_trajectory_loss:
        raise ValueError('trvg_cas requires trvg_use_trajectory_loss=1')
    if buffer_type != 'coreset':
        raise ValueError('trvg_cas requires buffer_type=coreset')
    if runner_type != 'coreset':
        raise ValueError('trvg_cas requires runner_type=coreset')
    if int(ref_sample_per_task) != 0:
        raise ValueError('trvg_cas requires ref_sample_per_task=0')
    if cas_task_ids is not None or confidence_task_ids is not None:
        if cas_task_ids is None or confidence_task_ids is None:
            raise ValueError('CAS and Confidence task IDs must be validated together')
        cas_ids = set(cas_task_ids)
        confidence_ids = set(confidence_task_ids)
        if not cas_ids.issubset(confidence_ids):
            extra_ids = sorted(task_id + 1 for task_id in cas_ids - confidence_ids)
            raise ValueError(
                'trvg_cas_tasks must be a subset of '
                'trvg_confidence_gate_tasks; extra task numbers: {}'.format(extra_ids)
            )


def is_cas_enabled_for_task(cas_params, task_id):
    if cas_params is None:
        return False
    return bool(
        cas_params.get('enabled', False)
        and int(task_id) in cas_params.get('enabled_task_ids', set())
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


def _clone_cpu(value, dtype=None):
    if dtype is None:
        return value.detach().cpu().clone()
    return value.detach().to(device='cpu', dtype=dtype).clone()


def average_percentile_rank(values):
    if not isinstance(values, torch.Tensor):
        raise TypeError('percentile rank values must be a torch tensor')
    if values.device.type != 'cpu':
        raise ValueError('percentile rank values must be on CPU')
    if values.requires_grad:
        raise ValueError('percentile rank values must not require gradients')
    if values.ndim != 1:
        raise ValueError('percentile rank values must have shape (N,)')
    if not values.is_floating_point():
        raise TypeError('percentile rank values must use a floating-point dtype')
    if values.numel() < 1:
        raise ValueError('percentile rank values must not be empty')
    if not bool(torch.isfinite(values).all()):
        raise ValueError('percentile rank values contain NaN or Inf')

    detached_values = values.detach()
    count = int(detached_values.numel())
    if count == 1:
        return torch.zeros_like(detached_values)

    sorted_values, sorted_indices = torch.sort(detached_values)
    _, tie_counts = torch.unique_consecutive(sorted_values, return_counts=True)
    tie_ends = torch.cumsum(tie_counts, dim=0) - 1
    tie_starts = tie_ends - tie_counts + 1
    average_positions = (
        tie_starts.to(dtype=detached_values.dtype)
        + tie_ends.to(dtype=detached_values.dtype)
    ) / 2.0
    sorted_ranks = torch.repeat_interleave(average_positions, tie_counts)
    sorted_ranks = sorted_ranks / float(count - 1)
    ranks = torch.empty_like(detached_values)
    ranks.scatter_(0, sorted_indices, sorted_ranks)
    return ranks.detach()


def _validate_observer_and_confidence(observer, confidence_result):
    if not isinstance(observer, dict):
        raise TypeError('trajectory observer must be a dictionary')
    trvg_confidence_gate.validate_confidence_gate_result(confidence_result)
    candidate_count = int(observer.get('candidate_count', -1))
    if candidate_count <= 0:
        raise ValueError('CAS candidate pool must not be empty')
    task_id = int(observer.get('task_id', -1))
    if task_id < 0:
        raise ValueError('CAS task_id must be non-negative')
    if int(confidence_result['task_id']) != task_id:
        raise ValueError('CAS observer and Confidence task IDs do not match')
    if int(confidence_result['candidate_count']) != candidate_count:
        raise ValueError('CAS observer and Confidence candidate counts do not match')

    required_keys = (
        'snapshot_percentages', 'global_sample_ids', 'labels', 'snapshot_losses',
        'true_label_confidences', 'base_quantile', 'base_loss'
    )
    missing_keys = [key for key in required_keys if key not in observer]
    if missing_keys:
        raise KeyError('trajectory observer is missing keys: {}'.format(missing_keys))
    snapshot_losses = observer['snapshot_losses']
    confidences = observer['true_label_confidences']
    if not isinstance(snapshot_losses, torch.Tensor) or snapshot_losses.ndim != 2:
        raise TypeError('snapshot_losses must be a torch tensor with shape (N, S)')
    snapshot_count = int(snapshot_losses.shape[1])
    if snapshot_count < 1:
        raise ValueError('CAS requires at least one snapshot')
    matrix_shape = (candidate_count, snapshot_count)
    _require_cpu_finite_tensor(snapshot_losses, 'snapshot_losses', matrix_shape)
    _require_cpu_finite_tensor(confidences, 'true_label_confidences', matrix_shape)
    if not snapshot_losses.is_floating_point() or not confidences.is_floating_point():
        raise TypeError('CAS snapshot losses and confidences must be floating-point')
    if bool((snapshot_losses < 0.0).any()):
        raise ValueError('snapshot_losses must be non-negative')
    if bool(((confidences < 0.0) | (confidences > 1.0)).any()):
        raise ValueError('true_label_confidences must be within [0, 1]')

    vector_keys = ('global_sample_ids', 'labels', 'base_loss')
    for key in vector_keys:
        _require_cpu_finite_tensor(observer[key], key, (candidate_count,))
    if observer['global_sample_ids'].dtype != torch.long or \
            observer['labels'].dtype != torch.long:
        raise TypeError('global_sample_ids and labels must use torch.long')
    if not observer['base_loss'].is_floating_point():
        raise TypeError('base_loss must use a floating-point dtype')
    _require_cpu_finite_tensor(
        observer['snapshot_percentages'],
        'snapshot_percentages',
        (snapshot_count,)
    )
    if not torch.equal(
            observer['snapshot_percentages'],
            confidence_result['snapshot_percentages']):
        raise ValueError('CAS observer and Confidence snapshot percentages do not match')
    if not torch.equal(
            observer['global_sample_ids'], confidence_result['global_sample_ids']):
        raise ValueError('CAS observer and Confidence global sample IDs do not match')
    if not torch.equal(observer['labels'], confidence_result['labels']):
        raise ValueError('CAS observer and Confidence labels do not match')
    if not torch.equal(observer['base_loss'], confidence_result['base_loss']):
        raise ValueError('CAS Confidence result changed observer base loss')
    if float(observer['base_quantile']) != float(confidence_result['base_quantile']):
        raise ValueError('CAS observer and Confidence base quantiles do not match')
    expected_mean = confidences.mean(dim=1)
    if not torch.allclose(
            confidence_result['mean_true_label_confidence'],
            expected_mean,
            rtol=_VALIDATION_TOLERANCE,
            atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS Confidence mean does not match the raw observer')
    return task_id, candidate_count, snapshot_count


def compute_ambiguity_shield(observer, confidence_result, tail_quantile,
                             shield_strength, epsilon=CAS_EPSILON):
    task_id, candidate_count, _ = _validate_observer_and_confidence(
        observer, confidence_result
    )
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError('CAS epsilon must be finite and greater than 0')
    validate_cas_inputs(
        enabled=False,
        confidence_enabled=True,
        save_main_snapshots=True,
        trajectory_observer=True,
        use_trajectory_loss=True,
        buffer_type='coreset',
        runner_type='coreset',
        ref_sample_per_task=0,
        tail_quantile=tail_quantile,
        shield_strength=shield_strength
    )
    tail_quantile = float(tail_quantile)
    shield_strength = float(shield_strength)

    with torch.no_grad():
        confidence_values = _clone_cpu(observer['true_label_confidences'])
        snapshot_losses = _clone_cpu(observer['snapshot_losses'])
        mean_confidence = confidence_values.mean(dim=1)
        variability = torch.std(confidence_values, dim=1, unbiased=False)
        percentile_rank = average_percentile_rank(variability)
        tail_activation = torch.clamp(
            (percentile_rank - tail_quantile) / (1.0 - tail_quantile),
            min=0.0,
            max=1.0
        )
        shield_multiplier = 1.0 - shield_strength * tail_activation

        confidence_gate = _clone_cpu(
            confidence_result['confidence_gate_strength']
        )
        protected_gate = confidence_gate * shield_multiplier
        inactive_mask = (
            (tail_activation == 0.0)
            | (confidence_gate == 0.0)
            | (shield_strength == 0.0)
        )
        protected_gate = torch.where(
            inactive_mask, confidence_gate, protected_gate
        )

        alpha = float(confidence_result['base_quantile'])
        beta = float(confidence_result['high_quantile'])
        confidence_quantile = _clone_cpu(confidence_result['effective_quantile'])
        computed_cas_quantile = alpha + protected_gate * (beta - alpha)
        cas_quantile = torch.where(
            inactive_mask, confidence_quantile, computed_cas_quantile
        )

        base_loss = _clone_cpu(confidence_result['base_loss'])
        high_loss = _clone_cpu(confidence_result['high_loss'])
        confidence_loss = _clone_cpu(
            confidence_result['confidence_adjusted_loss']
        )
        recomputed_cas_loss = trvg_confidence_gate.rowwise_linear_quantile(
            snapshot_losses, cas_quantile
        )
        cas_loss = torch.where(
            inactive_mask, confidence_loss, recomputed_cas_loss
        )
        if bool((base_loss - cas_loss > _VALIDATION_TOLERANCE).any()):
            raise RuntimeError('CAS adjusted loss is below base loss')
        if bool((cas_loss - confidence_loss > _VALIDATION_TOLERANCE).any()):
            raise RuntimeError('CAS adjusted loss exceeds Confidence adjusted loss')
        cas_loss = torch.maximum(cas_loss, base_loss)
        cas_loss = torch.minimum(cas_loss, confidence_loss)
        cas_loss = torch.where(inactive_mask, confidence_loss, cas_loss)

        confidence_delta = _clone_cpu(confidence_result['adjustment_delta'])
        cas_delta = torch.clamp(cas_loss - base_loss, min=0.0)
        cas_loss = base_loss + cas_delta
        cas_loss = torch.where(inactive_mask, confidence_loss, cas_loss)
        cas_delta = torch.where(inactive_mask, confidence_delta, cas_loss - base_loss)
        recovery = torch.clamp(confidence_loss - cas_loss, min=0.0)
        recovery = torch.where(
            inactive_mask, torch.zeros_like(recovery), recovery
        )
        tail_mask = percentile_rank > tail_quantile
        shielded_mask = recovery > epsilon

    result = {
        'task_id': task_id,
        'candidate_count': candidate_count,
        'snapshot_percentages': _clone_cpu(observer['snapshot_percentages']),
        'global_sample_ids': _clone_cpu(
            observer['global_sample_ids'], dtype=torch.long
        ),
        'labels': _clone_cpu(observer['labels'], dtype=torch.long),
        'base_quantile': alpha,
        'high_quantile': beta,
        'tail_quantile': tail_quantile,
        'shield_strength': shield_strength,
        'epsilon': epsilon,
        'mean_true_label_confidence': mean_confidence.detach().clone(),
        'confidence_variability': variability.detach().clone(),
        'variability_percentile_rank': percentile_rank.detach().clone(),
        'tail_activation': tail_activation.detach().clone(),
        'shield_multiplier': shield_multiplier.detach().clone(),
        'confidence_gate_strength': confidence_gate,
        'protected_gate_strength': protected_gate.detach().clone(),
        'confidence_effective_quantile': confidence_quantile,
        'cas_effective_quantile': cas_quantile.detach().clone(),
        'base_loss': base_loss,
        'high_loss': high_loss,
        'confidence_adjusted_loss': confidence_loss,
        'cas_adjusted_loss': cas_loss.detach().clone(),
        'confidence_adjustment_delta': confidence_delta,
        'cas_adjustment_delta': cas_delta.detach().clone(),
        'protection_recovery': recovery.detach().clone(),
        'tail_mask': tail_mask.detach().clone(),
        'shielded_mask': shielded_mask.detach().clone(),
        'tail_count': int(tail_mask.sum().item()),
        'shielded_count': int(shielded_mask.sum().item())
    }
    validate_ambiguity_shield_result(result)
    return result


def validate_ambiguity_shield_result(result):
    if not isinstance(result, dict):
        raise TypeError('CAS result must be a dictionary')
    task_id = int(result.get('task_id', -1))
    if task_id < 0:
        raise ValueError('CAS result task_id must be non-negative')
    candidate_count = int(result.get('candidate_count', -1))
    if candidate_count <= 0:
        raise ValueError('CAS result candidate_count must be positive')
    snapshot_percentages = result.get('snapshot_percentages')
    if not isinstance(snapshot_percentages, torch.Tensor) or \
            snapshot_percentages.ndim != 1 or snapshot_percentages.numel() < 1:
        raise ValueError('CAS snapshot_percentages must have shape (S,) with S >= 1')
    _require_cpu_finite_tensor(
        snapshot_percentages,
        'snapshot_percentages',
        (int(snapshot_percentages.numel()),)
    )
    vector_keys = (
        'global_sample_ids', 'labels', 'mean_true_label_confidence',
        'confidence_variability', 'variability_percentile_rank',
        'tail_activation', 'shield_multiplier', 'confidence_gate_strength',
        'protected_gate_strength', 'confidence_effective_quantile',
        'cas_effective_quantile', 'base_loss', 'high_loss',
        'confidence_adjusted_loss', 'cas_adjusted_loss',
        'confidence_adjustment_delta', 'cas_adjustment_delta',
        'protection_recovery', 'tail_mask', 'shielded_mask'
    )
    for key in vector_keys:
        _require_cpu_finite_tensor(result.get(key), key, (candidate_count,))
    if result['global_sample_ids'].dtype != torch.long or \
            result['labels'].dtype != torch.long:
        raise TypeError('CAS global_sample_ids and labels must use torch.long')
    if int(torch.unique(result['global_sample_ids']).numel()) != candidate_count:
        raise ValueError('CAS global_sample_ids must be unique')
    if result['tail_mask'].dtype != torch.bool or \
            result['shielded_mask'].dtype != torch.bool:
        raise TypeError('CAS masks must use torch.bool')

    alpha = float(result['base_quantile'])
    beta = float(result['high_quantile'])
    tail_quantile = float(result['tail_quantile'])
    shield_strength = float(result['shield_strength'])
    epsilon = float(result['epsilon'])
    validate_cas_inputs(
        enabled=False,
        confidence_enabled=True,
        save_main_snapshots=True,
        trajectory_observer=True,
        use_trajectory_loss=True,
        buffer_type='coreset',
        runner_type='coreset',
        ref_sample_per_task=0,
        tail_quantile=tail_quantile,
        shield_strength=shield_strength
    )
    if not math.isfinite(alpha) or not math.isfinite(beta) or not 0.0 <= alpha <= beta <= 1.0:
        raise ValueError('CAS base/high quantiles must be finite and ordered within [0, 1]')
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError('CAS epsilon must be finite and greater than 0')

    variability = result['confidence_variability']
    ranks = result['variability_percentile_rank']
    activation = result['tail_activation']
    multiplier = result['shield_multiplier']
    confidence_gate = result['confidence_gate_strength']
    protected_gate = result['protected_gate_strength']
    confidence_q = result['confidence_effective_quantile']
    cas_q = result['cas_effective_quantile']
    base_loss = result['base_loss']
    high_loss = result['high_loss']
    confidence_loss = result['confidence_adjusted_loss']
    cas_loss = result['cas_adjusted_loss']
    confidence_delta = result['confidence_adjustment_delta']
    cas_delta = result['cas_adjustment_delta']
    recovery = result['protection_recovery']
    tail_mask = result['tail_mask']
    shielded_mask = result['shielded_mask']

    mean_confidence = result['mean_true_label_confidence']
    if bool(((mean_confidence < 0.0) | (mean_confidence > 1.0)).any()):
        raise ValueError('CAS mean true-label confidence is outside [0, 1]')
    if bool((variability < 0.0).any()):
        raise ValueError('CAS confidence variability must be non-negative')
    for name, value in (
            ('variability percentile rank', ranks),
            ('tail activation', activation),
            ('confidence gate', confidence_gate),
            ('protected gate', protected_gate)):
        if bool(((value < 0.0) | (value > 1.0)).any()):
            raise ValueError('{} is outside [0, 1]'.format(name))
    if bool(((multiplier < 1.0 - shield_strength) | (multiplier > 1.0)).any()):
        raise ValueError('CAS shield multiplier is outside its valid bounds')
    if bool((protected_gate > confidence_gate + _VALIDATION_TOLERANCE).any()):
        raise ValueError('CAS protected gate exceeds Confidence gate')
    if bool(((cas_q < alpha) | (cas_q > confidence_q + _VALIDATION_TOLERANCE)).any()):
        raise ValueError('CAS effective quantile is outside [alpha, Confidence q]')
    if bool((confidence_q > beta + _VALIDATION_TOLERANCE).any()):
        raise ValueError('Confidence effective quantile exceeds beta')
    if bool((cas_loss + _VALIDATION_TOLERANCE < base_loss).any()):
        raise ValueError('CAS adjusted loss is below base loss')
    if bool((cas_loss > confidence_loss + _VALIDATION_TOLERANCE).any()):
        raise ValueError('CAS adjusted loss exceeds Confidence adjusted loss')
    if bool((confidence_loss > high_loss + _VALIDATION_TOLERANCE).any()):
        raise ValueError('Confidence adjusted loss exceeds high loss')
    if bool((base_loss < 0.0).any()):
        raise ValueError('CAS base loss must be non-negative')
    if bool((cas_delta < 0.0).any()):
        raise ValueError('CAS adjustment delta must be non-negative')
    if bool((cas_delta > confidence_delta + _VALIDATION_TOLERANCE).any()):
        raise ValueError('CAS adjustment delta exceeds Confidence adjustment delta')
    if bool((recovery < 0.0).any()):
        raise ValueError('CAS protection recovery must be non-negative')

    expected_activation = torch.clamp(
        (ranks - tail_quantile) / (1.0 - tail_quantile), 0.0, 1.0
    )
    expected_multiplier = 1.0 - shield_strength * activation
    expected_protected_gate = confidence_gate * multiplier
    expected_cas_q = alpha + protected_gate * (beta - alpha)
    if not torch.allclose(
            activation, expected_activation,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS tail activation does not match percentile rank')
    if not torch.allclose(
            multiplier, expected_multiplier,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS shield multiplier does not match tail activation')
    if not torch.allclose(
            protected_gate, expected_protected_gate,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS protected gate does not match its formula')
    if not torch.allclose(
            cas_q, expected_cas_q,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS effective quantile does not match protected gate')
    if not torch.allclose(
            confidence_delta, confidence_loss - base_loss,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('Confidence adjustment delta is inconsistent')
    if not torch.allclose(
            cas_delta, cas_loss - base_loss,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS adjustment delta is inconsistent')
    if not torch.allclose(
            recovery, confidence_loss - cas_loss,
            rtol=_VALIDATION_TOLERANCE, atol=_VALIDATION_TOLERANCE):
        raise ValueError('CAS recovery does not equal Confidence loss minus CAS loss')

    expected_tail_mask = ranks > tail_quantile
    expected_shielded_mask = recovery > epsilon
    if tail_mask.dtype != torch.bool or not torch.equal(tail_mask, expected_tail_mask):
        raise ValueError('CAS tail mask does not match percentile rank')
    if shielded_mask.dtype != torch.bool or not torch.equal(
            shielded_mask, expected_shielded_mask):
        raise ValueError('CAS shielded mask does not match recovery')
    if int(result['tail_count']) != int(tail_mask.sum().item()):
        raise ValueError('CAS tail count does not match tail mask')
    if int(result['shielded_count']) != int(shielded_mask.sum().item()):
        raise ValueError('CAS shielded count does not match shielded mask')

    non_tail = ranks <= tail_quantile
    if bool(non_tail.any()):
        if not torch.equal(activation[non_tail], torch.zeros_like(activation[non_tail])):
            raise ValueError('non-tail CAS activation must be exactly zero')
        if not torch.equal(multiplier[non_tail], torch.ones_like(multiplier[non_tail])):
            raise ValueError('non-tail CAS multiplier must be exactly one')
        if not torch.equal(protected_gate[non_tail], confidence_gate[non_tail]):
            raise ValueError('non-tail CAS gate must exactly equal Confidence gate')
        if not torch.equal(cas_q[non_tail], confidence_q[non_tail]):
            raise ValueError('non-tail CAS quantile must exactly equal Confidence quantile')
        if not torch.equal(cas_loss[non_tail], confidence_loss[non_tail]):
            raise ValueError('non-tail CAS loss must exactly equal Confidence loss')
        if not torch.equal(recovery[non_tail], torch.zeros_like(recovery[non_tail])):
            raise ValueError('non-tail CAS recovery must be exactly zero')

    zero_gate = confidence_gate == 0.0
    if bool(zero_gate.any()):
        if not torch.equal(confidence_loss[zero_gate], base_loss[zero_gate]):
            raise ValueError('zero Confidence gate must exactly reuse base loss')
        if not torch.equal(protected_gate[zero_gate], confidence_gate[zero_gate]):
            raise ValueError('zero Confidence gate must remain exactly zero under CAS')
        if not torch.equal(cas_q[zero_gate], confidence_q[zero_gate]):
            raise ValueError('zero-gate CAS quantile must equal Confidence quantile')
        if not torch.equal(cas_loss[zero_gate], confidence_loss[zero_gate]):
            raise ValueError('zero-gate CAS loss must equal Confidence loss')
        if not torch.equal(recovery[zero_gate], torch.zeros_like(recovery[zero_gate])):
            raise ValueError('zero-gate CAS recovery must be exactly zero')

    if shield_strength == 0.0:
        if not torch.equal(protected_gate, confidence_gate):
            raise ValueError('zero-strength CAS gate must equal Confidence gate')
        if not torch.equal(cas_q, confidence_q):
            raise ValueError('zero-strength CAS quantile must equal Confidence quantile')
        if not torch.equal(cas_loss, confidence_loss):
            raise ValueError('zero-strength CAS loss must equal Confidence loss')
        if not torch.equal(recovery, torch.zeros_like(recovery)):
            raise ValueError('zero-strength CAS recovery must be exactly zero')

    for key, value in result.items():
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu' or value.requires_grad:
                raise ValueError('{} must be a detached CPU tensor'.format(key))
            if value.dtype != torch.bool and not bool(torch.isfinite(value).all()):
                raise ValueError('{} contains NaN or Inf'.format(key))


def atomic_save_cas_audit(audit, output_path):
    validate_ambiguity_shield_result(audit)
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
