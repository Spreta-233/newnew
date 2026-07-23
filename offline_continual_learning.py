# -*-coding:utf8-*-

import argparse
import os
import numpy as np

import utils
from continual_learning import continual_runner
from continual_learning import trvg_ambiguity_shield
from continual_learning import trvg_confidence_gate
from coreset_selection import trvg_gradient_replacement
from dataset import idataset


def make_selection_params(opts):
    selection_params = {
        'init_size': 0,
        'class_balance': False,
        'only_new_data': True,
        'cur_train_steps': opts.cur_train_steps,
        'cur_train_lr': opts.cur_train_lr,
        'selection_steps': opts.selection_steps,
        'ideal_logit': True,
        'logit_compute_mode': 'end_task',
        'loss_params': {
            'ce_factor': 1.0,
            'mse_factor': opts.slt_mse_factor
        },
        'ref_train_params': {
            'lr': opts.ref_train_lr,
            'epochs': opts.ref_train_epoch,
            'batch_size': 32,
            'eval_batch_size': 20,
            'use_cuda': bool(opts.use_cuda),
            'early_stop': -1,
            'log_steps': 100,
            'opt_type': 'sgd',
            'loss_params': {
                'ce_factor': 1.0,
                'mse_factor': 0.0
            },
            'ref_sample_per_task': opts.ref_sample_per_task  # default 0
        }
    }
    return selection_params


def main(opts):
    if not os.path.exists(opts.local_path):
        os.makedirs(opts.local_path)
    # make data loaders
    model_params, transforms, eval_transforms, task_dic, train_loaders, train_sub_loaders_wo_aug, test_loaders =\
        idataset.get_dataset(
            opts=opts
        )
    enabled_task_ids = trvg_gradient_replacement.parse_enabled_task_numbers(
        task_spec=str(opts.trvg_grad_replace_tasks),
        total_task_count=len(task_dic)
    )
    parsed_confidence_task_ids = trvg_confidence_gate.parse_enabled_task_numbers(
        task_spec=str(opts.trvg_confidence_gate_tasks),
        total_task_count=len(task_dic)
    )
    parsed_cas_task_ids = trvg_ambiguity_shield.parse_enabled_task_numbers(
        task_spec=str(opts.trvg_cas_tasks),
        total_task_count=len(task_dic)
    )
    trvg_ambiguity_shield.validate_cas_inputs(
        enabled=bool(opts.trvg_cas),
        confidence_enabled=bool(opts.trvg_confidence_gate),
        save_main_snapshots=bool(opts.save_main_snapshots),
        trajectory_observer=bool(opts.trajectory_observer),
        use_trajectory_loss=bool(opts.trvg_use_trajectory_loss),
        buffer_type=opts.buffer_type,
        runner_type=opts.runner_type,
        ref_sample_per_task=opts.ref_sample_per_task,
        tail_quantile=opts.trvg_cas_tail_quantile,
        shield_strength=opts.trvg_cas_shield_strength,
        cas_task_ids=parsed_cas_task_ids,
        confidence_task_ids=parsed_confidence_task_ids
    )
    # modify selection params
    selection_params = make_selection_params(opts=opts)
    for k in selection_params.keys():
        print(k, '\t\t', selection_params[k])
    # build continual runner
    train_params = {
        'lr': opts.lr,
        'alpha': opts.alpha,
        'epochs': opts.epochs,
        'batch_size': opts.batch_size,
        'mem_batch_size': opts.mem_batch_size,
        'eval_batch_size': 20,
        'use_cuda': bool(opts.use_cuda),
        'early_stop': -1,
        'log_steps': 100,
        'opt_type': opts.opt_type,
        'save_main_snapshots': opts.save_main_snapshots
    }
    trajectory_params = {
        'enabled': bool(opts.trajectory_observer),
        'base_quantile': float(opts.trajectory_base_quantile),
        'eval_batch_size': int(opts.trajectory_eval_batch_size)
    }
    trvg_selection_params = {
        'use_trajectory_loss': bool(opts.trvg_use_trajectory_loss)
    }
    trvg_round_params = {
        'explicit_topk': bool(opts.trvg_explicit_topk),
        'topk': int(opts.trvg_topk),
        'observe_n': int(opts.trvg_observe_n)
    }
    trvg_gradient_params = {
        'enabled': bool(opts.trvg_grad_replace),
        'enabled_task_spec': str(opts.trvg_grad_replace_tasks),
        'enabled_task_ids': frozenset(enabled_task_ids),
        'observe_n': int(opts.trvg_observe_n),
        'similarity_threshold': float(opts.trvg_grad_similarity_threshold),
        'rvg_gap_tolerance': float(opts.trvg_rvg_gap_tolerance)
    }
    trvg_confidence_params = {
        'enabled': bool(opts.trvg_confidence_gate),
        'enabled_task_spec': str(opts.trvg_confidence_gate_tasks),
        'enabled_task_ids': frozenset(parsed_confidence_task_ids),
        'high_quantile': float(opts.trvg_confidence_high_quantile),
        'gate_threshold': float(opts.trvg_confidence_gate_threshold)
    }
    trvg_cas_params = {
        'enabled': bool(opts.trvg_cas),
        'enabled_task_spec': str(opts.trvg_cas_tasks),
        'enabled_task_ids': frozenset(parsed_cas_task_ids),
        'tail_quantile': float(opts.trvg_cas_tail_quantile),
        'shield_strength': float(opts.trvg_cas_shield_strength)
    }
    if opts.beta > 0:
        train_params['beta'] = opts.beta
    if opts.runner_type == 'coreset':
        runner = continual_runner.ContinualRunner(
            local_path=opts.local_path,
            model_params=model_params,
            transforms=transforms,
            train_params=train_params,
            selection_params=selection_params,
            use_cuda=bool(opts.use_cuda),
            task_dic=task_dic,
            buffer_size=opts.buffer_size,
            seed=opts.seed,
            replay_mode=opts.replay_mode,
            selection_transforms=eval_transforms if bool(opts.slt_wo_aug) else None,
            extra_data_mode=opts.extra_data.split(','),
            buffer_type=opts.buffer_type,
            trajectory_params=trajectory_params,
            trajectory_transforms=eval_transforms,
            trvg_selection_params=trvg_selection_params,
            trvg_round_params=trvg_round_params,
            trvg_gradient_params=trvg_gradient_params,
            trvg_confidence_params=trvg_confidence_params,
            trvg_cas_params=trvg_cas_params
        )
    else:
        raise ValueError('Invalid runner type')
    # continual training and update memory
    for i in range(len(task_dic)):
        if opts.runner_type == 'coreset':
            accs = runner.train_single_task(
                train_loader=train_loaders[i],
                eval_loaders=test_loaders,
                verbose=True,
                do_evaluation=True
            )
        else:
            raise ValueError('Invalid runner type')
        print('accuracies on testset after task', i, 'is:', accs, np.mean(accs))
        if opts.runner_type == 'coreset':
            runner.update_buffer(
                full_train_loader=train_sub_loaders_wo_aug[i],
                sub_loader=train_sub_loaders_wo_aug[i],
                next_loader=None
            )
        else:
            raise ValueError('Invalid runner type')
        runner.next_task(dump_buffer=True)


if __name__ == '__main__':
    """
    selection parameters are added in slt_config.py
    """
    parser = argparse.ArgumentParser('offline continual learning')
    parser.add_argument('--local_path', type=str)
    parser.add_argument('--data_path', type=str, default='')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--setting', type=str, default='greedy')
    parser.add_argument('--buffer_size', type=int)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--beta', type=float, default=0)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--mem_batch_size', type=int)
    parser.add_argument('--use_cuda', type=int)
    parser.add_argument('--opt_type', type=str)
    parser.add_argument('--slt_wo_aug', type=int, default=0)
    parser.add_argument('--holdout_set', type=str, default='full')
    parser.add_argument('--replay_mode', type=str, default='full')
    parser.add_argument('--use_bn', type=int, default=0)
    parser.add_argument('--limit_per_task', type=int, default=1000)
    parser.add_argument('--runner_type', type=str, default='coreset')
    parser.add_argument('--update_mode', type=str, default='random')
    parser.add_argument('--extra_data', type=str, default='')
    parser.add_argument('--slt_mse_factor', type=float, default=-1)
    parser.add_argument('--cur_train_steps', type=int, default=-1)
    parser.add_argument('--ref_train_epoch', type=int, default=-1)
    parser.add_argument('--selection_steps', type=int, default=-1)
    parser.add_argument('--ref_train_lr', type=float, default=-1)
    parser.add_argument('--cur_train_lr', type=float, default=-1)
    parser.add_argument('--aug_type', type=str, default='greedy')
    parser.add_argument('--buffer_type', type=str, default='coreset')
    parser.add_argument('--ref_sample_per_task', type=int, default=-1)
    parser.add_argument('--save_main_snapshots', type=int, default=0,
                        choices=[0, 1], help='save five main-model snapshots per task (default: 0)')
    parser.add_argument('--trajectory_observer', type=int, default=0, choices=[0, 1],
                        help='observe per-sample main-model snapshot trajectories (default: 0)')
    parser.add_argument('--trajectory_base_quantile', type=float, default=0.10,
                        help='low quantile used for observed base loss (default: 0.10)')
    parser.add_argument('--trajectory_eval_batch_size', type=int, default=128,
                        help='snapshot trajectory evaluation batch size (default: 128)')
    parser.add_argument('--trvg_use_trajectory_loss', type=int, default=0, choices=[0, 1],
                        help='use trajectory base loss as selection reference loss (default: 0)')
    parser.add_argument('--trvg_explicit_topk', type=int, default=0, choices=[0, 1],
                        help='use explicit TRVG per-round top-k selection (default: 0)')
    parser.add_argument('--trvg_topk', type=int, default=1,
                        help='samples added by each explicit TRVG selection round (default: 1)')
    parser.add_argument('--trvg_observe_n', type=int, default=0,
                        help='Stage 5 Observe-n candidate count (default: 0)')
    parser.add_argument('--trvg_grad_replace', type=int, default=0, choices=[0, 1],
                        help='enable Stage 5 gradient redundancy replacement (default: 0)')
    parser.add_argument('--trvg_grad_replace_tasks', type=str, default='all',
                        help='enabled 1-based task numbers: all, none, or comma list (default: all)')
    parser.add_argument('--trvg_grad_similarity_threshold', type=float, default=0.90,
                        help='maximum accepted gradient cosine similarity (default: 0.90)')
    parser.add_argument('--trvg_rvg_gap_tolerance', type=float, default=0.10,
                        help='maximum accepted RVG loss (default: 0.10)')
    parser.add_argument('--trvg_confidence_gate', type=int, default=0, choices=[0, 1],
                        help='enable Stage 6 confidence-gated reference loss (default: 0)')
    parser.add_argument('--trvg_confidence_gate_tasks', type=str, default='all',
                        help='enabled 1-based task numbers: all, none, or comma list (default: all)')
    parser.add_argument('--trvg_confidence_high_quantile', type=float, default=0.20,
                        help='highest confidence-gated trajectory quantile (default: 0.20)')
    parser.add_argument('--trvg_confidence_gate_threshold', type=float, default=0.50,
                        help='normalized low-confidence gate threshold (default: 0.50)')
    parser.add_argument('--trvg_cas', type=int, default=0, choices=[0, 1],
                        help='enable Stage 7 Confidence-Guided Ambiguity Shield (default: 0)')
    parser.add_argument('--trvg_cas_tasks', type=str, default='all',
                        help='enabled 1-based task numbers: all, none, or comma list (default: all)')
    parser.add_argument('--trvg_cas_tail_quantile', type=float, default=0.90,
                        help='high-variability percentile tail threshold (default: 0.90)')
    parser.add_argument('--trvg_cas_shield_strength', type=float, default=0.50,
                        help='maximum Confidence penalty shield strength (default: 0.50)')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()

    if not 0.0 <= args.trajectory_base_quantile <= 1.0:
        parser.error('trajectory_base_quantile must be between 0.0 and 1.0 inclusive')
    if args.trajectory_eval_batch_size <= 0:
        parser.error('trajectory_eval_batch_size must be greater than 0')
    if args.trajectory_observer and not args.save_main_snapshots:
        parser.error('trajectory_observer requires save_main_snapshots=1')
    if args.trajectory_observer and args.buffer_type != 'coreset':
        parser.error('trajectory_observer currently requires buffer_type=coreset')
    try:
        trvg_gradient_replacement.validate_gradient_inputs(
            enabled=bool(args.trvg_grad_replace),
            explicit_topk=bool(args.trvg_explicit_topk),
            use_trajectory_loss=bool(args.trvg_use_trajectory_loss),
            save_main_snapshots=bool(args.save_main_snapshots),
            trajectory_observer=bool(args.trajectory_observer),
            buffer_type=args.buffer_type,
            runner_type=args.runner_type,
            ref_sample_per_task=args.ref_sample_per_task,
            topk=args.trvg_topk,
            observe_n=args.trvg_observe_n,
            selection_steps=args.selection_steps,
            buffer_size=args.buffer_size,
            similarity_threshold=args.trvg_grad_similarity_threshold,
            rvg_gap_tolerance=args.trvg_rvg_gap_tolerance
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    try:
        trvg_ambiguity_shield.validate_cas_inputs(
            enabled=bool(args.trvg_cas),
            confidence_enabled=bool(args.trvg_confidence_gate),
            save_main_snapshots=bool(args.save_main_snapshots),
            trajectory_observer=bool(args.trajectory_observer),
            use_trajectory_loss=bool(args.trvg_use_trajectory_loss),
            buffer_type=args.buffer_type,
            runner_type=args.runner_type,
            ref_sample_per_task=args.ref_sample_per_task,
            tail_quantile=args.trvg_cas_tail_quantile,
            shield_strength=args.trvg_cas_shield_strength
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    try:
        trvg_confidence_gate.validate_confidence_gate_inputs(
            enabled=bool(args.trvg_confidence_gate),
            save_main_snapshots=bool(args.save_main_snapshots),
            trajectory_observer=bool(args.trajectory_observer),
            use_trajectory_loss=bool(args.trvg_use_trajectory_loss),
            buffer_type=args.buffer_type,
            runner_type=args.runner_type,
            ref_sample_per_task=args.ref_sample_per_task,
            base_quantile=args.trajectory_base_quantile,
            high_quantile=args.trvg_confidence_high_quantile,
            gate_threshold=args.trvg_confidence_gate_threshold
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.trvg_explicit_topk:
        if not args.trvg_use_trajectory_loss:
            parser.error('trvg_explicit_topk requires trvg_use_trajectory_loss=1')
        if not args.save_main_snapshots:
            parser.error('trvg_explicit_topk requires save_main_snapshots=1')
        if not args.trajectory_observer:
            parser.error('trvg_explicit_topk requires trajectory_observer=1')
        if args.buffer_type != 'coreset':
            parser.error('trvg_explicit_topk requires buffer_type=coreset')
        if args.runner_type != 'coreset':
            parser.error('trvg_explicit_topk requires runner_type=coreset')
        if args.ref_sample_per_task != 0:
            parser.error('trvg_explicit_topk requires ref_sample_per_task=0')
        if args.trvg_topk > args.buffer_size:
            parser.error('trvg_explicit_topk requires trvg_topk<=buffer_size')
        if args.trvg_observe_n != 0 and not args.trvg_grad_replace:
            parser.error(
                'TRVG Stage 4 only supports trvg_observe_n=0. '
                'Observe-n candidates are enabled in Stage 5.'
            )
    if args.trvg_use_trajectory_loss:
        if not args.save_main_snapshots:
            parser.error('trvg_use_trajectory_loss requires save_main_snapshots=1')
        if not args.trajectory_observer:
            parser.error('trvg_use_trajectory_loss requires trajectory_observer=1')
        if args.buffer_type != 'coreset':
            parser.error('trvg_use_trajectory_loss requires buffer_type=coreset')
        if args.runner_type != 'coreset':
            parser.error('trvg_use_trajectory_loss requires runner_type=coreset')
        if args.ref_sample_per_task != 0:
            parser.error('trvg_use_trajectory_loss requires ref_sample_per_task=0')
        if args.selection_steps <= 0:
            parser.error('TRVG stage 3 requires selection_steps greater than 0')
        if not args.trvg_explicit_topk and args.selection_steps < args.buffer_size:
            parser.error(
                'TRVG stage 3 requires one-sample incremental selection: '
                'selection_steps must be greater than or equal to buffer_size'
            )

    utils.set_random_seed(seed=args.seed)
    print('script\t\t', 'offline_continual_learning.py')
    print('local path\t\t', args.local_path)
    print('data path\t\t', args.data_path)
    print('dataset\t\t', args.dataset)
    print('setting\t\t', args.setting)
    print('buffer size\t\t', args.buffer_size)
    print('alpha\t\t', args.alpha)
    print('beta\t\t', args.beta)
    print('lr\t\t', args.lr)
    print('epochs\t\t', args.epochs)
    print('batch size\t\t', args.batch_size)
    print('mem batch size\t\t', args.mem_batch_size)
    print('opt type\t\t', args.opt_type)
    print('select without augmentation\t\t', args.slt_wo_aug)
    print('holdout set\t\t', args.holdout_set)
    print('replay mode\t\t', args.replay_mode)
    print('use bn\t\t', args.use_bn)
    print('limit per task\t\t', args.limit_per_task)
    print('runner type\t\t', args.runner_type)
    print('update mode\t\t', args.update_mode)
    print('extra data\t\t', args.extra_data)
    print('slt_mse_factor\t\t', args.slt_mse_factor)
    print('cur_train_steps\t\t', args.cur_train_steps)
    print('ref_train_epoch\t\t', args.ref_train_epoch)
    print('selection steps\t\t', args.selection_steps)
    print('ref train lr\t\t', args.ref_train_lr)
    print('cur train lr\t\t', args.cur_train_lr)
    print('aug type\t\t', args.aug_type)
    print('buffer type\t\t', args.buffer_type)
    print('ref sample per task\t\t', args.ref_sample_per_task)
    print('save main snapshots\t\t', args.save_main_snapshots)
    print('trajectory observer\t\t', args.trajectory_observer)
    print('trajectory base quantile\t\t', args.trajectory_base_quantile)
    print('trajectory eval batch size\t\t', args.trajectory_eval_batch_size)
    print('TRVG use trajectory loss\t\t', args.trvg_use_trajectory_loss)
    if args.trvg_explicit_topk:
        print('TRVG explicit top-k\t\t', args.trvg_explicit_topk)
        print('TRVG top-k\t\t', args.trvg_topk)
        print('TRVG observe-n\t\t', args.trvg_observe_n)
    if args.trvg_grad_replace:
        print('TRVG gradient replacement\t\t', args.trvg_grad_replace)
        print('TRVG gradient replacement tasks\t\t', args.trvg_grad_replace_tasks)
        print('TRVG gradient similarity threshold\t\t', args.trvg_grad_similarity_threshold)
        print('TRVG RVG gap tolerance\t\t', args.trvg_rvg_gap_tolerance)
    if args.trvg_confidence_gate:
        print('TRVG confidence gate\t\t', args.trvg_confidence_gate)
        print('TRVG confidence gate tasks\t\t', args.trvg_confidence_gate_tasks)
        print('TRVG confidence high quantile\t\t', args.trvg_confidence_high_quantile)
        print('TRVG confidence gate threshold\t\t', args.trvg_confidence_gate_threshold)
    if args.trvg_cas:
        print('TRVG CAS-C\t\t', args.trvg_cas)
        print('TRVG CAS-C tasks\t\t', args.trvg_cas_tasks)
        print('TRVG CAS-C tail quantile\t\t', args.trvg_cas_tail_quantile)
        print('TRVG CAS-C shield strength\t\t', args.trvg_cas_shield_strength)
    print('seed\t\t', args.seed)
    main(opts=args)
