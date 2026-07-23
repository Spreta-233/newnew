# -*-coding:utf8-*-

import copy
import torch
import os
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import torchvision

from continual_learning import coreset_buffer
from continual_learning import trvg_ambiguity_shield
from continual_learning import trvg_confidence_gate
from continual_learning import trvg_snapshot_loss
from coreset_selection import trvg_gradient_replacement
import utils
from dataset import single_task_dataset


class ContinualRunner(object):
    def __init__(self, local_path, model_params, transforms, train_params, selection_params, use_cuda,
                 task_dic, buffer_size, seed, replay_mode='full', selection_transforms=None,
                 extra_data_mode=None, buffer_type='coreset', trajectory_params=None,
                 trajectory_transforms=None, trvg_selection_params=None, trvg_round_params=None,
                 trvg_gradient_params=None, trvg_confidence_params=None,
                 trvg_cas_params=None):
        # make parameters
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.model_params = model_params
        self.transforms = transforms
        self.selection_params = selection_params
        self.seed = seed
        self.use_cuda = use_cuda
        self.train_params = train_params
        self.task_dic = task_dic
        self.buffer_size = buffer_size
        self.replay_mode = replay_mode
        self.extra_data_mode = extra_data_mode
        self.buffer_type = buffer_type
        if trajectory_params is None:
            trajectory_params = {
                'enabled': False,
                'base_quantile': 0.10,
                'eval_batch_size': 128
            }
        self.trajectory_params = trajectory_params
        self.trajectory_transforms = trajectory_transforms
        if trvg_selection_params is None:
            trvg_selection_params = {
                'use_trajectory_loss': False
            }
        self.trvg_selection_params = trvg_selection_params
        if trvg_round_params is None:
            trvg_round_params = {
                'explicit_topk': False,
                'topk': 1,
                'observe_n': 0
            }
        self.trvg_round_params = trvg_round_params
        if trvg_gradient_params is None:
            trvg_gradient_params = {
                'enabled': False,
                'enabled_task_spec': 'all',
                'enabled_task_ids': frozenset(range(len(self.task_dic))),
                'observe_n': int(self.trvg_round_params.get('observe_n', 0)),
                'similarity_threshold': 0.90,
                'rvg_gap_tolerance': 0.10
            }
        self.trvg_gradient_params = trvg_gradient_params
        if trvg_confidence_params is None:
            trvg_confidence_params = {
                'enabled': False,
                'enabled_task_spec': 'all',
                'enabled_task_ids': frozenset(range(len(self.task_dic))),
                'high_quantile': 0.20,
                'gate_threshold': 0.50
            }
        self.trvg_confidence_params = trvg_confidence_params
        if trvg_cas_params is None:
            trvg_cas_params = {
                'enabled': False,
                'enabled_task_spec': 'all',
                'enabled_task_ids': frozenset(range(len(self.task_dic))),
                'tail_quantile': 0.90,
                'shield_strength': 0.50
            }
        self.trvg_cas_params = trvg_cas_params
        if self.trajectory_params.get('enabled', False):
            if self.buffer_type != 'coreset':
                raise ValueError('trajectory_observer currently requires buffer_type=coreset')
            if not bool(self.train_params.get('save_main_snapshots', 0)):
                raise ValueError('trajectory_observer requires save_main_snapshots=1')
            if self.trajectory_transforms is None:
                raise ValueError('trajectory_observer requires evaluation transforms')
        base_quantile = float(self.trajectory_params.get('base_quantile', 0.10))
        if not 0.0 <= base_quantile <= 1.0:
            raise ValueError('trajectory base_quantile must be between 0.0 and 1.0 inclusive')
        if int(self.trajectory_params.get('eval_batch_size', 128)) <= 0:
            raise ValueError('trajectory eval_batch_size must be greater than 0')
        if self.trvg_selection_params.get('use_trajectory_loss', False):
            if not self.trajectory_params.get('enabled', False):
                raise ValueError('trvg_use_trajectory_loss requires trajectory_observer=1')
            if self.buffer_type != 'coreset':
                raise ValueError('trvg_use_trajectory_loss requires buffer_type=coreset')
            if self.selection_params['ref_train_params'].get('ref_sample_per_task') != 0:
                raise ValueError('trvg_use_trajectory_loss requires ref_sample_per_task=0')
            if self.selection_params['selection_steps'] <= 0:
                raise ValueError('TRVG stage 3 requires selection_steps greater than 0')
            if not self.trvg_round_params.get('explicit_topk', False) and \
                    self.selection_params['selection_steps'] < self.buffer_size:
                raise ValueError(
                    'TRVG stage 3 requires one-sample incremental selection: '
                    'selection_steps must be greater than or equal to buffer_size'
                )
        explicit_topk = bool(self.trvg_round_params.get('explicit_topk', False))
        topk = int(self.trvg_round_params.get('topk', 1))
        observe_n = int(self.trvg_round_params.get('observe_n', 0))
        if int(self.trvg_gradient_params.get('observe_n', observe_n)) != observe_n:
            raise ValueError('TRVG observe_n configuration mismatch')
        trvg_gradient_replacement.validate_gradient_inputs(
            enabled=bool(self.trvg_gradient_params.get('enabled', False)),
            explicit_topk=explicit_topk,
            use_trajectory_loss=bool(
                self.trvg_selection_params.get('use_trajectory_loss', False)
            ),
            save_main_snapshots=bool(self.train_params.get('save_main_snapshots', 0)),
            trajectory_observer=bool(self.trajectory_params.get('enabled', False)),
            buffer_type=self.buffer_type,
            runner_type='coreset',
            ref_sample_per_task=self.selection_params['ref_train_params'].get(
                'ref_sample_per_task'
            ),
            topk=topk,
            observe_n=observe_n,
            selection_steps=self.selection_params['selection_steps'],
            buffer_size=self.buffer_size,
            similarity_threshold=self.trvg_gradient_params.get(
                'similarity_threshold', 0.90
            ),
            rvg_gap_tolerance=self.trvg_gradient_params.get('rvg_gap_tolerance', 0.10)
        )
        enabled_task_ids = self.trvg_gradient_params.get('enabled_task_ids', frozenset())
        if any(type(task_id) is not int or task_id < 0 or task_id >= len(self.task_dic)
               for task_id in enabled_task_ids):
            raise ValueError('trvg_gradient_params contains an invalid internal task ID')
        confidence_task_ids = self.trvg_confidence_params.get(
            'enabled_task_ids', frozenset()
        )
        if any(type(task_id) is not int or task_id < 0 or task_id >= len(self.task_dic)
               for task_id in confidence_task_ids):
            raise ValueError('trvg_confidence_params contains an invalid internal task ID')
        cas_task_ids = self.trvg_cas_params.get('enabled_task_ids', frozenset())
        if any(type(task_id) is not int or task_id < 0 or task_id >= len(self.task_dic)
               for task_id in cas_task_ids):
            raise ValueError('trvg_cas_params contains an invalid internal task ID')
        trvg_confidence_gate.validate_confidence_gate_inputs(
            enabled=bool(self.trvg_confidence_params.get('enabled', False)),
            save_main_snapshots=bool(self.train_params.get('save_main_snapshots', 0)),
            trajectory_observer=bool(self.trajectory_params.get('enabled', False)),
            use_trajectory_loss=bool(
                self.trvg_selection_params.get('use_trajectory_loss', False)
            ),
            buffer_type=self.buffer_type,
            runner_type='coreset',
            ref_sample_per_task=self.selection_params['ref_train_params'].get(
                'ref_sample_per_task'
            ),
            base_quantile=base_quantile,
            high_quantile=self.trvg_confidence_params.get('high_quantile', 0.20),
            gate_threshold=self.trvg_confidence_params.get('gate_threshold', 0.50)
        )
        trvg_ambiguity_shield.validate_cas_inputs(
            enabled=bool(self.trvg_cas_params.get('enabled', False)),
            confidence_enabled=bool(
                self.trvg_confidence_params.get('enabled', False)
            ),
            save_main_snapshots=bool(self.train_params.get('save_main_snapshots', 0)),
            trajectory_observer=bool(self.trajectory_params.get('enabled', False)),
            use_trajectory_loss=bool(
                self.trvg_selection_params.get('use_trajectory_loss', False)
            ),
            buffer_type=self.buffer_type,
            runner_type='coreset',
            ref_sample_per_task=self.selection_params['ref_train_params'].get(
                'ref_sample_per_task'
            ),
            tail_quantile=self.trvg_cas_params.get('tail_quantile', 0.90),
            shield_strength=self.trvg_cas_params.get('shield_strength', 0.50),
            cas_task_ids=cas_task_ids,
            confidence_task_ids=confidence_task_ids
        )
        if explicit_topk:
            if not self.trvg_selection_params.get('use_trajectory_loss', False):
                raise ValueError('trvg_explicit_topk requires trvg_use_trajectory_loss=1')
            if not bool(self.train_params.get('save_main_snapshots', 0)):
                raise ValueError('trvg_explicit_topk requires save_main_snapshots=1')
            if not self.trajectory_params.get('enabled', False):
                raise ValueError('trvg_explicit_topk requires trajectory_observer=1')
            if self.buffer_type != 'coreset':
                raise ValueError('trvg_explicit_topk requires buffer_type=coreset')
            if self.selection_params['ref_train_params'].get('ref_sample_per_task') != 0:
                raise ValueError('trvg_explicit_topk requires ref_sample_per_task=0')
            if topk > self.buffer_size:
                raise ValueError('trvg_explicit_topk requires trvg_topk<=buffer_size')
            if observe_n != 0 and not self.trvg_gradient_params.get('enabled', False):
                raise ValueError(
                    'TRVG Stage 4 only supports trvg_observe_n=0. '
                    'Observe-n candidates are enabled in Stage 5.'
                )
        # build model
        self.model = utils.build_model(model_params=model_params)
        # build buffer:
        if self.buffer_type == 'coreset':
            self.buffer = coreset_buffer.CoresetBuffer(
                local_path=os.path.join(self.local_path, 'buffer'),
                model_params=self.model_params,
                transforms=self.transforms,
                selection_params=self.selection_params,
                use_cuda=self.use_cuda,
                buffer_size=buffer_size,
                task_dic=self.task_dic,
                seed=self.seed,
                selection_transforms=selection_transforms,
                extra_data_mode=self.extra_data_mode,
                trvg_round_params=self.trvg_round_params,
                trvg_gradient_params=self.trvg_gradient_params
            )
        elif self.buffer_type == 'uniform':
            self.buffer = coreset_buffer.UniformBuffer(
                local_path=os.path.join(self.local_path, 'buffer'),
                transforms=self.transforms,
                buffer_size=self.buffer_size,
                use_cuda=self.use_cuda,
                seed=self.seed
            )
        else:
            raise ValueError('Invalid buffer type')
        self.to_pil = torchvision.transforms.ToPILImage()
        self.seen_tasks = 0
        self.results = []
        self.mask_results = []
        self.task_cnts = []
        self.current_task_main_snapshots = {}
        self.current_task_trajectory_observer = None
        self.current_task_confidence_gate = None
        self.current_task_cas = None

    @staticmethod
    def _main_snapshot_milestones(total_epochs):
        percentages = (20, 40, 60, 80, 100)
        milestones = {
            percentage: (total_epochs * percentage + 99) // 100
            for percentage in percentages
        }
        if len(set(milestones.values())) != len(percentages):
            raise ValueError(
                'TRVG main-model snapshot milestones must be distinct: '
                'total_epochs={}, milestones={}'.format(total_epochs, milestones)
            )
        return milestones

    def _save_main_model_snapshot(self, percentage, completed_epoch, total_epochs):
        if percentage in self.current_task_main_snapshots:
            raise RuntimeError(
                'Duplicate TRVG main-model snapshot: task={}, percentage={}'.format(
                    self.seen_tasks, percentage
                )
            )
        snapshot_state = {
            name: tensor.detach().clone().cpu()
            for name, tensor in self.model.state_dict().items()
        }
        self.current_task_main_snapshots[percentage] = snapshot_state
        snapshot_dir = os.path.join(
            self.local_path, 'main_model_snapshots', 'task_{:02d}'.format(self.seen_tasks)
        )
        if not os.path.exists(snapshot_dir):
            os.makedirs(snapshot_dir)
        snapshot_path = os.path.join(snapshot_dir, 'snapshot_{:03d}.pt'.format(percentage))
        torch.save(
            {
                'task_id': int(self.seen_tasks),
                'percentage': int(percentage),
                'completed_epoch': int(completed_epoch),
                'total_epochs': int(total_epochs),
                'state_dict': snapshot_state
            },
            snapshot_path
        )
        print(
            '[TRVG-SNAPSHOT] task={} percentage={} completed_epoch={} path={}'.format(
                self.seen_tasks, percentage, completed_epoch, snapshot_path
            )
        )

    def train_single_task(self, train_loader, eval_loaders, verbose=True, do_evaluation=True):
        self.current_task_main_snapshots = {}
        self.current_task_trajectory_observer = None
        self.current_task_confidence_gate = None
        self.current_task_cas = None
        save_main_snapshots = bool(self.train_params.get('save_main_snapshots', 0))
        if save_main_snapshots:
            snapshot_milestones = self._main_snapshot_milestones(self.train_params['epochs'])
            completed_epoch_to_percentage = {
                completed_epoch: percentage
                for percentage, completed_epoch in snapshot_milestones.items()
            }
            print(
                '[TRVG-SNAPSHOT-CONFIG] task={} milestones={}'.format(
                    self.seen_tasks, snapshot_milestones
                )
            )
        self.model.train()
        if self.train_params['use_cuda']:
            self.model.cuda()
        # make loss function
        loss_fn = torch.nn.CrossEntropyLoss()
        # make optimizer
        if self.train_params['opt_type'] == 'adam':
            opt = torch.optim.Adam(lr=self.train_params['lr'], params=self.model.parameters())
        else:
            opt = torch.optim.SGD(lr=self.train_params['lr'], params=self.model.parameters())
        # make hyper parameters
        alpha = torch.tensor(self.train_params['alpha'], dtype=torch.float32, requires_grad=False)
        if self.train_params['use_cuda']:
            alpha = alpha.cuda()
        if 'beta' in self.train_params:
            beta = torch.tensor(self.train_params['beta'], dtype=torch.float32, requires_grad=False)
            if self.train_params['use_cuda']:
                beta = beta.cuda()
            kd_loss_fn = torch.nn.MSELoss()
        else:
            beta = 0
            kd_loss_fn = None
        for i in range(self.train_params['epochs']):
            step = 0
            for data in train_loader:
                aug_sp, lab = data
                if self.use_cuda:
                    aug_sp = aug_sp.cuda()
                    lab = lab.cuda()
                if not self.buffer.is_empty():
                    loss = loss_fn(self.model(aug_sp), lab)
                    total_pre_loss = []
                    total_kd_loss = []
                    if self.replay_mode == 'full':
                        for buffer_data in self.buffer.get_data():
                            if len(buffer_data) == 3:
                                b_sp, b_lab, b_logit = buffer_data
                            else:
                                b_sp, b_lab = buffer_data
                                b_logit = None
                            if self.train_params['use_cuda']:
                                b_sp = b_sp.cuda()
                                b_lab = b_lab.cuda()
                                if b_logit is not None:
                                    b_logit = b_logit.cuda()
                            b_out = self.model(b_sp)
                            pre_loss = loss_fn(b_out, b_lab)
                            total_pre_loss.append(pre_loss.item())
                            if kd_loss_fn is not None:
                                kd_loss = kd_loss_fn(b_out, b_logit)
                                total_kd_loss.append(kd_loss.item())
                            else:
                                kd_loss = 0
                                total_kd_loss.append(0)
                            loss = loss + alpha * pre_loss + beta * kd_loss
                        if verbose and step % 100 == 0:
                            print('loss at step ', step, 'is:', loss.item())
                            print('previous loss at step ', step, 'is:', np.mean(total_pre_loss), len(total_pre_loss))
                            if kd_loss_fn is not None:
                                print('kd loss is:', np.mean(total_kd_loss), len(total_kd_loss))
                    else:
                        buffer_data = self.buffer.get_sub_data(size=self.train_params['mem_batch_size'])
                        if len(buffer_data) == 3:
                            b_sp, b_lab, b_logit = buffer_data
                        else:
                            b_sp, b_lab = buffer_data
                            b_logit = None
                        if self.train_params['use_cuda']:
                            b_sp = b_sp.cuda()
                            b_lab = b_lab.cuda()
                            if b_logit is not None:
                                b_logit = b_logit.cuda()
                        b_out = self.model(b_sp)
                        pre_loss = loss_fn(b_out, b_lab)
                        if kd_loss_fn is not None:
                            kd_loss = kd_loss_fn(b_out, b_logit)
                        else:
                            kd_loss = 0
                        loss = loss + alpha * pre_loss + beta * kd_loss
                        if verbose and step % 100 == 0:
                            print('loss at step ', step, 'is:', loss.item())
                            print('previous loss at step ', step, 'is:', pre_loss.item())
                            if kd_loss_fn is not None:
                                print('kd loss is:', kd_loss.item())
                else:
                    out_logits = self.model(aug_sp)
                    loss = loss_fn(out_logits, lab)
                    if verbose and step % 100 == 0:
                        print('loss at step ', step, 'is:', loss.item())
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
            completed_epoch = i + 1
            if save_main_snapshots and completed_epoch in completed_epoch_to_percentage:
                self._save_main_model_snapshot(
                    percentage=completed_epoch_to_percentage[completed_epoch],
                    completed_epoch=completed_epoch,
                    total_epochs=self.train_params['epochs']
                )
            print('finish training epoch:', i)
            if do_evaluation and i % 10 == 0:
                accs, losses = self.evaluate_model(eval_loaders=eval_loaders, on_cuda=self.use_cuda)
                print('\taccuracy on test is:', np.mean(accs), accs, losses)
                if len(accs) > 1:
                    print('\tprevious tasks accuracy is:', np.mean(accs[:-1]))
        if save_main_snapshots:
            expected_snapshot_keys = {20, 40, 60, 80, 100}
            actual_snapshot_keys = set(self.current_task_main_snapshots.keys())
            if actual_snapshot_keys != expected_snapshot_keys:
                raise RuntimeError(
                    'Incomplete TRVG main-model snapshots: task={}, actual_keys={}'.format(
                        self.seen_tasks, sorted(actual_snapshot_keys)
                    )
                )
        if self.train_params['use_cuda']:
            self.model.cpu()
        del alpha
        accs, losses = self.evaluate_model(eval_loaders=eval_loaders, on_cuda=False)
        print('\tlosses on testset is:', losses)
        self.results.append(accs)
        return accs

    def evaluate_model(self, eval_loaders, on_cuda=False):
        status = self.model.training
        self.model.eval()
        accs = []
        eval_loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
        losses = []
        with torch.no_grad():
            for i in range(self.seen_tasks + 1):
                loss = 0
                correct = 0
                for data, target in eval_loaders[i]:
                    if on_cuda:
                        data, target = data.cuda(), target.cuda()
                    output = self.model(data)
                    loss += eval_loss_fn(output, target).cpu().item()
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()
                avg_acc = 100. * correct / len(eval_loaders[i].dataset)
                avg_loss = loss / len(eval_loaders[i].dataset)
                accs.append(avg_acc)
                losses.append(avg_loss)
        self.model.train(status)
        return accs, losses

    def _build_trajectory_ref_loss_dic(self, cur_x, cur_y):
        observer = self.current_task_trajectory_observer
        if observer is None:
            raise RuntimeError('TRVG stage 3 requires an in-memory trajectory observer result')
        if not isinstance(observer, dict):
            raise TypeError('TRVG stage 3 trajectory observer result must be a dictionary')
        if int(observer.get('task_id', -1)) != self.seen_tasks:
            raise RuntimeError(
                'TRVG stage 3 observer task mismatch: expected {}, got {}'.format(
                    self.seen_tasks, observer.get('task_id')
                )
            )
        candidate_count = int(observer.get('candidate_count', -1))
        if candidate_count <= 0:
            raise RuntimeError('TRVG stage 3 trajectory candidate pool must not be empty')
        if candidate_count != int(cur_x.shape[0]):
            raise RuntimeError(
                'TRVG stage 3 candidate count mismatch: observer={}, current={}'.format(
                    candidate_count, cur_x.shape[0]
                )
            )
        required_tensor_keys = ('global_sample_ids', 'labels', 'base_loss')
        for key in required_tensor_keys:
            if key not in observer or not isinstance(observer[key], torch.Tensor):
                raise TypeError('TRVG stage 3 observer {} must be a torch tensor'.format(key))
            if tuple(observer[key].shape) != (candidate_count,):
                raise RuntimeError(
                    'TRVG stage 3 observer {} shape mismatch: expected {}, got {}'.format(
                        key, (candidate_count,), tuple(observer[key].shape)
                    )
                )
        labels = observer['labels'].detach().to(device='cpu', dtype=torch.long)
        current_labels = cur_y.detach().to(device='cpu', dtype=torch.long)
        if not torch.equal(labels, current_labels):
            raise RuntimeError('TRVG stage 3 observer labels do not match current candidate labels')
        global_sample_ids = observer['global_sample_ids'].detach().to(
            device='cpu', dtype=torch.long
        )
        expected_global_ids = torch.arange(candidate_count, dtype=torch.long) + int(
            self.buffer.id_bias
        )
        if not torch.equal(global_sample_ids, expected_global_ids):
            raise RuntimeError(
                'TRVG stage 3 global sample IDs do not match the current buffer id_bias range'
            )
        if int(torch.unique(global_sample_ids).numel()) != candidate_count:
            raise RuntimeError('TRVG stage 3 global sample IDs must be unique')
        base_loss = observer['base_loss'].detach().to(device='cpu')
        if not bool(torch.isfinite(base_loss).all()):
            raise ValueError('TRVG stage 3 base_loss contains NaN or Inf')
        if bool((base_loss < 0).any()):
            raise ValueError('TRVG stage 3 base_loss must be non-negative')
        task_confidence_enabled = trvg_confidence_gate.is_confidence_gate_enabled_for_task(
            self.trvg_confidence_params, self.seen_tasks
        )
        task_cas_enabled = trvg_ambiguity_shield.is_cas_enabled_for_task(
            self.trvg_cas_params, self.seen_tasks
        )
        if task_cas_enabled:
            cas_result = self.current_task_cas
            if cas_result is None:
                raise RuntimeError('TRVG Stage 7 enabled task is missing its CAS result')
            trvg_ambiguity_shield.validate_ambiguity_shield_result(cas_result)
            confidence_result = self.current_task_confidence_gate
            if confidence_result is None:
                raise RuntimeError(
                    'TRVG Stage 7 enabled task is missing its Confidence result'
                )
            trvg_confidence_gate.validate_confidence_gate_result(confidence_result)
            if int(cas_result['task_id']) != self.seen_tasks:
                raise RuntimeError('TRVG Stage 7 CAS result task mismatch')
            if int(cas_result['candidate_count']) != candidate_count:
                raise RuntimeError('TRVG Stage 7 CAS result candidate count mismatch')
            if not torch.equal(cas_result['global_sample_ids'], global_sample_ids):
                raise RuntimeError('TRVG Stage 7 CAS result global ID mismatch')
            if not torch.equal(cas_result['labels'], labels):
                raise RuntimeError('TRVG Stage 7 CAS result label mismatch')
            if not torch.equal(cas_result['base_loss'], base_loss):
                raise RuntimeError('TRVG Stage 7 CAS result changed observer base loss')
            cas_confidence_pairs = (
                ('confidence_gate_strength', 'confidence_gate_strength'),
                ('confidence_effective_quantile', 'effective_quantile'),
                ('high_loss', 'high_loss'),
                ('confidence_adjusted_loss', 'confidence_adjusted_loss'),
                ('confidence_adjustment_delta', 'adjustment_delta')
            )
            for cas_key, confidence_key in cas_confidence_pairs:
                if not torch.equal(
                        cas_result[cas_key], confidence_result[confidence_key]):
                    raise RuntimeError(
                        'TRVG Stage 7 CAS result does not preserve Confidence {}'.format(
                            confidence_key
                        )
                    )
            reference_loss = cas_result['cas_adjusted_loss'].detach().to(device='cpu')
        elif task_confidence_enabled:
            confidence_result = self.current_task_confidence_gate
            if confidence_result is None:
                raise RuntimeError(
                    'TRVG Stage 6 enabled task is missing its confidence gate result'
                )
            trvg_confidence_gate.validate_confidence_gate_result(confidence_result)
            if int(confidence_result['task_id']) != self.seen_tasks:
                raise RuntimeError('TRVG Stage 6 confidence result task mismatch')
            if int(confidence_result['candidate_count']) != candidate_count:
                raise RuntimeError('TRVG Stage 6 confidence result candidate count mismatch')
            if not torch.equal(confidence_result['global_sample_ids'], global_sample_ids):
                raise RuntimeError('TRVG Stage 6 confidence result global ID mismatch')
            if not torch.equal(confidence_result['labels'], labels):
                raise RuntimeError('TRVG Stage 6 confidence result label mismatch')
            if not torch.equal(confidence_result['base_loss'], base_loss):
                raise RuntimeError('TRVG Stage 6 confidence result changed observer base loss')
            reference_loss = confidence_result['confidence_adjusted_loss'].detach().to(
                device='cpu'
            )
        else:
            reference_loss = base_loss
        if not bool(torch.isfinite(reference_loss).all()):
            raise ValueError('TRVG trajectory reference loss contains NaN or Inf')
        if bool((reference_loss < 0).any()):
            raise ValueError('TRVG trajectory reference loss must be non-negative')
        trajectory_ref_loss_dic = {
            int(global_id): float(loss)
            for global_id, loss in zip(global_sample_ids.tolist(), reference_loss.tolist())
        }
        if len(trajectory_ref_loss_dic) != candidate_count:
            raise RuntimeError('TRVG stage 3 trajectory reference loss dictionary size mismatch')
        return trajectory_ref_loss_dic

    def _apply_current_task_confidence_gate(self):
        if not self.trvg_confidence_params.get('enabled', False):
            return
        observer = self.current_task_trajectory_observer
        if observer is None:
            raise RuntimeError('TRVG Stage 6 requires the current raw trajectory observer')
        task_enabled = trvg_confidence_gate.is_confidence_gate_enabled_for_task(
            self.trvg_confidence_params, self.seen_tasks
        )
        print(
            '[TRVG-STAGE6-CONFIG] task={} enabled=1 task_enabled={} enabled_tasks={} '
            'alpha={:.6f} beta={:.6f} threshold={:.6f}'.format(
                self.seen_tasks,
                int(task_enabled),
                str(self.trvg_confidence_params.get(
                    'enabled_task_spec', 'all'
                )).strip(),
                float(self.trajectory_params.get('base_quantile', 0.10)),
                float(self.trvg_confidence_params.get('high_quantile', 0.20)),
                float(self.trvg_confidence_params.get('gate_threshold', 0.50))
            )
        )
        if not task_enabled:
            print(
                '[TRVG-STAGE6-SKIP] task={} task_number={} task_enabled=0 '
                'reason=task_not_enabled'.format(self.seen_tasks, self.seen_tasks + 1)
            )
            return
        confidence_result = trvg_confidence_gate.compute_confidence_gate(
            observer=observer,
            high_quantile=float(
                self.trvg_confidence_params.get('high_quantile', 0.20)
            ),
            gate_threshold=float(
                self.trvg_confidence_params.get('gate_threshold', 0.50)
            )
        )
        audit_path = os.path.join(
            self.local_path,
            'trvg_confidence_gate',
            'task_{:02d}'.format(self.seen_tasks),
            'confidence_gate.pt'
        )
        trvg_confidence_gate.atomic_save_confidence_audit(
            audit=confidence_result,
            output_path=audit_path
        )
        self.current_task_confidence_gate = confidence_result
        mean_confidence = confidence_result['mean_true_label_confidence']
        gate_strength = confidence_result['confidence_gate_strength']
        effective_quantile = confidence_result['effective_quantile']
        adjustment_delta = confidence_result['adjustment_delta']
        print(
            '[TRVG-STAGE6] task={} candidates={} shifted={} mean_conf_min={:.8f} '
            'mean_conf_mean={:.8f} mean_conf_max={:.8f} gate_mean={:.8f} '
            'q_mean={:.8f} delta_mean={:.8f} delta_max={:.8f} path={}'.format(
                self.seen_tasks,
                confidence_result['candidate_count'],
                confidence_result['shifted_count'],
                float(mean_confidence.min()),
                float(mean_confidence.mean()),
                float(mean_confidence.max()),
                float(gate_strength.mean()),
                float(effective_quantile.mean()),
                float(adjustment_delta.mean()),
                float(adjustment_delta.max()),
                audit_path
            )
        )

    def _apply_current_task_cas(self):
        if not self.trvg_cas_params.get('enabled', False):
            return
        observer = self.current_task_trajectory_observer
        if observer is None:
            raise RuntimeError('TRVG Stage 7 requires the current raw trajectory observer')
        task_enabled = trvg_ambiguity_shield.is_cas_enabled_for_task(
            self.trvg_cas_params, self.seen_tasks
        )
        print(
            '[TRVG-STAGE7-CONFIG] task={} enabled=1 task_enabled={} enabled_tasks={} '
            'tail_quantile={:.6f} shield_strength={:.6f}'.format(
                self.seen_tasks,
                int(task_enabled),
                str(self.trvg_cas_params.get('enabled_task_spec', 'all')).strip(),
                float(self.trvg_cas_params.get('tail_quantile', 0.90)),
                float(self.trvg_cas_params.get('shield_strength', 0.50))
            )
        )
        if not task_enabled:
            print(
                '[TRVG-STAGE7-SKIP] task={} task_number={} task_enabled=0 '
                'reason=task_not_enabled'.format(self.seen_tasks, self.seen_tasks + 1)
            )
            return
        confidence_result = self.current_task_confidence_gate
        if confidence_result is None:
            raise RuntimeError('TRVG Stage 7 requires the Stage 6 Confidence result')
        cas_result = trvg_ambiguity_shield.compute_ambiguity_shield(
            observer=observer,
            confidence_result=confidence_result,
            tail_quantile=float(
                self.trvg_cas_params.get('tail_quantile', 0.90)
            ),
            shield_strength=float(
                self.trvg_cas_params.get('shield_strength', 0.50)
            )
        )
        audit_path = os.path.join(
            self.local_path,
            'trvg_cas',
            'task_{:02d}'.format(self.seen_tasks),
            'cas_c.pt'
        )
        trvg_ambiguity_shield.atomic_save_cas_audit(
            audit=cas_result,
            output_path=audit_path
        )
        self.current_task_cas = cas_result
        variability = cas_result['confidence_variability']
        percentile_rank = cas_result['variability_percentile_rank']
        shield_multiplier = cas_result['shield_multiplier']
        confidence_quantile = cas_result['confidence_effective_quantile']
        cas_quantile = cas_result['cas_effective_quantile']
        recovery = cas_result['protection_recovery']
        print(
            '[TRVG-STAGE7] task={} candidates={} tail={} shielded={} '
            'variability_min={:.8f} variability_mean={:.8f} variability_max={:.8f} '
            'rank_mean={:.8f} shield_mean={:.8f} conf_q_mean={:.8f} '
            'cas_q_mean={:.8f} recovery_mean={:.8f} recovery_max={:.8f} path={}'.format(
                self.seen_tasks,
                cas_result['candidate_count'],
                cas_result['tail_count'],
                cas_result['shielded_count'],
                float(variability.min()),
                float(variability.mean()),
                float(variability.max()),
                float(percentile_rank.mean()),
                float(shield_multiplier.mean()),
                float(confidence_quantile.mean()),
                float(cas_quantile.mean()),
                float(recovery.mean()),
                float(recovery.max()),
                audit_path
            )
        )

    def update_buffer(self, full_train_loader, sub_loader, next_loader=None):
        # make current x and y
        x, y = next(iter(full_train_loader))
        full_cur_x = x.numpy()
        full_cur_y = y.numpy()
        cur_x, cur_y = next(iter(sub_loader))
        self.task_cnts.append(cur_x.shape[0])
        if self.trajectory_params.get('enabled', False):
            trajectory_path = os.path.join(
                self.local_path,
                'trajectory_observer',
                'task_{:02d}'.format(self.seen_tasks),
                'trajectory_observer.pt'
            )
            self.current_task_trajectory_observer = trvg_snapshot_loss.observe_snapshot_trajectories(
                task_id=self.seen_tasks,
                cur_x=cur_x,
                cur_y=cur_y,
                snapshots=self.current_task_main_snapshots,
                model_params=self.model_params,
                transforms=self.trajectory_transforms,
                use_cuda=self.use_cuda,
                base_quantile=float(self.trajectory_params.get('base_quantile', 0.10)),
                eval_batch_size=int(self.trajectory_params.get('eval_batch_size', 128)),
                id_bias=int(self.buffer.id_bias),
                output_path=trajectory_path
            )
            if self.trvg_confidence_params.get('enabled', False):
                self._apply_current_task_confidence_gate()
            if self.trvg_cas_params.get('enabled', False):
                self._apply_current_task_cas()
        if self.trvg_selection_params.get('use_trajectory_loss', False):
            task_confidence_enabled = \
                trvg_confidence_gate.is_confidence_gate_enabled_for_task(
                    self.trvg_confidence_params, self.seen_tasks
                )
            task_cas_enabled = trvg_ambiguity_shield.is_cas_enabled_for_task(
                self.trvg_cas_params, self.seen_tasks
            )
            if task_cas_enabled:
                print(
                    '[TRVG-STAGE3-CONFIG] task={} source=cas_adjusted_loss '
                    'k=1 skip_reference_model=1'.format(self.seen_tasks)
                )
            elif task_confidence_enabled:
                print(
                    '[TRVG-STAGE3-CONFIG] task={} source=confidence_adjusted_loss '
                    'k=1 skip_reference_model=1'.format(self.seen_tasks)
                )
            else:
                print(
                    '[TRVG-STAGE3-CONFIG] task={} source=trajectory_base_loss '
                    'k=1 skip_reference_model=1'.format(self.seen_tasks)
                )
            trajectory_ref_loss_dic = self._build_trajectory_ref_loss_dic(
                cur_x=cur_x,
                cur_y=cur_y
            )
            reference_losses = np.array(
                list(trajectory_ref_loss_dic.values()), dtype=np.float64
            )
            global_ids = list(trajectory_ref_loss_dic.keys())
            ref_loss_path = os.path.join(
                self.local_path, 'buffer', 'ref_loss_dic' + str(self.seen_tasks) + '.pkl'
            )
            if task_cas_enabled or task_confidence_enabled:
                print(
                    '[TRVG-STAGE3] task={} candidates={} ids={}-{} reference_min={:.8f} '
                    'reference_mean={:.8f} reference_max={:.8f} ref_loss_path={}'.format(
                        self.seen_tasks,
                        len(trajectory_ref_loss_dic),
                        min(global_ids),
                        max(global_ids),
                        float(reference_losses.min()),
                        float(reference_losses.mean()),
                        float(reference_losses.max()),
                        ref_loss_path
                    )
                )
            else:
                print(
                    '[TRVG-STAGE3] task={} candidates={} ids={}-{} base_min={:.8f} '
                    'base_mean={:.8f} base_max={:.8f} ref_loss_path={}'.format(
                        self.seen_tasks,
                        len(trajectory_ref_loss_dic),
                        min(global_ids),
                        max(global_ids),
                        float(reference_losses.min()),
                        float(reference_losses.mean()),
                        float(reference_losses.max()),
                        ref_loss_path
                    )
                )
        else:
            trajectory_ref_loss_dic = None
        if 'beta' in self.train_params:
            temp_data = []
            for i in range(cur_x.shape[0]):
                sp = self.to_pil(cur_x[i, :])
                lab = int(cur_y[i])
                temp_data.append([sp, lab])
            temp_dataset = single_task_dataset.SimpleDataset(
                data=temp_data,
                transforms=self.transforms
            )
            temp_loader = DataLoader(
                temp_dataset, batch_size=self.train_params['batch_size'], drop_last=False, shuffle=False)
            cur_id2logit = utils.compute_id2logit(
                data_loader=temp_loader,
                ref_model=copy.deepcopy(self.model),
                aug_iters=1,
                use_cuda=True
            )
        else:
            cur_id2logit = None
        if self.extra_data_mode is not None and 'next_task' in self.extra_data_mode and next_loader is not None:
            next_x, next_y = next(iter(next_loader))
            next_x = next_x.numpy()
            next_y = next_y.numpy()
        else:
            next_x = None
            next_y = None
        cur_x = cur_x.numpy()
        cur_y = cur_y.numpy()
        if isinstance(self.buffer, coreset_buffer.CoresetBuffer):
            self.buffer.update_buffer(
                task_cnts=self.task_cnts,
                task_id=self.seen_tasks,
                cur_x=cur_x,
                cur_y=cur_y,
                full_cur_x=full_cur_x,
                full_cur_y=full_cur_y,
                cur_id2logit=cur_id2logit,
                next_x=next_x,
                next_y=next_y,
                current_task_ref_loss_dic=trajectory_ref_loss_dic
            )
        elif isinstance(self.buffer, coreset_buffer.UniformBuffer):
            self.buffer.update_buffer(
                task_cnts=self.task_cnts,
                task_id=self.seen_tasks,
                cur_x=cur_x,
                cur_y=cur_y
            )
        else:
            raise ValueError('Invalid buffer type')

    def next_task(self, dump_buffer=False):
        if dump_buffer:
            self.buffer.dump_data(task_id=self.seen_tasks)
        self.seen_tasks += 1
        self.current_task_confidence_gate = None
        self.current_task_cas = None
