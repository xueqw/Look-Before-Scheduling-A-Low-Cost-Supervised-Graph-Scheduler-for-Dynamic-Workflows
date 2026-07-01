import os
import time

import numpy as np
import torch

from config.Params import configs
from env.workflow_scheduling_v3.lib.poissonSampling import sample_poisson_shape
from policy.graph_scheduler import SupervisedGraphTrainer
from train_supervised import make_instances, scenario_tag, set_seed, validation_Org


def default_model_path(args):
    return os.path.join(
        'experiments',
        'teacher_backbone_ablation',
        'models',
        args.teacher.upper(),
        scenario_tag(args),
        '{}_seed{}.pth'.format(args.gnn_version, args.algo_seed),
    )


def main():
    total1 = time.time()
    set_seed(configs.env_seed)

    model_path = configs.model_path or default_model_path(configs)
    if not os.path.exists(model_path):
        raise FileNotFoundError('Actor checkpoint not found: {}'.format(model_path))
    print('[eval] Loading actor: {}'.format(model_path), flush=True)

    total_eval_instances = configs.eval_start_index + configs.test_num
    eval_instances = make_instances(
        configs.validation_seed, total_eval_instances, configs.wf_num)
    configs.valid_dataset = eval_instances[
        :, configs.eval_start_index:(configs.eval_start_index + configs.test_num)]
    configs.GENindex = 0
    configs.indEVALindex = 0
    configs.arr_times = sample_poisson_shape(configs.arr_rate, configs.valid_dataset.shape)

    scheduler = SupervisedGraphTrainer(
        input_dim_wf=configs.input_dim_wf,
        input_dim_vm=configs.input_dim_vm,
        hidden_dim=configs.hidden_dim,
        c_hidden_dim=configs.c_hidden_dim,
        gnn_layers=configs.gnn_layers,
        atten_layers=configs.atten_layers,
        mlp_layers=configs.mlp_layers,
        heads=configs.heads,
        dropout=configs.dropout,
        activate_fn=configs.activate_fn,
    )
    scheduler.actor.load_state_dict(
        torch.load(model_path, map_location=torch.device(configs.device)))
    scheduler.actor.eval()

    print('[eval] Running deterministic evaluation...', flush=True)
    test_flows = []
    for index in range(configs.test_num):
        test_flows.append(validation_Org(index, configs, scheduler.actor, True))

    print(
        'Packaged actor test: mean_flowtime_deterministic: {:.3f}+/-{:.3f}\t'
        'test_instances: {}\t time_elapsed: {:.3f}'.format(
            np.mean(test_flows),
            np.std(test_flows),
            configs.test_num,
            (time.time() - total1) / 3600,
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
