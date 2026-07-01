import argparse

parser = argparse.ArgumentParser(
    description='Supervised graph scheduler for dynamic workflow scheduling')

# Runtime
parser.add_argument('--device', type=str, default='cpu',
                    help='Processor type, e.g. cpu or cuda:0')
parser.add_argument('--output_dir', type=str, default='./outputs',
                    help='Directory for newly trained actors')
parser.add_argument('--model_path', type=str, default='',
                    help='Actor checkpoint to evaluate; defaults to the packaged ablation model')
parser.add_argument('--eval_start_index', type=int, default=100,
                    help='Start index in the fixed generated instance pool for held-out evaluation')

# Environment
parser.add_argument('--env_seed', type=int, default=0)
parser.add_argument('--validation_seed', type=int, default=2024,
                    help='Seed used to generate validation/test workflow instances')
parser.add_argument('--wf_num', type=int, default=30,
                    help='Number of workflows per problem instance')
parser.add_argument('--wf_size', type=str, default='S')
parser.add_argument('--valid_num', type=int, default=30)
parser.add_argument('--test_num', type=int, default=100)
parser.add_argument('--num_envs', type=int, default=4,
                    help='Number of parallel training instances sampled per epoch')
parser.add_argument('--generateWay', type=str, default='rotation')
parser.add_argument('--env_name', type=str, default='WorkflowScheduling-v3')
parser.add_argument('--traf_type', type=str, default='CONSTANT')
parser.add_argument('--arr_rate', type=lambda x: float(x) / 3600,
                    default=5.4 / 3600,
                    help='Workflow arrival rate per hour; internally converted to per second')
parser.add_argument('--each_vm_type_num', type=int, default=4)
parser.add_argument('--vm_types', type=int, default=6)

# Supervised teacher and training
parser.add_argument('--teacher', type=str, default='sdl', choices=['heft', 'sdl'],
                    help='Supervised teacher: heft or sdl')
parser.add_argument('--num_instances', type=int, default=500,
                    help='Number of teacher-label training instances')
parser.add_argument('--algo_seed', type=int, default=4)
parser.add_argument('--lr_a', type=float, default=1e-4)
parser.add_argument('--weight_decay', type=float, default=0.0)
parser.add_argument('--max_updates', type=int, default=5,
                    help='Number of supervised training epochs')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--log_interval', type=int, default=1)
parser.add_argument('--label_smoothing', type=float, default=0.0)
parser.add_argument('--distill_T', type=float, default=0.0)
parser.add_argument('--grad_clip', type=float, default=0.0)
parser.add_argument('--entloss_coef', type=float, default=0.0)
parser.add_argument('--drift_analysis', type=int, default=0)

# Graph scheduler architecture
parser.add_argument('--gnn_version', type=str, default='gatv2',
                    choices=['gat', 'gatv2'],
                    help='Graph attention backbone')
parser.add_argument('--gnn_layers', type=int, default=2)
parser.add_argument('--mlp_layers', type=int, default=4)
parser.add_argument('--input_dim_wf', type=int, default=3)
parser.add_argument('--input_dim_vm', type=int, default=4)
parser.add_argument('--hidden_dim', type=int, default=128)
parser.add_argument('--c_hidden_dim', type=int, default=128)
parser.add_argument('--atten_layers', type=int, default=1)
parser.add_argument('--heads', type=int, default=1)
parser.add_argument('--dropout', type=float, default=0.0)
parser.add_argument('--activate_fn', type=str, default='relu')
parser.add_argument('--actor_atten_layers', type=int, default=0)
parser.add_argument('--actor_pointer', type=int, default=0)

# Feature normalization and graph construction flags used by the simulator/model.
parser.add_argument('--normalize', type=bool, default=True)
parser.add_argument('--normalize_features', type=tuple,
                    default=(3, 39186, 105873, 19593, 50000, 48, 1))
parser.add_argument('--normalize_wf', type=tuple, default=(3, 39186, 105873))
parser.add_argument('--normalize_vm', type=tuple, default=(19593, 50000, 48, 1))
parser.add_argument('--normalize_advantage', type=bool, default=False)
parser.add_argument('--normalize_rewards', type=int, default=1000)
parser.add_argument('--require_estimated_features', type=int, default=1)
parser.add_argument('--require_mean', type=int, default=0)
parser.add_argument('--require_undirected', type=int, default=1)
parser.add_argument('--remove_completed', type=int, default=0)
parser.add_argument('--require_clip_value', type=float, default=4)

# Internal compatibility fields retained by policy/graph_scheduler.py.
# They are not part of the paper's supervised training entrypoint.
parser.add_argument('--lr_c', type=float, default=1e-3)
parser.add_argument('--n_epochs', type=int, default=1)
parser.add_argument('--epochs_a', type=int, default=1)
parser.add_argument('--epochs_c', type=int, default=4)
parser.add_argument('--warmup_critic', type=int, default=50)
parser.add_argument('--warmup_steps', type=int, default=3000)
parser.add_argument('--window_steps', type=int, default=256)
parser.add_argument('--eps_clip', type=float, default=0.2)
parser.add_argument('--vloss_coef', type=float, default=0.5)
parser.add_argument('--gamma', type=float, default=0.99)
parser.add_argument('--grad_control', type=int, default=0)
parser.add_argument('--entropy_control', type=int, default=0)
parser.add_argument('--entropy_min', type=float, default=0.6)
parser.add_argument('--entropy_max', type=float, default=1.2)
parser.add_argument('--beta_kl', type=float, default=0.0)
parser.add_argument('--beta_kl_after', type=float, default=-1.0)
parser.add_argument('--actor_ramp_updates', type=int, default=0)
parser.add_argument('--actor_start_coef', type=float, default=1.0)
parser.add_argument('--actor_max_coef', type=float, default=1.0)

configs = parser.parse_args()
