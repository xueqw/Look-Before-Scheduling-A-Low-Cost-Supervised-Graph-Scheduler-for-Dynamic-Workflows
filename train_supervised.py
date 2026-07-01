from copy import deepcopy
import os
import torch, pickle
import time, random
import numpy as np
from config.Params import configs
import torch.nn as nn
from policy.graph_scheduler import SupervisedGraphTrainer, BatchGraph
from env.workflow_scheduling_v3.simulator_wf import WFEnv
from env.workflow_scheduling_v3.lib.poissonSampling import sample_poisson_shape

device = torch.device(configs.device)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)    

def validation_H(i, args):
    set_seed(args.env_seed)
    args.indEVALindex = i
    env = WFEnv(args.env_name, args, False)
    state_list = env.reset_heuristic()
    while True:
        action = env.HEFT()
        state_list, _, done = env.step_heuristic(action)
        if done:  
            return np.mean(env.all_flowTime)   

def validation_Org(i, args, model, deterministic):
    args.indEVALindex = i
    envs = WFEnv(args.env_name, args, False)
    state_list = envs.reset()
    batch_states = BatchGraph(args.normalize)
    while True:
        with torch.no_grad():
            batch_states.wrapper(*state_list)   # 处理(s,a)
            action, _,_ = model(state_wf = batch_states.wf_features,      ## (batch_szie^2, 2)
                                state_vm = batch_states.vm_features,                 
                                edge_index_wf = batch_states.wf_edges,    
                                edge_index_vm = batch_states.vm_edges,   
                                mask_wf = batch_states.wf_masks,
                                mask_vm = batch_states.vm_masks,



                                batch_wf = batch_states.wf_batchs,
                                batch_vm = batch_states.vm_batchs,
                                candidate_task_index = batch_states.candidate_taskID,
                                deterministic = deterministic)
        state_list, _, done = envs.step(action.item())  
        if done:  
            return np.mean(envs.all_flowTime)   
        
def append_to_nested_lists(nested_lists, new_lists):
    for i in range(len(nested_lists)):
        nested_lists[i].extend(new_lists[i])

def resolve_teacher_memory_path(args, teacher_dir):
    scenario = '{}x{}_{}'.format(
        args.vm_types, args.each_vm_type_num, '{:g}'.format(args.arr_rate * 3600))
    packaged = {
        'HEFT': './experiments/teacher_backbone_ablation/memory/HEFT/HEFT_memory_{}_{}_14253.pkl'.format(
            args.num_instances, scenario),
        'SDL': './experiments/teacher_backbone_ablation/memory/SDL/SDL_memory_{}_{}.pkl'.format(
            args.num_instances, scenario),
    }
    if teacher_dir in packaged:
        if getattr(args, 'distill_T', 0) > 0:
            raise FileNotFoundError(
                'distill_T>0 requires a soft teacher memory, but packaged {} memory '
                'does not include *_soft.pkl files.'.format(teacher_dir))
        memory_path = packaged[teacher_dir]
        if os.path.exists(memory_path):
            return memory_path
        raise FileNotFoundError('Packaged teacher memory not found: {}'.format(memory_path))

    raise ValueError('Unsupported teacher: {}'.format(teacher_dir))

def make_instances(seed, num_instances, wf_num):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 4, (1, num_instances, wf_num))

def scenario_tag(args):
    return '{}x{}_{}'.format(
        args.vm_types, args.each_vm_type_num, '{:g}'.format(args.arr_rate * 3600))

def main():

    # Load dataset
    record = 1e10
    wf_types = 4  
    set_seed(configs.env_seed)
    total_eval_instances = max(configs.valid_num + 1, 100 + configs.test_num)
    _eval_instances = make_instances(
        configs.validation_seed, total_eval_instances, configs.wf_num)
    configs.valid_dataset = _eval_instances[:, :configs.valid_num]
    configs.GENindex = 0
    configs.indEVALindex = 0
    configs.arr_times = sample_poisson_shape(configs.arr_rate, configs.valid_dataset.shape)

    configs.train_dataset = np.random.randint(0,wf_types,(configs.max_updates+1, configs.num_envs, configs.wf_num ))

    # Select teacher memory file (heft | sdl)
    _t = configs.teacher.lower()
    _mem_dir_map = {'heft':'HEFT','sdl':'SDL'}
    _dir = _mem_dir_map.get(_t, 'HEFT')
    _mem_path = resolve_teacher_memory_path(configs, _dir)
    print(f'[teacher] Using {_dir} memory: {_mem_path}', flush=True)
    with open(_mem_path, 'rb') as file:
        _full_mem = pickle.load(file)
        bufferdata = list(_full_mem[:3])      # state_mb, action_mb, reward_mb
        if getattr(configs, 'distill_T', 0) > 0:
            assert len(_full_mem) >= 6, 'distill_T>0 requires --soft memory (6 fields with teacher scores)'
            bufferdata.append(_full_mem[5])   # bufferdata[3] = per-sample teacher score vectors    

    # non-parallel
    meanFlowTimes = []
    for t in range(configs.valid_num):
        meanFlowTime = validation_H(t, configs)
        meanFlowTimes.append(meanFlowTime)

    # # parallel
    # meanFlowTimes = Parallel(n_jobs=-1)(delayed(validation_H)( t, configs ) for t in range(configs.valid_num)) 

    t1 = time.time()
    print('Vlidation at HEFT: mean_flowtime_deterministic: {:.3f}+/-{:.3f}\t time_elapsed: {:.3f}'.\
            format(np.mean(meanFlowTimes), np.std(meanFlowTimes), (t1 - total1)/3600), flush=True)    

    # Build policy
    set_seed(configs.algo_seed)
    algos = SupervisedGraphTrainer(input_dim_wf = configs.input_dim_wf,
                    input_dim_vm= configs.input_dim_vm,           
                    hidden_dim= configs.hidden_dim,
                    c_hidden_dim= configs.c_hidden_dim,
                    gnn_layers= configs.gnn_layers,
                    atten_layers = configs.atten_layers,  
                    mlp_layers= configs.mlp_layers,                                                                               
                    heads= configs.heads,
                    dropout= configs.dropout,     
                    activate_fn = configs.activate_fn,   
                    )

    # non-parallel
    best_actor_state = None
    epoch_actor_states = []   # Analysis B: actor snapshot at end of each epoch
    meanFlowTimes = []
    for t in range(configs.valid_num):
        meanFlowTime = validation_Org(t, configs, algos.actor, True)
        meanFlowTimes.append(meanFlowTime)

    # # parallel
    # meanFlowTimes = Parallel(n_jobs=-1)(delayed(validation_Org)( t, configs, algos.actor, True ) for t in range(configs.valid_num)) 

    if np.mean(meanFlowTimes) < record:
        record = deepcopy(np.mean(meanFlowTimes))
        best_actor_state = deepcopy(algos.actor.state_dict())
    t1 = time.time()
    print('Vlidation at update-{}: mean_flowtime_deterministic: {:.3f}+/-{:.3f}\t record: {:.3f}\t time_elapsed: {:.3f}'.\
            format(str(0), np.mean(meanFlowTimes), np.std(meanFlowTimes), record, (t1 - total1)/3600), flush=True)

    cross_losses = []
    ent_losses = []
    batch_states = BatchGraph(configs.normalize)
    criterion = nn.CrossEntropyLoss(label_smoothing=configs.label_smoothing)
    memory_lens = len(bufferdata[0])
    for i_update in range(configs.max_updates):   
        indices = np.random.permutation(np.arange(configs.warmup_steps, memory_lens-configs.warmup_steps)) 
        start_idx = 0
        cross_loss = []
        ent_loss = []
        while start_idx < len(indices): 
            end_idx = min(start_idx + configs.batch_size, len(indices))

            temp_states = []
            for k in indices[start_idx:end_idx]:
                state_list = bufferdata[0][k]
                batch_states.wrapper(*state_list)   
                temp_states.append(deepcopy(batch_states))
            temp_actions = torch.tensor([bufferdata[1][k] for k in indices[start_idx:end_idx]], dtype=torch.int32).to(device)

            batch_states = BatchGraph(configs.normalize).batch_process(temp_states)

            dists, e_loss = algos.actor.eval_dists(state_wf = batch_states.wf_features,     
                                state_vm = batch_states.vm_features,                 
                                edge_index_wf = batch_states.wf_edges,    
                                edge_index_vm = batch_states.vm_edges,   
                                mask_wf = batch_states.wf_masks,
                                mask_vm = batch_states.vm_masks,
                                batch_wf = batch_states.wf_batchs,
                                batch_vm = batch_states.vm_batchs,
                                candidate_task_index = batch_states.candidate_taskID
                                ) 

            e_loss = torch.mean(e_loss) # - ent_loss.clone()
            ent_loss.append(e_loss.item())

            p_loss = criterion(dists, temp_actions.long())

            if configs.entloss_coef>0:
                loss = p_loss - configs.entloss_coef*e_loss
            else:
                loss = p_loss
            cross_loss.append(p_loss.item())
            algos.optimizer_actor.zero_grad()
            loss.backward()
            if configs.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(algos.actor.parameters(), max_norm=configs.grad_clip)
            algos.optimizer_actor.step()
            if configs.require_clip_value > 1: 
                for param in algos.actor.parameters():
                    param.data = torch.clamp(param.data, -configs.require_clip_value, configs.require_clip_value)            
            start_idx += configs.batch_size
        cross_losses.append(cross_loss)
        ent_losses.append(ent_loss)
        t1=time.time()
        print('Episode-{}: p_loss: {:.3f}\t e_loss: {:.3f}\t time_elapsed: {:.2f}'.format(str(i_update+1),\
                            np.mean(cross_loss), np.mean(ent_loss),(t1 - total1)/3600), flush=True)
        if configs.drift_analysis:
            epoch_actor_states.append(deepcopy(algos.actor.state_dict()))
        if (i_update + 1) % configs.log_interval == 0:

            # non-parallel
            meanFlowTimes = []
            for t in range(configs.valid_num):
                meanFlowTime = validation_Org(t, configs,algos.actor, True)
                meanFlowTimes.append(meanFlowTime)

            if np.mean(meanFlowTimes) < record:
                _ls_tok = ('_ls{}'.format(configs.label_smoothing) if getattr(configs, 'label_smoothing', 0) else '') + ('_dT{}'.format(configs.distill_T) if getattr(configs, 'distill_T', 0) else '')
                os.makedirs(configs.output_dir, exist_ok=True)
                _snap_name = 'actor_{}_{}_seed{}{}.pth'.format(
                    configs.teacher, configs.gnn_version, configs.algo_seed, _ls_tok)
                _snap_name = '{}_{}'.format(scenario_tag(configs), _snap_name)
                torch.save(algos.actor.state_dict(), os.path.join(configs.output_dir, _snap_name))
                record = deepcopy(np.mean(meanFlowTimes))
                best_actor_state = deepcopy(algos.actor.state_dict())
            t1 = time.time()
            print('Vlidation at update-{}: mean_flowtime_deterministic: {:.3f}+/-{:.3f}\t record: {:.3f}\t time_elapsed: {:.3f}'.\
                  format(str(i_update+1), np.mean(meanFlowTimes), np.std(meanFlowTimes), record, (t1 - total1)/3600), flush=True)

    # Held-out test evaluation: generated from a disjoint slice of the fixed seed pool.
    _test_start = 100
    configs.valid_dataset = _eval_instances[:, _test_start:(_test_start + configs.test_num)]
    set_seed(configs.env_seed)
    configs.arr_times = sample_poisson_shape(configs.arr_rate, configs.valid_dataset.shape)
    if best_actor_state is not None:
        algos.actor.load_state_dict(best_actor_state)
    test_flows = []
    for t in range(configs.test_num):
        test_flows.append(validation_Org(t, configs, algos.actor, True))
    t1 = time.time()
    print('Test at best-record actor: mean_flowtime_deterministic: {:.3f}+/-{:.3f}\t test_instances: {}\t time_elapsed: {:.3f}'.\
            format(np.mean(test_flows), np.std(test_flows), configs.test_num, (t1 - total1)/3600), flush=True)

    # === Analysis B: per-epoch policy drift (only if --drift_analysis) ===
    if configs.drift_analysis and len(epoch_actor_states) >= 2:
        _rng = np.random.RandomState(12345)
        _nsamp = min(4000, memory_lens)
        _samp = _rng.choice(memory_lens, size=_nsamp, replace=False)
        _chunks = []
        _s = 0
        while _s < _nsamp:
            _e = min(_s + configs.batch_size, _nsamp)
            _temp = []
            for _k in _samp[_s:_e]:
                _bg = BatchGraph(configs.normalize)
                _bg.wrapper(*bufferdata[0][_k])
                _temp.append(deepcopy(_bg))
            _chunks.append(BatchGraph(configs.normalize).batch_process(_temp))
            _s = _e
        _epoch_probs = []
        for _st in epoch_actor_states:
            algos.actor.load_state_dict(_st)
            algos.actor.eval()
            _probs = []
            for _bb in _chunks:
                with torch.no_grad():
                    _d, _ = algos.actor.eval_dists(state_wf=_bb.wf_features,
                        state_vm=_bb.vm_features, edge_index_wf=_bb.wf_edges,
                        edge_index_vm=_bb.vm_edges, mask_wf=_bb.wf_masks,
                        mask_vm=_bb.vm_masks, batch_wf=_bb.wf_batchs,
                        batch_vm=_bb.vm_batchs, candidate_task_index=_bb.candidate_taskID)
                _probs.append(torch.softmax(_d, dim=-1).cpu())
            _epoch_probs.append(torch.cat(_probs, dim=0))
        print('--- Drift analysis ({} sampled states) ---'.format(_nsamp), flush=True)
        for _i in range(1, len(_epoch_probs)):
            _p = _epoch_probs[_i-1]; _q = _epoch_probs[_i]
            _disag = (_p.argmax(-1) != _q.argmax(-1)).float().mean().item()
            _tv = (0.5 * (_p - _q).abs().sum(-1)).mean().item()
            _kl = (_q * (torch.log(_q + 1e-10) - torch.log(_p + 1e-10))).sum(-1).mean().item()
            print('Drift epoch-{}->epoch-{}: argmax_disagree: {:.4f}\t TV: {:.4f}\t KL: {:.4f}'.format(
                _i, _i+1, _disag, _tv, _kl), flush=True)

if __name__ == '__main__':
    total1 = time.time()
    main()
    total2 = time.time()
    print('>>>Overall Runtime is ', (total2 - total1)/3600, ' hours', flush=True)
