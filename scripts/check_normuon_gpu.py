"""GPU-регрессия NorMuon: одинаковые входы должны давать побитово одинаковые обновления на всех репликах. Запускать через torchrun; аргумент — путь JSON с результатами."""
import ast,json,os,pathlib,sys,time
import torch,torch.distributed as dist,triton,triton.language as tl
assert (os.getuid(),os.getgid())==(1003,1004)
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
dist.init_process_group('nccl',device_id=device)
source=pathlib.Path(__file__).resolve().parents[1]/'train_gpt_moe_et.py'
names={'_get_autotune_configs','_pid_to_block','XXT_kernel','XXT','ba_plus_cAA_kernel','ba_plus_cAA','polar_express','cautious_wd_and_update_inplace','apply_normuon_variance_reduction','normuon_matrix_norm','normuon_matrix_norm_fake'}
parsed=ast.parse(source.read_text());nodes=[n for n in parsed.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='polar_express_coeffs' for t in n.targets)]
Tensor=torch.Tensor
compile_dynamic=False
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
def compare(value,local_ref=None):
 count=torch.zeros((),device=device,dtype=torch.float64);maximum=torch.zeros((),device=device)
 flat=value.reshape(-1)
 for start in range(0,flat.numel(),4*1024*1024):
  v=flat[start:start+4*1024*1024];ref=v.clone() if local_ref is None else local_ref.reshape(-1)[start:start+4*1024*1024]
  if local_ref is None:dist.broadcast(ref,src=0)
  count.add_((v!=ref).sum());maximum=torch.maximum(maximum,(v.float()-ref.float()).abs().max())
 dist.all_reduce(count,op=dist.ReduceOp.MAX);dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
 return dict(different=int(count.item()),max_abs=maximum.item())
results=[]
for name,shape,split in [('router',(20,32,1664),False),('attn',(80,1664,1664),False),('mlp',(193,3328,1664),True)]:
 torch.manual_seed(4242);x=torch.randn(shape,device=device,dtype=torch.float32)
 assert compare(x)['different']==0
 previous=None
 red_dim=-1 if shape[-2]>=shape[-1] else -2
 second=torch.zeros((*shape[:-1],1),device=device) if red_dim==-1 else torch.zeros((*shape[:-2],1,shape[-1]),device=device)
 param=torch.randn(shape[-2:],device=device,dtype=torch.bfloat16);mantissa=torch.zeros_like(param,dtype=torch.uint16)
 for repeat in range(4):
  output=polar_express(x,split_baddbmm=split)
  row=dict(name=name,repeat=repeat,replicas=compare(output),same_gpu=compare(output,previous) if previous is not None else None)
  variance=apply_normuon_variance_reduction(output.clone(),second,0.95,red_dim)
  row['variance']=compare(variance);row['second_momentum']=compare(second)
  cautious_wd_and_update_inplace(param.view(torch.uint16),mantissa,variance[0],torch.tensor(0.01),torch.tensor(0.02))
  row['updated_parameter']=compare(param);row['mantissa']=compare(mantissa.to(torch.int32))
  del variance
  if rank==0:print('KERNEL_PROBE',json.dumps(row),flush=True)
  results.append(row);previous=output.detach().clone();del output
 del x,previous;torch.cuda.empty_cache()
if rank==0:pathlib.Path(sys.argv[1]).write_text(json.dumps(results,indent=2))
assert all(v is None or v['different']==0 for r in results for k,v in r.items() if k not in {'name','repeat'}), results
dist.destroy_process_group()
