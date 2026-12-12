"""Execute the two theoretical roofline cells without model/GPU setup."""
from pathlib import Path
import ast,json,importlib.util
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
node=next(n for n in ast.parse(Path('lab1/utils/config.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GPU_SPECS' for t in n.targets))
specs=ast.literal_eval(node.value)
config_node=next(n for n in ast.parse(Path('lab1/utils/config.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GEMMA3_270M_CONFIG' for t in n.targets))
config=SimpleNamespace(**{k.arg:ast.literal_eval(k.value) for k in config_node.value.keywords})
spec=importlib.util.spec_from_file_location('lab_visualization','lab1/utils/visualization.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
Path('validation-output').mkdir(exist_ok=True)
for name in ['lab1.ipynb','lab1(colab).ipynb']:
 ns={'GPU_SPECS':specs,'plot_roofline':module.plot_roofline,'plt':plt,'GEMMA3_270M_CONFIG':config}
 notebook=json.loads((Path('lab1')/name).read_text())
 for cell in notebook['cells']:
  source=''.join(cell['source'])
  if cell['cell_type']=='code' and ('def calc_mlp_flops' in source or 'def calc_mlp_io' in source):
   exec(compile(source,name,'exec'),ns)
  if cell['cell_type']=='code' and source.startswith('Ns = [1024, 2048, 4096, 8192]'):
   exec(compile(source,name,'exec'),ns)
   kind='gemv' if 'gemv_roofline_operations' in source else 'gemm'
   vals=list(ns[kind+'_roofline_operations'].values())
   assert len(vals)==4 and all(a<b for a,b in zip(vals,vals[1:]))
   assert all(v<.5 for v in vals) if kind=='gemv' else vals[0]==1024/6
   plt.savefig('validation-output/'+name.replace('.ipynb','')+'-'+kind+'.png',dpi=140);plt.close('all')
 for cell in notebook['cells']:
  source=''.join(cell['source'])
  if cell['cell_type']=='code' and ('mlp_decode_operations =' in source or 'mlp_prefill_operations =' in source):
   exec(compile(source,name,'exec'),ns)
   kind='decode' if 'mlp_decode_operations =' in source else 'prefill'
   vals=list(ns['mlp_'+kind+'_operations'].values())
   assert len(vals)==4 and all(a<b for a,b in zip(vals,vals[1:]))
   plt.savefig('validation-output/'+name.replace('.ipynb','')+'-'+kind+'.png',dpi=140);plt.close('all')
print('BOTH_NOTEBOOK_THEORETICAL_ROOFLINES_EXECUTED; NO_GPU_MEASUREMENTS')
