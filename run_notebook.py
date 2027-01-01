import json,pathlib,sys,os,time,numpy as np
p=pathlib.Path(__file__).with_name('image_clustering.ipynb').resolve();os.chdir(sys.argv[1] if len(sys.argv)>1 else p.parent);env={}
for i,c in enumerate(json.loads(p.read_text())['cells']):
 if c['cell_type']=='code':
  print('CELL',i,flush=True);t=time.monotonic()
  exec(compile(''.join(c['source']),str(p),'exec'),env)
  print('PASS',i,round(time.monotonic()-t,2),flush=True)
if 'models' in env:
 print('RESULT',json.dumps({n:float(env['f1_score'](env['y_test'],x,average='macro')) for n,x in env['models'].items()}))
else:
 labels=[v for k,v in env.items() if k.startswith('test_labels_')]
 assert len(labels)==7 and all(len(v)==len(env['test_data']) for v in labels)
 print('RESULT',json.dumps({'training_shape':list(env['data'].shape),'test_shape':list(env['test_data'].shape),'runs':len(labels),'predictions_per_run':len(env['test_data'])}))
