import json, numpy as np
r=json.load(open('/work/.tmp/clfeat.json'))
print(len(r), sum('err' in x for x in r))
pos={'t_0f30f6a8':0,'t_4b8f39f7':0,'t_741f6348':0,'t_873c6785':0,'t_9e5161b7':0,'t_e2dff7c6':0,'t_fd852a49':0,
't_8060d42a':1,'t_96c7270c':1,'t_af0bfdf9':1,'t_b08bfc41':1,'t_06c2b854':2,'t_2104601b':2}
def fv(row):
    out=[np.log(row['n']), row['ext']/1000]
    for r in (1000,2000,4000):
        a,b=row[f'A{r}'],row[f'B{r}']
        out += [max(a[1],b[1]), min(a[1],b[1]), max(a[2],b[2]), min(a[2],b[2])]
    return out
names=['logn','ext']+[f'{s}{r}' for r in (1000,2000,4000) for s in ('offmax','offmin','asymax','asymin')]
P=[];N=[];Nm=[]
for x in r:
    if 'err' in x: continue
    if x['kind']=='merge' and x['tid'] in pos:
        for row in x['rows']:
            (P if row['k']==pos[x['tid']] else Nm).append(fv(row))
    elif x['kind']=='no_merge':
        for row in x['rows']: N.append(fv(row))
P,N=np.array(P),np.array(N)
print(len(P),len(N))
for j,n in enumerate(names):
    print(f'{n:10} pos {np.percentile(P[:,j],[10,50,90]).round(2)}  neg {np.percentile(N[:,j],[10,50,90]).round(2)}')
