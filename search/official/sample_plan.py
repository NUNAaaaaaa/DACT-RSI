"""P17-D fixed official subset. No metric or old outcome is used to select groups."""
from storage import *
SEED=291226
COUNT=64
def indices():
    return np.sort(np.random.Generator(np.random.PCG64(SEED)).choice(np.arange(108,2500),size=COUNT,replace=False))
def sample(groups):
    expected=groups[indices()]
    f=ROOT/'subset.csv'
    with f.open('r',encoding='utf8') as r:values=np.loadtxt(r,delimiter=',',dtype=int,skiprows=1)
    must(values.shape==(COUNT,6) and np.array_equal(values[:,0],np.arange(COUNT)) and np.array_equal(values[:,1],indices()) and np.array_equal(values[:,2:],expected),'公开子集编号与冻结清单不一致')
    must(len(np.unique(expected))==256 and not np.intersect1d(expected,groups[:108]).size,'重复或已用地图')
    return expected
if __name__=='__main__':
    _,groups=read_inputs()
    with (ROOT/'subset.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['group','original_group','id0','id1','id2','id3'])
        w.writerows([i,j,*groups[j]] for i,j in enumerate(indices()))
    print(sample(groups).shape)
