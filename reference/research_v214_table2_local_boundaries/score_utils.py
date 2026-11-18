def equal_table2(x,n):
 """Match frozen Table2 scorer exactly, including last-row padding if needed.
 This is an evaluation convention, not a physical motion continuation rule.
 """
 import numpy as np
 return x[:n].copy()if len(x)>=n else np.concatenate([x,np.repeat(x[-1:],n-len(x),axis=0)])
