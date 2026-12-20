import math
def gci(c,m,f):
    result=dict(coarse=c,medium=m,fine=f,delta=f-m)
    if (c-m)*(m-f)<=0:
        return dict(result,status='oscillatory' if (c-m)*(m-f)<0 else 'zero difference')
    p=math.log2((c-m)/(m-f))
    if not .5<=p<=3:
        return dict(result,status='order outside range',order=p)
    x=f+(f-m)/(2**p-1)
    return dict(result,status='estimated',order=p,extrapolated=x,gci_pct=125*abs((f-x)/f))
