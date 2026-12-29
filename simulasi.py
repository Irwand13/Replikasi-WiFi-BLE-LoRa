import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)

# Denah 20 x 10 m = 200 m2, dinding vertikal x=7 dan x=13 (sebagian), horizontal y=5 (sebagian)
WALLS = [((7,0),(7,7)), ((13,3),(13,10)), ((0,5),(5,5)), ((15,5),(20,5))]

def seg_intersect(p1,p2,p3,p4):
    def orient(a,b,c):
        v=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        return 0 if abs(v)<1e-9 else (1 if v>0 else -1)
    o1,o2,o3,o4=orient(p1,p2,p3),orient(p1,p2,p4),orient(p3,p4,p1),orient(p3,p4,p2)
    return o1!=o2 and o3!=o4

def walls_crossed(a,b):
    return sum(seg_intersect(a,b,w[0],w[1]) for w in WALLS)

TECH = {
 'Wi-Fi': dict(anchors=[(3,2.5),(3,7.5),(17,2.5),(17,7.5)], ptx=20, pl0=40, n=2.2, sigma=2.5, sens=-90, loss=0.02, wall=3.0),
 'BLE':   dict(anchors=[(2,2),(2,8),(10,2),(10,8),(18,2),(18,8)], ptx=4, pl0=40, n=2.0, sigma=5.5, sens=-95, loss=0.18, wall=2.0),
 'LoRa':  dict(anchors=[(2.5,2.5),(2.5,7.5),(17.5,2.5),(17.5,7.5)], ptx=14, pl0=31, n=2.6, sigma=3.0, sens=-120, loss=0.05, wall=1.5),
}

def sigma_of(tech,d):
    if tech=='LoRa':
        return 2.0+6.0*np.exp(-d/3.0)   # variabilitas tinggi di jarak dekat
    return TECH[tech]['sigma']

def measure(tech, pts, reps, rng):
    """return RSSI array (len(pts)*reps, n_anchor) dengan NaN untuk missing, dan jarak"""
    cfg=TECH[tech]; out=[]; dists=[]
    for p in pts:
        for a in cfg['anchors']:
            d=max(np.hypot(p[0]-a[0],p[1]-a[1]),0.5)
            mean=cfg['ptx']-cfg['pl0']-10*cfg['n']*np.log10(d)-cfg['wall']*walls_crossed(p,a)
            vals=rng.normal(mean,sigma_of(tech,d),reps)
            miss=(vals<cfg['sens'])|(rng.random(reps)<cfg['loss'])
            vals=np.where(miss,np.nan,vals)
            out.append(vals); dists.append(np.full(reps,d))
    return out,dists

# Titik survei fingerprint (grid 1 m) dan titik uji acak
train_pts=[(x,y) for x in np.arange(0.5,20,1.0) for y in np.arange(0.5,10,1.0)]
test_pts=[tuple(p) for p in rng.uniform([0.5,0.5],[19.5,9.5],size=(200,2))]

def fingerprint(tech,pts,reps,rng):
    cfg=TECH[tech]; rows=[]; labels=[]
    for p in pts:
        base=[]
        for a in cfg['anchors']:
            d=max(np.hypot(p[0]-a[0],p[1]-a[1]),0.5)
            mean=cfg['ptx']-cfg['pl0']-10*cfg['n']*np.log10(d)-cfg['wall']*walls_crossed(p,a)
            base.append((mean,sigma_of(tech,d)))
        for _ in range(reps):
            row=[]
            for mean,sig in base:
                v=rng.normal(mean,sig)
                if v<cfg['sens'] or rng.random()<cfg['loss']: v=-100.0
                row.append(v)
            rows.append(row); labels.append(p)
    return np.array(rows),np.array(labels)

results={}
data={}
for tech in TECH:
    Xtr,ytr=fingerprint(tech,train_pts,5,rng)
    Xte,yte=fingerprint(tech,test_pts,1,rng)
    data[tech]=(Xtr,Xte)
    model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),max_iter=800,random_state=42))
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    err=np.hypot(pred[:,0]-yte[:,0],pred[:,1]-yte[:,1])
    results[tech]=err
    print(tech,'mean',round(err.mean(),3),'median',round(np.median(err),3),'rmse',round(np.sqrt((err**2).mean()),3))

Xtr=np.hstack([data['Wi-Fi'][0],data['LoRa'][0]]); Xte=np.hstack([data['Wi-Fi'][1],data['LoRa'][1]])
_,ytr=fingerprint('Wi-Fi',train_pts,5,np.random.default_rng(1))  # label sama urutannya
yte=np.array(test_pts)
model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),max_iter=800,random_state=42))
model.fit(Xtr,ytr); pred=model.predict(Xte)
err=np.hypot(pred[:,0]-yte[:,0],pred[:,1]-yte[:,1]); results['Fusi Wi-Fi+LoRa']=err
print('Fusi','mean',round(err.mean(),3),'median',round(np.median(err),3),'rmse',round(np.sqrt((err**2).mean()),3))

# Missing rate & coverage & variabilitas per jarak (pengukuran berulang di titik uji)
for tech in TECH:
    vals,dists=measure(tech,test_pts,20,rng)
    allv=np.concatenate(vals); alld=np.concatenate(dists)
    print(tech,'missing%',round(100*np.isnan(allv).mean(),2),'coverage% (RSSI>-85)',round(100*np.nanmean(allv>-85),2))
    for lo,hi in [(0,3),(3,6),(6,10),(10,30)]:
        m=(alld>=lo)&(alld<hi)
        # simpangan baku sisa terhadap rata-rata per pasangan titik-anchor: aproksimasi std total dalam bin dikurangi tren diabaikan
        print(' ',lo,hi,'std',round(np.nanstd(allv[m]),2),'n',m.sum())
