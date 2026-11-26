"""Reproduce descriptive E3/E4 test review; no fitting or threshold search."""
from pathlib import Path
import csv
import json
import statistics
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/long/test_20261123'
PREDS = ROOT / 'runs/long/final_test_20261123'
OUT = ROOT / 'results/long/analysis_20261123'

# Appearance notes from manual review of the union of six worst-10 lists.
# Components mean disconnected annotation regions, never a clinical polyp count.
ANNOTATIONS = [
('cju15ptjtppz40988odsm9azx','specular;boundary','Raised central lesion with white reflections; E4 seed 0 misses upper-right border.'),
('cju1dg44i4z3w0801nyz4p6zf','small;border_crop;specular;fold_confusion','Tiny GT strip at left border; both predict a broad upper-left fold instead.'),
('cju1egh885m1l0855ci1lt37c','small;low_contrast','Low-contrast lower-centre lesion; E4 seed 0 predicts an adjacent patch.'),
('cju1ewnoh5z030855vpex9uzt','specular;fold_confusion','Raised lesion and stalk/folds; both include surrounding folds.'),
('cju1fj6axwfp30835ukhuzhw9','boundary;stalk_confusion','Elongated lesion; predictions include lower stalk excluded from GT.'),
('cju2nsmwjlzyl0993jl80chvz','small;specular','Small raised left lesion; E4 seed 0 has an additional right false positive.'),
('cju2oi8sq0i2y0801mektzvw8','large;border_crop;complex_boundary','Very large lobulated GT; both miss much of the left region.'),
('cju2tpfa5uyx408359datxqqj','low_contrast;fold_confusion','Upper-right lesion blends with fold; E4 seed 0 predicts a displaced region.'),
('cju2uzabhs6er0993x3aaf87p','multiple_lobes;specular','Two visible lobes joined in the resized GT; both miss the larger lower-right lobe.'),
('cju2z6ez69g4u0801qwt088lw','large;border_crop;specular','Large left lesion; E4 seed 0 misses foreground and includes right fold.'),
('cju33231uy4gi0993qc7b1jch','boundary;fold_confusion','Notched GT; predictions fill notch and miss a slender upper-right part.'),
('cju34uhepd3dd0799hs8782ad','small;specular;stalk_confusion','Small round lesion on fold/stalk; E4 seed 0 extends far along the fold.'),
('cju3xwpgviwlx0871rwm15q7v','specular;remote_FP','Rounded lower-right lesion with highlights; remote false positives.'),
('cju3y21quj0ir0818kgjagr15','large;border_crop;specular;boundary','Large pale left lesion with washed-out boundary; E4 seed 0 misses border.'),
('cju5ktjwofed70817eg58ef7u','boundary;specular;stalk_confusion','Central rounded lesion; E3 seed 0 extends downward along fold.'),
('cju5thdbrjp1108715xdfx356','small;low_contrast','Small oval centre lesion; E4 seed 0 includes adjacent lower tissue.'),
('cju5xjn5mm78b09871spyqhhr','specular;boundary','Strong white reflection over upper lesion; both miss upper/right GT.'),
('cju5ymyd8mmdc0801ry3by1xr','small;boundary;specular','Small vertical lower-centre lesion; E4 seed 0 misses bottom and includes left tissue.'),
('cju77re6fz5bb0817vp9redjg','boundary;specular;background_clutter','Left lesion blends with fold; yellow material and white highlights visible.'),
('cju7dwe282dc309876rco45ts','large;specular;complex_boundary','Large irregular centre lesion; E4 seed 0 misses upper-right region.'),
('cju7dxffn2eam0817qxosfwch','multiple_lobes;specular','Two visible vertical lobes joined in the resized GT; both miss upper lobe.'),
('cju7ey10f2rvf0871bwbi9x82','boundary;specular;stalk_confusion','Central lesion and long lower fold; E3 seed 0 extends downward.'),
('cju84dsvaklpx098750hp83x4','large;low_contrast;complex_boundary;specular','Broad irregular lower GT; extensive false negatives, particularly E4 seed 0.'),
('cju87nkyrnb970801q84m47yt','boundary;specular;fold_confusion','Oval centre lesion; E4 seed 0 includes a broad upper fold.'),
('cju8c2rqzs5t80850d0zky5dy','large;boundary;specular','Broad lower-right lesion; E4 seed 0 misses left GT and includes upper mucosa.'),
]

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (OUT/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def components(mask):
    unseen = set(map(tuple, np.argwhere(mask)))
    result = []
    while unseen:
        first = unseen.pop(); stack = [first]; region = [first]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nxt = (y+dy, x+dx)
                    if nxt in unseen:
                        unseen.remove(nxt); stack.append(nxt); region.append(nxt)
        if len(region) >= max(16, .01*int(mask.sum())):
            result.append(region)
    return sorted(result, key=len, reverse=True)

def load(exp, seed, ident):
    with np.load(PREDS/f'{exp}_s{seed}_test/predictions/{ident}.npz') as d:
        rgb = np.clip(d['image'].transpose(1,2,0)*[.229,.224,.225]+[.485,.456,.406],0,1)
        return rgb, d['mask']>.5, d['probability']>=.5

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    annotations = {i: (tags,note) for i,tags,note in ANNOTATIONS}
    worst = read(SOURCE/'worst10_review.csv')
    assert set(annotations) == {r['id'] for r in worst}
    write('visual_annotations.csv',[dict(id=i,appearance_tags=t,review_note=n,review_scope='RGB/GT and seed-0 error maps; appearance only') for i,t,n in ANNOTATIONS])
    reviewed=[]
    for r in worst:
        _,gt,pred=load(r['experiment'],int(r['seed']),r['id'])
        tp=int((gt&pred).sum()); fp=int((~gt&pred).sum()); fn=int((gt&~pred).sum())
        comps=components(gt)
        coverage=[float(np.mean([pred[y,x] for y,x in c])) for c in comps]
        r.update(error_category=annotations[r['id']][0],review_note=annotations[r['id']][1],tp=tp,fp=fp,fn=fn,
                 dominant_pixel_error='FP_dominant' if fp>2*fn else 'FN_dominant' if fn>2*fp else 'mixed',
                 retained_GT_components=len(comps),component_GT_coverage=json.dumps(coverage))
        reviewed.append(r)
    write('worst10_reviewed.csv',reviewed)
    paired={}
    for exp in ('E3','E4'):
        for seed in range(3):
            for row in read(SOURCE/f'{exp}_s{seed}_test/per_image.csv'):
                paired.setdefault(row['id'],{}).setdefault(exp,[]).append(float(row['dice']))
    rows=[dict(id=i,E3_mean_dice=statistics.mean(v['E3']),E4_mean_dice=statistics.mean(v['E4']),
               E3_minus_E4=statistics.mean(v['E3'])-statistics.mean(v['E4'])) for i,v in paired.items()]
    write('paired_per_image.csv', sorted(rows,key=lambda r:r['E3_minus_E4']))
    groups=[]
    source=read(SOURCE/'size_groups.csv')
    for exp in ('E3','E4'):
        for group in ('small_lt5pct','medium_5to20pct','large_gt20pct'):
            subset=[r for r in source if r['experiment']==exp and r['size_group']==group]
            if not subset:
                subset=[r for r in source if r['experiment']==exp and r['size_group'].startswith('large')]
            values=[float(r['dice']) for r in subset]
            groups.append(dict(experiment=exp,size_group=group,count=int(subset[0]['count']),dice_mean=statistics.mean(values),dice_std=statistics.stdev(values)))
    write('size_summary.csv',groups)
    tags=sorted({t for _,tags,_ in ANNOTATIONS for t in tags.split(';')})
    write('appearance_counts.csv',[dict(tag=t,unique_reviewed_cases=sum(t in tags.split(';') for _,tags,_ in ANNOTATIONS),denominator=25) for t in tags])
    for page in range(5):
        canvas=Image.new('RGB',(1280,5*300+45),'white'); draw=ImageDraw.Draw(canvas)
        draw.text((12,8),'RGB | GT | E3 seed 0 | E4 seed 0     green=TP red=FP blue=FN; threshold=0.5',fill='black')
        for k,(ident,_,_) in enumerate(ANNOTATIONS[page*5:page*5+5]):
            y=45+k*300; rgb,gt,pred=load('E3',0,ident)
            draw.text((10,y),ident,fill='black')
            tiles=[(rgb*255).astype('uint8'),np.repeat((gt*255).astype('uint8')[...,None],3,axis=2)]
            for exp in ('E3','E4'):
                _,g,p=load(exp,0,ident); colors=np.zeros_like(rgb); colors[g&p]=[0,1,0];colors[~g&p]=[1,0,0];colors[g&~p]=[0,.3,1]
                error=g|p; out=rgb.copy();out[error]=.45*rgb[error]+.55*colors[error]
                tiles.append((out*255).astype('uint8'))
            for col,tile in enumerate(tiles):canvas.paste(Image.fromarray(tile),(col*320+10,y+20))
        canvas.save(OUT/f'worst_union_page_{page+1}.jpg',quality=94)
    summary=dict(unique_worst_cases=25,worst_rows=60,test_images=len(rows),E3_wins=sum(r['E3_minus_E4']>0 for r in rows),
                 E4_wins=sum(r['E3_minus_E4']<0 for r in rows),mean_gap=statistics.mean(r['E3_minus_E4'] for r in rows))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary));print(groups)

if __name__=='__main__':main()
