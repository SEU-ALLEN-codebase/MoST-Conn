"""Real-data Fig. 3f-g. Python 3; run this file from any working directory.

Dependencies: numpy pandas scipy matplotlib scikit-image pynrrd adjustText.
Configure complete Linux paths directly in main(); no command-line arguments.
CCF downloads are official 2017 annotation and average template, 50 um.
"""
from pathlib import Path
import ast, json, hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from skimage.measure import marching_cubes
import nrrd
from adjustText import adjust_text
from audit_panel_alignment import require_matplotlib_panel_alignment

COLORS = ['#609873', '#9976aa', '#c29255', '#5487a9']
SOURCE, TARGET = '#368e9d', '#d48b51'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'axes.linewidth':.8,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})

def read_matrix(path, labels=None):
    d=pd.read_csv(path,index_col=0)
    assert d.index.is_unique and d.columns.is_unique and set(d.index)==set(d.columns)
    if labels is None: labels=d.index
    assert set(labels)==set(d.index)
    d=d.loc[labels,labels].astype(float)
    assert np.isfinite(d.values).all()
    return d

def tree_records(path):
    raw=json.loads(path.read_text(encoding='utf-8-sig'))
    if isinstance(raw, list):
        if not all('structure_id_path' in item for item in raw):
            raise ValueError('Flat anatomy tree must contain structure_id_path')
        for item in raw:
            ancestry=item['structure_id_path']
            if isinstance(ancestry,str):
                item['structure_id_path']=[int(x) for x in ancestry.strip('/').split('/') if x]
        return raw
    records=[]
    def walk(node, ancestors):
        row={k:v for k,v in node.items() if k!='children'}
        row['structure_id_path']=ancestors+[node['id']]
        records.append(row)
        for child in node.get('children',[]): walk(child,row['structure_id_path'])
    for root in raw['msg']: walk(root,[])
    return records

def analyze(settings, tree):
    paths=dict(connectivity=settings.connectivity_path, gene=settings.gene_path,
               spatial_distance=settings.spatial_distance_path,
               spatial_closeness=settings.spatial_closeness_path,
               ontological_similarity=settings.ontology_path)
    c=read_matrix(paths['connectivity']); g=read_matrix(paths['gene'],c.index)
    assert c.shape==(185,185) and (c.values>=0).all()
    anatomy={x['acronym']:x for x in tree}
    syntax=ast.parse(settings.config_path.read_text(encoding='utf-8-sig'))
    categories=next(ast.literal_eval(node.value) for node in syntax.body
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BSTRUCTS13' for t in node.targets))
    mapping=pd.Series({region:next((categories[k] for k in reversed(anatomy[region]['structure_id_path']) if k in categories),None)
                       for region in c.index})
    if mapping.isna().any():
        raise ValueError('Some matrix regions have no BSTRUCTS13 ancestor')
    mapping.rename_axis('region').rename('structure').to_csv(settings.output/'region_mapping.csv')
    for a,s in mapping.items(): assert anatomy[s]['id'] in anatomy[a]['structure_id_path'], (a,s)
    optional={k:read_matrix(p,c.index) for k,p in paths.items() if k not in ['gene','connectivity'] and p.exists()}
    threshold=float(c.values.mean()+3*c.values.std(ddof=0))
    off=~np.eye(len(c),dtype=bool); connected=c.values[off&(c.values>0)]
    rows=[]
    for group in mapping.unique():
        members=mapping[mapping==group].index
        cc=c.loc[members,members].values; gg=g.loc[members,members].values
        m=~np.eye(len(members),dtype=bool); gm=float(gg[m].mean())
        positive=cc[m&(cc>0)]; gp=float(gg[m&(cc>0)].mean())
        for a in members:
            for b in members:
                if a==b: continue
                cv=float(c.loc[a,b]); gv=float(g.loc[a,b])
                row=dict(case_id='',source_id=anatomy[a]['id'],source_acronym=a,source_full_name=anatomy[a]['name'],
                  target_id=anatomy[b]['id'],target_acronym=b,target_full_name=anatomy[b]['name'],parent_structure=group,
                  connectivity_strength=cv,ln_connectivity_strength=np.log(cv) if cv>0 else np.nan,
                  reverse_connectivity_strength=float(c.loc[b,a]),transcriptomic_similarity=gv,
                  structure_mean_transcriptomic_similarity=gm,regional_transcriptomic_component=gv-gm,
                  connected_structure_mean_transcriptomic_similarity=gp,regional_component_connected_background=gv-gp,
                  whole_brain_connectivity_percentile=percentileofscore(connected,cv,kind='mean') if cv>0 else np.nan,
                  within_structure_connectivity_percentile=percentileofscore(positive,cv,kind='mean') if cv>0 else np.nan,
                  within_structure_transcriptomic_percentile=percentileofscore(gg[m],gv,kind='mean'),selection_reason='')
                for key in ['spatial_distance','spatial_closeness','ontological_similarity']:
                    row[key]=float(optional[key].loc[a,b]) if key in optional else np.nan
                rows.append(row)
    allpairs=pd.DataFrame(rows); strong=allpairs[allpairs.connectivity_strength>threshold].copy()
    strong=strong.sort_values(['parent_structure','regional_transcriptomic_component','transcriptomic_similarity','connectivity_strength'],ascending=[True,True,True,False])
    chosen=[]
    for group in ['STR','TH','HY']:
        pool=strong[(strong.parent_structure==group)&(strong.regional_transcriptomic_component<0)]
        if pool.empty: pool=strong[(strong.parent_structure=='PAL')&(strong.regional_transcriptomic_component<0)]
        used={frozenset((r.source_acronym,r.target_acronym)) for r in chosen}
        pool=pool[[frozenset((r.source_acronym,r.target_acronym)) not in used for r in pool.itertuples()]]
        if pool.empty: continue
        row=pool.iloc[0].copy(); row['selection_reason']=f'Minimum negative delta G among strong {group} projections; ties: lower G, then higher C.'
        chosen.append(row)
    low=pd.DataFrame(chosen)
    # High similarity = upper quartile of all cortical off-diagonal G; nearest
    # to the geometric mean strength of the three low-similarity cases.
    cortex=allpairs[allpairs.parent_structure=='Isocortex']
    high=strong[(strong.parent_structure=='Isocortex')&(strong.transcriptomic_similarity>=cortex.transcriptomic_similarity.quantile(.75))].copy()
    target_log=float(low.ln_connectivity_strength.mean())
    high['match']=abs(high.ln_connectivity_strength-target_log)
    row=high.sort_values(['match','transcriptomic_similarity'],ascending=[True,False]).iloc[0].drop('match')
    row['selection_reason']='Upper quartile cortical G; smallest absolute ln(C) difference from geometric-mean C of selected low-G cases.'
    chosen.append(row); selected=pd.DataFrame(chosen).reset_index(drop=True)
    selected['case_id']=[f'{i+1:02}' for i in range(len(selected))]
    for _,r in selected.iterrows():
        idx=(strong.source_id==r.source_id)&(strong.target_id==r.target_id)
        strong.loc[idx,['case_id','selection_reason']]=[r.case_id,r.selection_reason]
    strong.loc[strong.selection_reason=='','selection_reason']='All intra-structure off-diagonal pairs exceeding the original threshold.'
    allpairs.to_csv(settings.output/'all_intrastructure_pairs.csv',index=False)
    strong.to_csv(settings.output/'all_intrastructure_strong_projections.csv',index=False)
    selected.to_csv(settings.output/'representative_strong_projections.csv',index=False)
    match=low[['source_acronym','target_acronym','connectivity_strength','ln_connectivity_strength']].copy()
    match['control_C']=row.connectivity_strength
    match['control_minus_case_C']=row.connectivity_strength-match.connectivity_strength
    match['control_minus_case_lnC']=row.ln_connectivity_strength-match.ln_connectivity_strength
    match['control_relative_difference_percent']=100*(row.connectivity_strength/match.connectivity_strength-1)
    match.to_csv(settings.output/'control_matching.csv',index=False)
    audit=dict(threshold=threshold,ln_threshold=float(np.log(threshold)),threshold_population='all 34225 matrix entries, including diagonal and zeros; ddof=0',
      full_offdiagonal_pairs=int(off.sum()),full_connected_pairs=len(connected),intrastructure_pairs=len(allpairs),intrastructure_connected_pairs=int((allpairs.connectivity_strength>0).sum()),
      intrastructure_strong_counts=strong.groupby('parent_structure').size().to_dict(),
      matrix_direction='Rows=source, columns=target; combine_matrix.py axis labels and filter_connectivity.py label-preserving subsetting.',
      bilateral_definition='(ipsilateral + contralateral)/2, not sum despite filename',
      delta_G_background='All within-structure off-diagonal pairs, including unconnected pairs; differs from existing Fig4 OLS connected-only background.',
      control_geometric_mean_target_C=float(np.exp(target_log)),control_absolute_log_mismatch=float(abs(row.ln_connectivity_strength-target_log)),
      input_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items() if p.exists()})
    return allpairs,strong,selected,audit

def save(fig,name,settings,axes=None):
    fig.canvas.draw()
    options={}
    if len(fig.axes)>=8:
        offset=len(fig.axes)-8
        ids=[f'p{i}' for i in range(len(fig.axes))]
        options=dict(panel_ids=ids,
          row_groups=[[ids[offset+i],ids[offset+i+2]] for i in [0,1,4,5]],
          column_groups=[[ids[offset+i],ids[offset+i+4]] for i in range(4)])
    require_matplotlib_panel_alignment(fig,json_out=settings.output/f'{name}.alignment.json',strict=True,
                                      **options)
    fig.savefig(settings.output/f'{name}.png',dpi=600,facecolor='white')
    plt.close(fig)

def scatter(ax,pairs,cases,threshold,raw=False):
    d=pairs[pairs.connectivity_strength>0]
    key='transcriptomic_similarity' if raw else 'regional_transcriptomic_component'
    ax.scatter(d.ln_connectivity_strength,d[key],s=4,color='#aaaaaa',alpha=.28,rasterized=True,linewidths=0)
    ax.axvline(np.log(threshold),color='#aa7967',ls='--',lw=.8)
    if not raw:
        ax.axhline(0,color='.5',ls='--',lw=.7)
        ax.fill_between([np.log(threshold),3],-.48,0,color='#f5e9df',alpha=.75,zorder=0)
    ax.set(xlim=(d.ln_connectivity_strength.min()-.6,3),ylim=(.28,1.04) if raw else (-.48,.28),
           xlabel='ln(connectivity strength)',ylabel='Transcriptomic similarity, G' if raw else 'Regional transcriptomic component, ΔG')
    ax.set_box_aspect(1)
    targets=[(-11,.61),(-11,.40),(-17,.75),(-16,.97)] if raw else [(-13,-.15),(-12,-.36),(-17,-.25),(-18,.24)]
    for k,r in cases.iterrows():
        ax.scatter(r.ln_connectivity_strength,r[key],s=40,color=COLORS[k],edgecolor='white',linewidth=.7,zorder=5)
        ax.annotate(f'{r.case_id}  {r.source_acronym} → {r.target_acronym}',xy=(r.ln_connectivity_strength,r[key]),
          xytext=targets[k],fontsize=8,color=COLORS[k],va='center',ha='left',
          arrowprops=dict(arrowstyle='-',color=COLORS[k],lw=.65,shrinkA=5,shrinkB=5),zorder=6)
    ax.text(.025,.035,f'{len(d):,} directed connections',transform=ax.transAxes,fontsize=7,color='.4')


def masks_and_meshes(settings,tree,cases):
    annotation,h=nrrd.read(str(settings.annotation_path))
    template,ht=nrrd.read(str(settings.template_path))
    assert annotation.shape==template.shape==(264,160,228)
    assert np.allclose(h['space directions'],np.eye(3)*50) and np.allclose(h['space directions'],ht['space directions'])
    masks={}; meshes={}; points={}; records=[]
    acr={x['acronym']:x for x in tree}
    names=set(cases.source_acronym)|set(cases.target_acronym)|set(cases.parent_structure)
    left=np.arange(annotation.shape[2])[None,None,:]<annotation.shape[2]//2
    masks['brain']=annotation>0
    for name in sorted(names):
        rid=acr[name]['id']; ids=[x['id'] for x in tree if rid in x['structure_id_path']]
        mask=np.isin(annotation,ids)&left
        assert mask.any(),f'No CCF voxels for {name}'
        masks[name]=mask
        coords=np.argwhere(mask); centroid=coords.mean(0)
        interior=coords[np.argmin(((coords-centroid)**2).sum(1))]
        points[name]=interior*.05
        records.append(dict(acronym=name,structure_id=rid,voxel_count=int(mask.sum()),
          centroid_AP_mm=float(centroid[0]*.05),centroid_DV_mm=float(centroid[1]*.05),centroid_LR_mm=float(centroid[2]*.05),
          arrow_AP_mm=float(interior[0]*.05),arrow_DV_mm=float(interior[1]*.05),arrow_LR_mm=float(interior[2]*.05)))
    for name,mask in masks.items():
        step=3 if name=='brain' else (2 if name in set(cases.parent_structure) else 1)
        v,f,_,_=marching_cubes(mask.astype(np.uint8),.5,spacing=(.05,.05,.05),step_size=step)
        meshes[name]=(v,f)
    pd.DataFrame(records).to_csv(settings.output/'atlas_region_coordinates.csv',index=False)
    return annotation,template,masks,meshes,points

def anatomy3d(ax,r,meshes,points,cmin,cmax):
    for name,color,alpha in [('brain','#c8cdd0',.035),(r.parent_structure,'#999fa3',.07),(r.source_acronym,SOURCE,.85),(r.target_acronym,TARGET,.85)]:
        v,f=meshes[name]
        # Display AP horizontally, LR in depth, dorsal upwards.
        vv=v[:,[0,2,1]].copy(); vv[:,2]*=-1
        pc=Poly3DCollection(vv[f],facecolor=color,edgecolor='none',alpha=alpha,rasterized=True)
        ax.add_collection3d(pc)
    a=points[r.source_acronym][[0,2,1]]*np.array([1,1,-1]); b=points[r.target_acronym][[0,2,1]]*np.array([1,1,-1])
    width=.8+1.2*(r.connectivity_strength-cmin)/max(cmax-cmin,1e-10)
    ax.quiver(*a,*(b-a),color='#454545',linewidth=width,arrow_length_ratio=.22)
    ax.set(xlim=(0,13.2),ylim=(0,11.4),zlim=(-8,0))
    ax.set_box_aspect((13.2,11.4,8),zoom=1.4); ax.view_init(elev=25,azim=-65); ax.set_proj_type('ortho'); ax.set_axis_off()
    xa,ya,_=proj3d.proj_transform(*a,ax.get_proj()); xb,yb,_=proj3d.proj_transform(*b,ax.get_proj())
    ax.annotate('',xy=(xb,yb),xytext=(xa,ya),arrowprops=dict(arrowstyle='->',color='#333333',lw=width))
    for (x,y),name,color,loc in [((xa,ya),r.source_acronym,SOURCE,(.12,.85)),((xb,yb),r.target_acronym,TARGET,(.73,.85))]:
        ax.annotate(name,xy=(x,y),xytext=loc,textcoords='axes fraction',color=color,fontsize=8,
          arrowprops=dict(arrowstyle='-',color=color,lw=.6),ha='center')
    ax.text2D(.03,.04,'AP → posterior  |  DV ↓ ventral',transform=ax.transAxes,fontsize=6,color='.4')

def quant(ax,r,color):
    ax.plot([r.transcriptomic_similarity,r.structure_mean_transcriptomic_similarity],[0,0],color='.65',lw=1.3)
    ax.scatter(r.structure_mean_transcriptomic_similarity,0,s=28,facecolor='white',edgecolor='.4',zorder=3)
    ax.scatter(r.transcriptomic_similarity,0,s=30,color=color,zorder=4)
    ax.set(xlim=(.35,1.02),ylim=(-.6,.6),yticks=[],xticks=[.4,.6,.8,1.],xlabel='Transcriptomic similarity')
    ax.spines['left'].set_visible(False); ax.tick_params(labelsize=7)

def in_mask_slice_anchor(mask):
    """Return the center of the foreground pixel nearest to the slice centroid.

    mask uses display row/column order. Coordinates follow imshow extent:
    x=(column+0.5)*0.05 mm, y=(row+0.5)*0.05 mm.
    Equal-distance ties use NumPy row-major order deterministically.
    """
    pixels = np.argwhere(mask)
    if not len(pixels):
        raise ValueError('Cannot place an arrow endpoint in an empty mask')
    centroid = pixels.mean(axis=0)
    chosen = pixels[np.argmin(np.sum((pixels-centroid)**2, axis=1))]
    row, col = map(int, chosen)
    assert bool(mask[row, col]), 'Arrow anchor must be inside its region mask'
    xy = (chosen[::-1] + 0.5) * 0.05
    check = np.floor(xy[::-1] / 0.05).astype(int)
    assert np.array_equal(check, chosen) and bool(mask[tuple(check)])
    audit = dict(row=row, column=col, x_mm=float(xy[0]), y_mm=float(xy[1]),
                 centroid_row=float(centroid[0]), centroid_column=float(centroid[1]),
                 displacement_from_centroid_um=float(np.linalg.norm(chosen-centroid)*50),
                 endpoint_inside_mask=True)
    return xy, audit


def draw_atlas_section(ax,r,cases,template,masks,label_size=7,common_height=None,template_vmax=None):
    """Render the original real CCF section and return its unchanged slice audit."""
    sm=masks[r.source_acronym]; tm=masks[r.target_acronym]
    candidates=[]
    for dim in [2,0,1]:
        sums=tuple(i for i in range(3) if i!=dim)
        cs=sm.sum(sums); ct=tm.sum(sums)
        score=np.minimum(cs/max(cs.max(),1),ct/max(ct.max(),1))
        candidates.append((float(score.max()),dim,int(score.argmax()),cs,ct))
    _,dim,ix,counts_s,counts_t=max(candidates,key=lambda x:x[0])
    assert counts_s[ix]>0 and counts_t[ix]>0,'Separate section display required'
    def section(volume):
        data=np.take(volume,ix,axis=dim)
        return data if dim==0 else data.T
    plane={0:'Coronal',1:'Horizontal',2:'Sagittal'}[dim]
    coord={0:'AP',1:'DV',2:'LR'}[dim]
    sl=section(template); height,width=np.array(sl.shape)*.05
    extent=(0,width,height,0)
    display_height=8 if dim!=1 else 11.4
    if common_height is not None: display_height=max(display_height,common_height)
    ax.imshow(np.zeros((2,2)),cmap='gray',vmin=0,vmax=1,extent=(0,13.2,display_height,0))
    ax.imshow(sl,cmap='gray',origin='upper',extent=extent,vmin=0,vmax=np.percentile(template,99.5) if template_vmax is None else template_vmax,aspect='equal')
    for mask,color in [(sm,SOURCE),(tm,TARGET)]:
        data=section(mask); rgba=np.zeros(data.shape+(4,)); rgba[data]=to_rgba(color,.7)
        ax.imshow(rgba,origin='upper',extent=extent); ax.contour(data,levels=[.5],colors=[color],linewidths=.6,origin='upper',extent=extent)
    sp, source_anchor = in_mask_slice_anchor(section(sm))
    tp, target_anchor = in_mask_slice_anchor(section(tm))
    ax.annotate('',xy=tp,xytext=sp,arrowprops=dict(arrowstyle='->',color='white',shrinkA=0,shrinkB=0,lw=.9+1.1*(r.connectivity_strength-cases.connectivity_strength.min())/max(float(np.ptp(cases.connectivity_strength)),1e-10)))
    ax.plot([.7,2.7],[height-.7,height-.7],color='white',lw=1.5)
    ax.text(1.7,height-1.1,'2 mm',ha='center',color='white',fontsize=label_size)
    directions={0:('L','R','D','V'),1:('A','P','L','R'),2:('A','P','D','V')}[dim]
    for label,pos,ha,va in zip(directions,[(.02,.97),(.98,.97),(.5,.97),(.5,.03)],['left','right','center','center'],['top','top','top','bottom']):
        ax.text(*pos,label,color='white',transform=ax.transAxes,fontsize=8 if label_size==7 else label_size,ha=ha,va=va)
    ax.set(xlim=(0,13.2),ylim=(display_height,0)); ax.set_facecolor('black')
    ax.set_axis_off()
    record=dict(case_id=r.case_id,slice_axis=coord,slice_index=ix,coordinate_mm=ix*.05,source_pixels=int(counts_s[ix]),target_pixels=int(counts_t[ix]),
      source_acronym=r.source_acronym,target_acronym=r.target_acronym,
      **{'source_'+key:value for key,value in source_anchor.items()},
      **{'target_'+key:value for key,value in target_anchor.items()})
    return record, plane, coord, ix


def draw_g(fig,box,cases,meshes,points,settings,mode,template,masks):
    x0,y0,w,h=box; comparable=[]; slice_records=[]
    for k,r in cases.iterrows():
        col=k%2; row=k//2
        left=x0+col*w/2; bottom=y0+(1-row)*h/2; cw=w/2; ch=h/2
        fig.text(left+.015,bottom+ch-.026,f'{r.case_id}  {r.parent_structure} | {r.source_acronym} → {r.target_acronym}',color=COLORS[k],fontsize=9,weight='bold')
        if mode=='3D':
            cache=settings.output/f'anatomy_case_{r.case_id}_render.png'
            if not cache.exists():
                rf=plt.figure(figsize=(3.4,2.4)); ra=rf.add_axes([0,0,1,1],projection='3d')
                anatomy3d(ra,r,meshes,points,cases.connectivity_strength.min(),cases.connectivity_strength.max())
                rf.savefig(cache,dpi=600,facecolor='white'); plt.close(rf)
            ax=fig.add_axes([left+.01,bottom+.11,cw-.02,ch-.15])
            ax.imshow(plt.imread(cache),aspect='equal'); ax.set_axis_off()
        else:
            ax=fig.add_axes([left+.025,bottom+.14,cw-.05,ch-.19]); comparable.append(ax)
            record,plane,coord,ix=draw_atlas_section(ax,r,cases,template,masks)
            fig.text(left+.025,bottom+.125,f'{plane} · {coord} = {ix*.05:.2f} mm from CCF origin',fontsize=7,color='.35')
            slice_records.append(record)
        fig.text(left+.025,bottom+.098,f'ln(C) = {r.ln_connectivity_strength:.3f}    G = {r.transcriptomic_similarity:.3f}    ΔG = {r.regional_transcriptomic_component:+.3f}',fontsize=7.5)
        q=fig.add_axes([left+.045,bottom+.045,cw-.095,.035]); quant(q,r,COLORS[k])
    if slice_records: pd.DataFrame(slice_records).to_csv(settings.output/'slice_audit.csv',index=False)

# Publication-size layout: set this to the same physical width as panels a–d.
COMBINED_WIDTH_MM = 180.0
COMBINED_HEIGHT_MM = 90.0
COMBINED_FONT_PT = 8.0


def plot_compact_ef(pairs,cases,threshold,template,masks,settings):
    """New e–f strip. Keep all scientific data and real slice selection unchanged.

    e uses the complete positive intra-structure distribution; f uses the same
    CCF slices and in-mask endpoints as the original standalone g. The repeated
    dumbbell axes are omitted only in this strip; G and delta G are printed.
    """
    W,H=COMBINED_WIDTH_MM,COMBINED_HEIGHT_MM
    fs=COMBINED_FONT_PT
    # Physical dimensions make the final font sizes independent of image DPI.
    # If width is changed, scale the layout geometry but keep point sizes fixed.
    def rect(x,y,w,h): return [x/180,y/90,w/180,h/90]
    def txt(x,y,text,**kw):
        return fig.text(x/180,y/90,text,**kw)
    fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor='white')
    txt(2,88,'e',fontsize=11,weight='bold',va='top')
    txt(66,88,'f',fontsize=11,weight='bold',va='top')
    txt(32,87,'Representative projections',fontsize=9,ha='center',va='top')
    txt(123,87,'Region pairs anatomical localization',fontsize=9,ha='center',va='top')
    txt(101,82,'Source',fontsize=fs-0.5,color=SOURCE,weight='bold',ha='right',va='top')
    txt(105,82,'→',fontsize=fs-0.5,ha='center',va='top')
    txt(109,82,'Target',fontsize=fs-0.5,color=TARGET,weight='bold',va='top')
    ax=fig.add_axes(rect(17,11,42,67)); ax.set_gid('e_scatter')
    d=pairs[pairs.connectivity_strength>0]
    xx=d.ln_connectivity_strength; yy=d.regional_transcriptomic_component
    xmin=float(xx.min())-.6; xmax=max(5.0,float(xx.max())+1.6)
    ymin=min(-.48,float(yy.min())-.025); ymax=max(.28,float(yy.max())+.025)
    ax.axvspan(np.log(threshold),xmax,ymin=0,ymax=(0-ymin)/(ymax-ymin),color='#f5e9df',alpha=.75,zorder=0)
    ax.scatter(xx,yy,s=3.0,color='#aaaaaa',alpha=.28,rasterized=True,linewidths=0)
    ax.axvline(np.log(threshold),color='#aa7967',ls='--',lw=.8)
    ax.axhline(0,color='.5',ls='--',lw=.7)
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),xlabel='ln(connectivity strength)',ylabel='Regional transcriptomic component, ΔG')
    ax.xaxis.label.set_size(fs); ax.yaxis.label.set_size(fs)
    ax.yaxis.labelpad=2
    ax.tick_params(labelsize=fs,length=2.5,pad=2)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    for k,r in cases.iterrows():
        x,y=r.ln_connectivity_strength,r.regional_transcriptomic_component
        ax.scatter(x,y,s=33,color=COLORS[k],edgecolor='white',linewidth=.65,zorder=5)
        ax.annotate(r.case_id,xy=(x,y),xytext=(5,0),textcoords='offset points',fontsize=fs,
                    color=COLORS[k],ha='left',va='center',weight='bold',zorder=6)
    ax.text(.025,.025,f'{len(d):,} directed connections',transform=ax.transAxes,fontsize=fs-0.5,color='.4',va='bottom')
    # A common image viewport preserves actual spatial aspect; no image stretch.
    # All currently selected cases have sagittal/coronal planes. If any future
    # case uses a horizontal plane, use an identical taller viewport for all.
    # Choose planes using the exact original scoring logic (display layout only).
    chosen_dims=[]
    for r in cases.itertuples():
        sm,tm=masks[r.source_acronym],masks[r.target_acronym]
        scores=[]
        for dim in [2,0,1]:
            axes=tuple(i for i in range(3) if i!=dim)
            cs,ct=sm.sum(axes),tm.sum(axes)
            scores.append((float(np.minimum(cs/max(cs.max(),1),ct/max(ct.max(),1)).max()),dim))
        chosen_dims.append(max(scores,key=lambda x:x[0])[1])
    common_height=11.4 if 1 in chosen_dims else 8
    image_h=27.5
    image_w=image_h*13.2/common_height
    vmax=float(np.percentile(template,99.5))
    image_axes=[]; records=[]
    for k,r in cases.iterrows():
        col,row=k%2,k//2
        cx=94+55*col; top=79-39.2*row
        title=f'{r.case_id}  {r.parent_structure} | {r.source_acronym} → {r.target_acronym}'
        txt(cx,top,title,fontsize=fs,weight='bold',color=COLORS[k],ha='center',va='top')
        ia=fig.add_axes(rect(cx-image_w/2,top-3.9-image_h,image_w,image_h)); ia.set_gid('case_'+r.case_id)
        record,plane,coord,ix=draw_atlas_section(ia,r,cases,template,masks,label_size=fs-.5,common_height=common_height,template_vmax=vmax)
        image_axes.append(ia); records.append(record)
        txt(cx,top-3.9-image_h-.65,f'{plane} · {coord} = {ix*.05:.2f} mm (CCF)',fontsize=fs-.5,color='.35',ha='center',va='top')
        txt(cx,top-3.9-image_h-3.9,f'ln(C)={r.ln_connectivity_strength:.3f}  G={r.transcriptomic_similarity:.3f}  ΔG={r.regional_transcriptomic_component:+.3f}',fontsize=fs,ha='center',va='top')
    pd.DataFrame(records).to_csv(settings.output/'slice_audit_compact_ef.csv',index=False)
    # The anatomy images form a comparable 2x2 group; the asymmetric scatter
    # is not in that grid and should not be compared to its image axes.
    ids=[a.get_gid() for a in image_axes]
    rows=[ids[i:i+2] for i in range(0,len(ids),2) if len(ids[i:i+2])==2]
    cols=[ids[i::2] for i in range(2) if len(ids[i::2])>=2]
    name='Fig3ef_combined_compact'
    require_matplotlib_panel_alignment(fig,axes=image_axes,panel_ids=ids,row_groups=rows,column_groups=cols,
        json_out=settings.output/f'{name}.alignment.json',strict=True)
    # Keep the exact publication-size canvas; bbox_inches='tight' would change it.
    for ext in ['png','pdf','svg']:
        fig.savefig(settings.output/f'{name}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)


def reports(settings,cases,strong,audit):
    lines=['# Representative strong projections','',f"The original threshold was C > {audit['threshold']:.12f} (ln threshold {audit['ln_threshold']:.6f}). All {len(strong)} strong intra-structure directed projections are exported.",'']
    for _,r in cases.iterrows():
        lines.append(f"- **{r.case_id}: {r.source_acronym} → {r.target_acronym} ({r.parent_structure})**: {r.source_full_name} → {r.target_full_name}. C={r.connectivity_strength:.6f}, ln(C)={r.ln_connectivity_strength:.6f}, G={r.transcriptomic_similarity:.6f}; structure mean={r.structure_mean_transcriptomic_similarity:.6f}; ΔG={r.regional_transcriptomic_component:+.6f}; within-structure G percentile={r.within_structure_transcriptomic_percentile:.2f}; reverse C={r.reverse_connectivity_strength:.6f}. {r.selection_reason}")
    lines+=['','These data-selected examples show that high connection strength can coexist with relatively low transcriptomic similarity, both in absolute comparison with the cortical control and relative to the relevant structure background. They localize anatomical heterogeneity but do not establish a functional mechanism, excitatory/inhibitory identity, causality, or a complete circuit.',
      '',f"The control is matched to the geometric mean C={audit['control_geometric_mean_target_C']:.6f}; absolute log mismatch={audit['control_absolute_log_mismatch']:.6f}. See control_matching.csv for each individual mismatch; a single control is not an exact match to every case.",
      '', '## Definition and provenance qualifications',
      'The requested ΔG uses all off-diagonal within-structure pairs. Existing Fig. 4 OLS code instead centers over positive connections; both backgrounds and residuals are exported. The logistic all-pair convention is consistent with the present definition. Existing analysis scripts and results were not modified.',
      'Direction is documented by the matrix construction script (source on rows, target on columns), and filtering preserves those axes. The original ipsilateral/contralateral input matrices were not present for an independent end-to-end reconstruction. The bilateral matrix is their arithmetic mean, not their sum.',
      '', '## Anatomical data and limits',
      'Real Allen CCFv3 2017 annotation masks (50 μm) with ontology descendants define all shapes. A single left-hemisphere representation is used; matrix strengths do not identify hemisphere. Endpoints are actual mask voxels nearest to mask centroids in 3D, and foreground pixel centers nearest to slice-mask centroids in 2D. Arrows represent matrix relations, never observed axon trajectories. The atlas depicts anatomical regions, not connectivity-weighted terminal distributions.',
      'No original MERFISH cells, cell-type annotation or region-by-gene matrix were found in the available project data. No molecular expression or cell composition panels were fabricated. No matched tracing experiment was available; no projection-density claim is made.',
      '', '## Sources',
      '- [Allen reference-space tutorial: orientation and annotation](https://alleninstitute.github.io/AllenSDK/_static/examples/nb/reference_space.html)',
      '- [Allen reference data](https://brain-map.org/support/documentation/reference-data---mouse-connectivity)',
      '- Connectivity source recorded by the project: Oh et al. (2014), https://doi.org/10.1038/nature13186',
      '- Transcriptomic source recorded by the project: Zhang et al. (2023), https://doi.org/10.1038/s41586-023-06808-9',
      'No additional projection-specific functional interpretation is asserted.']
    (settings.output/'results_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    (settings.output/'figure_legend.md').write_text('''# Figure 3f–g | Strong projections across transcriptomically distinct regions

**f**, All nonzero intra-structure directed connections are shown in gray. Colored, numbered points identify three data-selected low-similarity cases and one cortical high-similarity control. ΔG is pairwise transcriptomic similarity minus the mean over all non-diagonal pairs in the same macrostructure. The horizontal line marks zero; the vertical line is the original full-matrix mean + 3 population standard deviations of raw connectivity, transformed to ln(C). Shading highlights strong connections below the structural mean. The alternative panel uses raw G.

**g**, Real Allen CCFv3 (2017), 50-μm annotation-derived surfaces and template sections localize the same cases. Teal denotes source and ochre target; pale surfaces show the brain and parent structure. Descendant labels are included. Single left-hemisphere anatomy represents a matrix averaging ipsilateral and contralateral strengths, without inferring hemispheric specificity. Directed arrows join verified in-mask locations (nearest foreground pixel centers to 2D mask centroids) and indicate matrix relations, not axonal paths; widths use one linear connectivity scale across cases. Sections are true coronal or sagittal planes with CCF-origin coordinates, orientation and 2-mm bars. Colored dots show case G and open dots the structural mean; connecting lines display their difference. These are descriptive examples selected from the data, not independent validation or causal evidence.
''',encoding='utf-8')
    (settings.output/'methods.md').write_text('''# Methods

All matrices were aligned by unique region labels; identical label sets and finite values were required. Allen ontology IDs and ancestors were checked against the existing BSTRUCTS13 mapping for every region. Matrix rows are sources and columns targets, as documented by the construction script. The matrix averages ipsilateral and contralateral values.

Strong connectivity was defined by raw C > mean(C) + 3 SD(C), using all 185×185 entries (including zeros and diagonal) and ddof=0. Subsequent analyses excluded diagonal entries. For each macrostructure, mean G used all directed off-diagonal pairs, including C=0. ΔG=G−mean(G). A connected-only background matching the existing OLS decomposition is exported separately. Percentiles use 100×(number lower + 0.5×number equal)/N; connectivity percentiles refer to positive off-diagonal pairs globally or within structure, whereas G percentiles use all within-structure off-diagonal pairs.

For STR, TH and HY, negative-ΔG strong pairs were ranked by ascending ΔG, ascending G and descending C. Reverse pairs could not be separate representative cases. The control was chosen among cortical strong pairs in the upper quartile of cortical all-pair G by minimizing absolute ln(C) distance to the selected cases' mean ln(C). All individual matching differences are exported.

Allen CCFv3 2017 annotation and average-template volumes were downloaded from the official Allen server at 50 μm isotropic resolution. NRRD arrays were read in native Fortran index order with dimensions 264×160×228. Allen's documented axis convention is anterior→posterior, superior→inferior, left→right, despite the generic NRRD space header; dimensions and voxel directions were validated. Coordinates are in mm from the CCF volume origin, not bregma. The first 114 LR indices form the displayed left half. Region masks include ontology descendants. Marching cubes extracts real surfaces (step size 1 for selected regions, 2 for parents, 3 for whole brain); Matplotlib Agg provides headless 3D rendering. Endpoints are in-mask voxels nearest the centroid. No shape is invented or spatially translated.

The 2D version compares coronal, sagittal and horizontal planes and chooses a common plane maximizing the minimum of source and target section areas normalized to their own maximum areas. Both masks must be nonempty. Section boundaries and fills derive from annotation; gray anatomy derives from the matching template. Arrows join foreground pixel centers nearest to slice-mask centroids, with both endpoints asserted inside their masks. Arrow shrink distances are zero. Endpoints do not use out-of-plane positions. All cases share scale and rendering conventions. Spatial distance is the existing symmetric mean nearest-region distance in mm, not centroid distance. Figure outputs are 600-dpi PNG only; no PDF, SVG or preview image files are exported. Fixed case colors and identifiers link panels. No uncertainty intervals are estimated for these selected deterministic matrix entries.
''',encoding='utf-8')

def main():
    # As in the existing scripts, edit full Linux paths directly in main().
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    gene_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    config_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py')
    tree_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json')
    spatial_distance_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv')
    spatial_closeness_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv')
    ontology_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/ontological/topological_similarity_185x185_normalized_diagonalmax.csv')
    # Atlas directory: place the two supplied 50 um NRRD files here.
    annotation_path = Path('/home/csy/TranscriptomicConnectome/project/scripts/draw_pics/2D_package/atlas/annotation_50.nrrd')
    template_path = Path('/home/csy/TranscriptomicConnectome/project/scripts/draw_pics/2D_package/atlas/average_template_50.nrrd')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/representative_strong_projections_IA_fixed')

    settings=SimpleNamespace(connectivity_path=connectivity_path,gene_path=gene_path,
        config_path=config_path,tree_path=tree_path,spatial_distance_path=spatial_distance_path,
        spatial_closeness_path=spatial_closeness_path,ontology_path=ontology_path,
        annotation_path=annotation_path,template_path=template_path,
        output=output_dir)
    required=[connectivity_path,gene_path,config_path,tree_path,annotation_path,template_path]
    missing=[str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('请检查 main() 配置中的输入文件：\n'+'\n'.join(missing))
    settings.output.mkdir(parents=True,exist_ok=True)
    tree=tree_records(tree_path); pairs,strong,cases,audit=analyze(settings,tree)
    print(cases[['case_id','source_acronym','target_acronym','connectivity_strength','transcriptomic_similarity','regional_transcriptomic_component']].to_string(index=False),flush=True)
    for raw,name in [(False,'Fig3f_regional_transcriptomic_component'),(True,'Fig3f_transcriptomic_similarity')]:
        fig,ax=plt.subplots(figsize=(4.8,4.8)); fig.subplots_adjust(left=.16,right=.97,bottom=.13,top=.87)
        fig.text(.035,.96,'f',weight='bold',fontsize=12)
        fig.text(.16,.96,'Representative strong projections across\ntranscriptomically distinct regions',va='top',fontsize=9)
        scatter(ax,pairs,cases,audit['threshold'],raw); save(fig,name,settings)
    annotation,template,masks,meshes,points=masks_and_meshes(settings,tree,cases)
    for mode in ['2D']:
        fig=plt.figure(figsize=(7.2,7.6)); fig.text(.025,.97,'g',weight='bold',fontsize=12)
        fig.text(.08,.97,'Anatomical and molecular characterization\nof representative strong projections',va='top',fontsize=10)
        fig.text(.08,.906,'Source: teal   Target: ochre  |  Filled dot: case G   Open dot: structure mean',fontsize=7.5)
        draw_g(fig,(.02,.025,.96,.86),cases,meshes,points,settings,mode,template,masks)
        save(fig,f'Fig3g_anatomical_projections_{mode}',settings)
    plot_compact_ef(pairs,cases,audit['threshold'],template,masks,settings)
    audit['atlas']={'version':'CCFv3 2017','resolution_um':50,'shape':list(annotation.shape),'axis_order':['AP','DV','LR'],
      'hemisphere':'left representative, LR index < 114','rendering':'Matplotlib Agg + skimage marching cubes; real template coronal and sagittal sections',
      'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [settings.annotation_path,settings.template_path,settings.tree_path]}}
    (settings.output/'analysis_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    reports(settings,cases,strong,audit)
    print('Completed:',settings.output.resolve(),flush=True)

if __name__=='__main__': main()
