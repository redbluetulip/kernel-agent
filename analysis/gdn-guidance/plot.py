"""Re-create the Section 3 evidence figure from goal_search.csv (offline)."""
import csv, os
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(out.parents[1]/'tmp'/'section3_matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
with (out/'goal_search.csv').open(encoding='utf-8') as f:
    data=[x for x in csv.DictReader(f) if x['status']=='ok']
assert len(data)==49
x=[float(d['active_min']) for d in data]
y=[float(d['speedup_vs_FLA']) for d in data]
z=[float(d['best_so_far']) for d in data]
ink,teal,blue,rust='#172C42','#006961','#587999','#99451B'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
 'font.size':10,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,
 'svg.fonttype':'path','svg.hashsalt':'fyp-gdn'})
fig,ax=plt.subplots(figsize=(6.25,2.24))
fig.subplots_adjust(left=.095,right=.97,bottom=.225,top=.928)
ax.set(xlim=(0,360),ylim=(.18,1.085),xticks=range(0,361,60),yticks=[.2,.4,.6,.8,1.0])
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
for side,sp in ax.spines.items():
    sp.set_visible(side=='bottom')
    sp.set_color('#8FA2B3')
    sp.set_linewidth(.65)
ax.tick_params(axis='both',length=0,pad=4,labelsize=9.4)
for level in [.4,.6,.8]:ax.axhline(level,lw=.52,c='#d7e0e7',zorder=0)
ax.axhline(1,c=rust,ls=(0,(4,2.6)),lw=1.1,zorder=1)
ax.text(359,1.011,'FLA reference (1.0×)',c=rust,ha='right',va='bottom',size=9.5)
ax.scatter(x,y,s=12,c=blue,edgecolors='white',linewidths=.35,zorder=3)
ax.step(x+[360],z+[z[-1]],where='post',color=teal,lw=1.6,zorder=2)
for i in (19,43):
    idx=next(n for n,d in enumerate(data) if int(d['submission'])==i)
    xx,yy=x[idx],y[idx]
    ax.scatter([xx],[yy],c=teal,s=25,linewidths=.7,edgecolors='white',zorder=4)
    ax.annotate(f'{xx:.0f} min, {yy:.3f}×',(xx,yy),ha='center',va='bottom',textcoords='offset points',xytext=(0,3.6),color=teal,weight='bold',fontsize=9.7,zorder=5)
ax.set_ylabel('Speedup over FLA',fontsize=10.2,labelpad=3)
ax.set_xlabel('Active search time (min)',fontsize=10.2,labelpad=2.5)
handles=[Line2D([],[],lw=0,marker='o',ms=4,color=blue,label='Scored submission'),Line2D([],[],color=teal,lw=1.6,label='Best so far')]
ax.legend(handles=handles,loc='lower right',frameon=False,ncol=2,handlelength=1.45,columnspacing=1.5,handletextpad=.48,fontsize=9.4,borderaxespad=.3)
for fmt in ['svg','png']:fig.savefig(out/('gdn_goal_fla.'+fmt),dpi=320,facecolor='white')
fig.savefig(out.parents[1]/'tmp'/'section3_matplotlib'/'preview.png',dpi=166)
