"""Make an offline contact viewer. Uses only exported photos and scores."""
from pathlib import Path
import csv,sys,json
p=Path(sys.argv[1])
r=list(csv.DictReader((p/'evidence/projection_test.csv').open(encoding='utf-8-sig')))
assert len(r)==116
data=[]
for f,g in zip(r[::2],r[1::2]):
    k=f['view']
    assert k==g['view'] and f['mode']=='fixed' and g['mode']=='projected'
    paths=['novel/'+k+'_ref.jpg','novel/'+k+'_E.jpg','texture/'+k+'projected.jpg']
    assert all((p/'figures'/n).is_file() for n in paths)
    data.append([k,paths,*[float(a[z]) for z in ('mae','ssim') for a in (f,g)]])
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一片表面，取色能改善多少？</title>
<style>
*{box-sizing:border-box}body{background:#101a21;color:#edf3f4;font:15px/1.6 "Microsoft YaHei",sans-serif;margin:0 auto;padding:4vw 4vw 2vw;max-width:1850px}
header,nav,.trio{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #40525c;padding-bottom:14px}
b,a,em{color:#c1ee99;font-style:normal}b{letter-spacing:.1em;font-size:13px}a{text-underline-offset:5px}
h1{font-size:clamp(23px,3vw,41px);margin:20px 0 4px;letter-spacing:-.03em}p{margin:5px 0 20px;color:#bfced5}nav{margin-bottom:16px}
button,select{border:1px solid #546b72;border-radius:7px;background:#192932;font:inherit;color:inherit;padding:6px 13px;cursor:pointer}
button:hover,button:focus,select:focus{color:#c1ee99;border-color:#c1ee99}
figure{margin:0;flex:1;min-width:min(100%,265px)}img{display:block;border-radius:6px;width:100%;aspect-ratio:4/3;background:#081015}
figcaption{padding:9px 1px}strong{display:block;font:14px/2 Consolas,monospace;color:#bdcdd6}footer{border-top:1px solid #40525c;margin-top:20px;padding-top:14px;font-size:13px;color:#9db3bc}#key{margin-left:auto;color:#c1ee99}#result{background:#21333c;padding:12px;border-radius:6px;margin:10px 0}
@media(max-width:900px){.trio{display:block}figure{max-width:560px;margin:auto}#key{margin-left:0}body{font-size:14px}}
</style>
<header><b>会议室重建　/　补充实验</b><a href="02_交互演示.html#detail">进入全量三维场景 ↗</a></header>
<h1>同一片表面，取色能改善多少？</h1>
<p>保持 E 的 425.8 万个点不变。58 张留出图中有 40 张颜色误差降低，平均从 <em>20.33 降至 18.09</em>。灰度 SSIM 由 0.7883 升至 0.7905。</p>
<nav><button id="prev">← 上一张</button><select aria-label="选择视图" id="list"></select><button id="next">下一张 →</button><button data-k="052_0">逆光</button><button data-k="089_1">细椅腿</button><button id="bad">误差上升最多</button><span id="key"></span></nav>
<div class="trio">
<figure><img alt="实拍留出图"><figcaption>实拍参考<strong>仅用于评价</strong></figcaption></figure>
<figure><img alt="原始点色渲染"><figcaption>E · 固定点色<strong></strong></figcaption></figure>
<figure><img alt="投影取色渲染"><figcaption><em>E · 投影纹理</em><strong></strong></figcaption></figure>
</div>
<div id="result" role="status"></div>
<footer>左右方向键切换。投影纹理从 32 张主输入里选六张候选图，在预测深度相符的区域叠加颜色。遮挡边缘退回原点色，缺失结构仍会缺失。<br>表中为 CPU 渲染，统一 504 × 378、15 mm 半径。RGB 平均绝对误差越低越好，灰度 SSIM 越高越好。两组只在 E 的有效区域对比，SSIM 另剔除窗口跨出区域的像素。数字取自压缩前图像。该事后诊断使用已检查过的留出时刻，不改变报告中的多模型共同区域结果。</footer>
<script>
const rows=/*DATA*/,q=s=>document.getElementById(s),list=q('list'),nodes=document.querySelectorAll('img'),labels=document.querySelectorAll('strong');
let i=0;rows.forEach(([k],n)=>list.add(new Option(k,n)));
function show(n){
 i=(n+rows.length)%rows.length;list.selectedIndex=i;
 const [k,paths,m,b,s,t]=rows[i];
 nodes.forEach((img,j)=>img.src='figures/'+paths[j]);
 for(let j of [1,2])labels[j].textContent='RGB MAE '+[m,b][j-1].toFixed(2)+'　 SSIM '+[s,t][j-1].toFixed(4);
 q('key').textContent=(i+1)+' / 58';
 q('result').textContent='本视角　颜色误差'+(b<m?'降低 ':'上升 ')+Math.abs(b-m).toFixed(2)+'　·　SSIM '+(t>s?'升高 ':'降低 ')+Math.abs(t-s).toFixed(4)+(k==='089_1'?'　前景椅腿依然断裂。':k==='052_0'?'　逆光时墙面与沙发仍偏亮。':'')
}
q('prev').onclick=()=>show(i-1);q('next').onclick=()=>show(i+1);list.onchange=()=>show(list.selectedIndex);
q('bad').onclick=()=>show(rows.reduce((a,r,n)=>r[3]-r[2]>rows[a][3]-rows[a][2]?n:a,0));
for(let b of document.querySelectorAll('[data-k]'))b.onclick=()=>show(rows.findIndex(r=>r[0]===b.dataset.k));
onkeydown=e=>{if(e.target===list)return;if(e.key==='ArrowLeft')show(i-1);if(e.key==='ArrowRight')show(i+1)};
show(rows.findIndex(r=>r[0]==='052_0'));
</script></html>"""
(p/'06_纹理对照.html').write_text(html.replace('/*DATA*/',json.dumps(data)),encoding='utf8')
