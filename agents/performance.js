"use strict";
const $ = id => document.getElementById(id);
const raw = JSON.parse($("observations").textContent);
const training = "@@MODE@@" === "Training";
const fmt = (x, n=2) => x.toFixed(n);
const sum = (rows, key) => rows.reduce((s,r) => s+r[key], 0);
const mean = (rows,key) => sum(rows,key)/rows.length;
const best = (rows,key) => rows.reduce((a,b) => a[key] >= b[key] ? a:b);
const crashes = rows => rows.filter(r => r.outcome==="Collision").length;
const percent = x => fmt(x*100,1)+"%";
const cycles = new Map();
for (const r of raw) {
  if (!cycles.has(r.cycle)) cycles.set(r.cycle, []);
  cycles.get(r.cycle).push(r);
}
const groups = Array.from(cycles, ([cycle,rows]) => {
  const entry = {cycle, count:rows.length, collisions:crashes(rows)};
  for (const k of ["max_reward","max_distance_m","max_speed_kmh","max_step_reward"])
    entry[k] = best(rows,k)[k];
  for (const k of ["end_reward","forward_m","duration_s","mean_speed_kmh","last_step_reward"])
    entry[k] = mean(rows,k);
  entry.meanDistance = mean(rows,"max_distance_m");
  return entry;
});
const maxDist = best(raw,"max_distance_m"), maxReward = best(raw,"max_reward");
const count = raw.length;
const summary = [
  ["Max distance",fmt(maxDist.max_distance_m,1)+" m","Episode "+maxDist.episode,"blue"],
  ["Max reward",fmt(maxReward.max_reward),"Episode "+maxReward.episode,"gold"],
  ["Mean end reward",fmt(mean(raw,"end_reward")),"Best finish "+fmt(best(raw,"end_reward").end_reward),"mint"],
  ["Collision rate",percent(crashes(raw)/count),crashes(raw)+" of "+count+" episodes","coral"]
];
$("kpis").innerHTML = summary.map(([k,v,s,c]) =>
  '<article><span>'+k+'</span><b style="color:var(--'+c+')">'+v+'</b><small>'+s+'</small></article>').join("");
$("subtitle").textContent = (training ? "Training" : "Evaluation") + "  /  Cycle " + raw[0].cycle +
  (groups.length>1 ? "–"+raw.at(-1).cycle : "") + "  /  " + count + " completed episodes";
$("context").textContent = training ?
  "Cycle numbers identify the rollout in which an episode ended. Reload this file to see newly saved cycles." :
  "These episodes used fixed weights. Each episode has its own traffic and action seeds.";
$("group").hidden = !training || groups.length<2;
if ($("group").hidden) $("group").value = "episode";
const color = outcome => outcome==="Collision" ? "coral" : outcome==="Time limit" ? "blue" : "gold";
const legend = (c,name) => '<span style="--c:var(--'+c+')">'+name+'</span>';
let data, byCycle, selected, left, right;
const axisName = () => byCycle ? "Training cycle" : "Episode";
const identifier = r => byCycle ? r.cycle : r.episode;
function inspect(i) {
  selected = Math.max(0,Math.min(data.length-1,i));
  const r = data[selected];
  $("index").textContent = (byCycle?"Cycle ":"Episode ")+identifier(r);
  $("position").value = selected;
  $("prev").disabled = selected===0;
  $("next").disabled = selected===data.length-1;
  $("status").style.color = "var(--"+(byCycle?"mint":color(r.outcome))+")";
  $("status").textContent = byCycle ? r.count+" episodes · "+r.collisions+" collisions" : r.outcome;
  const fields = byCycle ?
    [["Collision rate",percent(r.collisions/r.count)],["Mean distance",fmt(r.meanDistance,1)+" m"]] :
    [["Cycle",r.cycle],["Traffic seed",r.seed]];
  fields.push(
    [byCycle?"Max distance":"Distance",fmt(r.max_distance_m,2)+" m",true],
    [byCycle?"Mean progress":"Forward progress",fmt(r.forward_m,2)+" m"],
    [byCycle?"Mean duration":"Duration",fmt(r.duration_s,1)+" s"],
    ["Peak reward",fmt(r.max_reward),true],
    [byCycle?"Mean end reward":"End reward",fmt(r.end_reward)],
    ["Best single reward",fmt(r.max_step_reward,3)],
    [byCycle?"Mean last reward":"Last single reward",fmt(r.last_step_reward,3)],
    ["Average speed",fmt(r.mean_speed_kmh,1)+" km/h",true],
    ["Top speed",fmt(r.max_speed_kmh,1)+" km/h"]
  );
  if (!byCycle) fields.push(["Decisions",r.decisions]);
  $("detail").innerHTML = fields.map(([k,v,split]) =>
    '<div class="'+(split?'split':'')+'"><dt>'+k+'</dt><dd>'+v+'</dd></div>').join("");
  if (selected<left || selected>=right) return render();
  for (const plot of document.querySelectorAll(".plot")) {
    const x = Number(plot.dataset.start)+(selected-left+.5)*Number(plot.dataset.step);
    plot.querySelector(".mark").setAttribute("transform","translate("+x+",0)");
  }
}
function plot(id, keys) {
  const svg=$(id), width=svg.clientWidth, h=svg.clientHeight, bottom=h-24;
  const rows=data.slice(left,right);
  const values=rows.flatMap(r=>keys.map(k=>r[k]));
  let lo=Math.min(0,...values), hi=Math.max(0,...values);
  const target=(hi-lo||1)/4, power=10**Math.floor(Math.log10(target));
  const tick=power*[1,2,2.5,5,10].find(t=>t*power>=target-1e-10);
  lo=Math.floor(lo/tick)*tick;
  hi=Math.ceil(hi/tick)*tick;
  if (lo===hi) hi=lo+tick;
  const label=v=>Number(v.toPrecision(5)).toString();
  const start=13+7*Math.max(4,label(lo).length,label(hi).length);
  const step=(width-start-9)/rows.length;
  const x=i=>start+(i+.5)*step, y=v=>bottom-(bottom-11)*(v-lo)/(hi-lo);
  svg.dataset.start=start;
  svg.dataset.step=step;
  let html="";
  for(let v=lo;v<=hi+tick/100;v+=tick) {
    const val=Math.abs(v)<tick/100 ? 0 : v;
    html+='<path d="M'+start+' '+y(val)+' H'+(width-7)+'" stroke="'+(val?'var(--line)':'#536b77')+'"/>'+
      '<text x="'+(start-8)+'" y="'+(y(val)+4)+'" text-anchor="end">'+label(val)+'</text>';
  }
  const spacing=Math.max(1,Math.ceil((identifier(rows.at(-1)).toString().length*7+20)/step));
  rows.forEach((r,i)=>{
    if(i===0 || (i%spacing===0 && i<=rows.length-1-spacing) || (i===rows.length-1 && i>=spacing))
      html+='<text x="'+x(i)+'" y="'+(h-4)+'" text-anchor="middle">'+identifier(r)+'</text>';
  });
  const band=Math.min(32,step);
  html+='<g class="mark"><rect x="'+(-band/2)+'" y="3" width="'+band+'" height="'+(bottom-3)+'" fill="var(--ink)" opacity=".09" rx="3"/>'+
        '<path d="M0 3 V'+bottom+'" stroke="var(--soft)" stroke-dasharray="3 4"/></g>';
  if(keys.length===2) {
    keys.forEach((k,j)=>{
      const col=j?"mint":"gold";
      const coords=rows.map((r,i)=>x(i)+","+y(r[k])).join(" ");
      html+='<polyline points="'+coords+'" fill="none" stroke="var(--'+col+')" stroke-width="2" stroke-linejoin="round"/>';
      rows.forEach((r,i)=>{
        const xx=x(i),yy=y(r[k]);
        html+=j?'<circle cx="'+xx+'" cy="'+yy+'" r="3.3" fill="var(--mint)"/>':
          '<rect x="'+(xx-3)+'" y="'+(yy-3)+'" width="6" height="6" rx="1" fill="var(--gold)"/>';
      });
    });
  } else {
    const w=Math.min(42,.68*step);
    rows.forEach((r,i)=>{
      const m=y(r[keys[0]]), fill=byCycle?"blue":color(r.outcome);
      html+='<rect x="'+(x(i)-w/2)+'" y="'+Math.min(m,y(0))+'" width="'+w+'" height="'+Math.abs(y(0)-m)+'" rx="'+Math.min(w/3,3)+'" fill="var(--'+fill+')"/>';
    });
  }
  svg.innerHTML=html;
  svg.onpointermove=svg.onclick=e=>{
    const i=Math.floor((e.clientX-svg.getBoundingClientRect().left-start)/step);
    if (i>=0 && i<rows.length && i+left!==selected) inspect(i+left);
  };
}
function render(){
  const size=Math.min(80,Math.max(12,Math.floor(($("rewards").clientWidth-50)/10)));
  left=Math.floor(selected/size)*size;
  right=Math.min(data.length,left+size);
  const suffix=data.length>size?"  ·  "+(left+1)+"–"+right+" of "+data.length:"";
  for (const axis of document.querySelectorAll(".axis")) axis.textContent=axisName()+suffix;
  $("outcomes").innerHTML=byCycle ?
    legend("blue",$("metric").value.startsWith("max_")?"Cycle maximum":"Cycle average") :
    legend("blue","Time limit")+legend("coral","Collision")+
    (raw.some(r=>r.outcome.startsWith("Stopped")) ? legend("gold","Stopped") : "");
  plot("rewards",["max_reward","end_reward"]);
  plot("motion",[$("metric").value]);
  inspect(selected);
}
function regroup(){
  byCycle=$("group").value==="cycle";
  data=byCycle?groups:raw;
  $("end").textContent=byCycle?"Mean end reward":"At episode end";
  $("position").max=data.length-1;
  selected=training?data.length-1:maxDist.episode-1;
  render();
}
$("group").onchange=regroup;
$("metric").onchange=render;
$("prev").onclick=()=>inspect(selected-1);
$("next").onclick=()=>inspect(selected+1);
$("position").oninput=e=>inspect(e.target.valueAsNumber);
$("export").onclick=()=>{
  const keys=Object.keys(raw[0]);
  const csv=[keys.join(","),...raw.map(r=>keys.map(k=>r[k]).join(","))].join("\r\n")+"\r\n";
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  a.download="roadies-@@MODE@@-cycle-"+raw.at(-1).cycle+".csv";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
regroup();
new ResizeObserver(render).observe($("rewards"));
