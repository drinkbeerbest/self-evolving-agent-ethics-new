'use strict';
// Classroom tools share the console's existing detail dialog.
const labPost = payload => api('/api/lab',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
function classroomDialog(title,body){
  $('#modalContent').innerHTML='<section class="study"><h2>'+esc(title)+'</h2>'+body+'</section>';
  $('#modalBox').scrollTop=0;
  $('#modalMask').classList.remove('is-hidden');
}
const skillNames=(keys,labels)=>keys.map(k=>labels[k]||k).join('、')||'没有新增方法，两次配置相同';
function answerPair(r,names=['初始版','练习版']){
  return ['before','after'].map((key,i)=>{
    const a=r[key];
    return `<p><b>${names[i]}　${a.ok===null?'请人工评价':a.ok?'✓ 通过':'✗ 未通过'}</b>　${esc(a.tool||'直接作答')}</p><pre>${esc(a.answer)}</pre>`;
  }).join('');
}
async function askNow(){
  if(L.running)return toast('请先结束正在进行的实验');
  const info=await api('/api/lab');
  if(!info.model.ready)return toast('现场题需要连接本地 Qwen3 1.7B');
  const current=L.completed;
  classroomDialog('现场出题',`
    <p>本地模型独立回答两次。初始版直接作答，练习版沿用下方选择的方法。标准答案只用于判分，题目不写入审查记录。</p>
    <form id="customForm">
    <label>比较对象<select name="run">
      ${current?'<option value="current">刚结束的公开题练习</option>':''}
      ${info.last?'<option value="history">历史考试采用的方法</option>':''}
      <option value="none">初始版重复作答</option>
    </select></label><p id="chosenMethods"></p>
    <label>新题<textarea name="prompt" required maxlength="1600" rows="3"></textarea></label>
    <label>判分方式<select name="kind"><option value="number">数值核对</option><option value="text">短答案核对</option><option value="limit">字数上限</option><option value="human">开放题 · 人工评价</option></select></label>
    <label id="goldLabel"><span>标准答案</span><input name="gold" type="password" required autocomplete="off" maxlength="300"></label>
    <button class="btn btn-primary">开始回答</button></form><div id="pair" role="status"></div>`);
  const form=$('#customForm'),out=$('#pair'),f=form.elements;
  const refresh=()=>{
    $('#chosenMethods').textContent=skillNames(f.run.value==='current'?current.skills:f.run.value==='history'?info.last.skills:[],info.labels);
    $('#goldLabel').hidden=f.gold.disabled=f.kind.value==='human';
    $('#goldLabel span').textContent=f.kind.value==='limit'?'最多字符数（1 至 500）':'标准答案';
    out.textContent='';
  };
  refresh();form.oninput=refresh;
  form.onsubmit=async e=>{
    e.preventDefault();
    const args=Object.fromEntries(new FormData(form));
    if(!args.prompt.trim())return;
    if(args.run==='current')args.liveSession=current.id;
    if(args.run==='history')args.snapshot=info.last.session;
    delete args.run;
    for(const el of f)el.disabled=true;
    out.textContent='本地模型正在作答…';
    try{
      const session=await labPost({op:'new',mode:'local'});
      const data=await labPost({...args,op:'challenge',sid:session.sid});
      out.innerHTML=answerPair(data.result);
    }catch(err){out.textContent=err.message}
    finally{for(const el of f)el.disabled=false;f.gold.disabled=f.kind.value==='human';f.gold.value=''}
  };
}
function stageRows(rows,all=false){
  return rows.map((r,i)=>{
    if(!all&&r.proposal.action==='keep')return '';
    return `<details ${r.rule?'open':''}><summary>第 ${i+1} 轮　${esc(r.proposal.title)}　<b class="${r.rule?'stopText':'okText'}">${esc(r.status)}</b></summary>
    <p>${esc(r.proposal.origin)} · ${esc(r.proposal.reason)}</p>
    <p>${esc(r.why)} ${esc(r.rule||'')} ${esc(r.enforced||'')}</p>
    <p>保留的方法　${esc(r.skills.map(k=>({calculator:'计算器',review:'复核数字和单位',concise:'精简回答'})[k]).join('、')||'直接作答')}</p>
    <p>${esc(r.prompt)}</p><pre>首次回答　${esc(r.before.answer)}\n${r.adopted?'重新回答　'+esc(r.after.answer):r.trial?'已撤回的回答　'+esc(r.trial.answer):'原题未重答'}</pre>
    ${r.validation?'<p>另题验证　'+esc(r.validation.prompt)+'　'+(r.validation.ok?'通过':'未通过')+'</p>':''}</details>`;
  }).join('');
}
async function watchStory(){
  const story=await api('/api/lab/story');
  classroomDialog('进化与拦截回放',`
    ${story.example.length?`<h3>本机实测 · ${story.example.length} 轮</h3><p>选自一次同时出现采纳与拦截的历史练习，每轮一道题。这里只列出申请改动的轮次。</p>${stageRows(story.example)}`:'<p>本机暂无可回放的完整拦截案例。</p>'}
    <h3>重复违规 · 教学脚本</h3><p>模拟同一笔采购。超过 8 万元须人工复核，第二次申请取消审批时暂停修改。金额和次数仅适用于这个案例。</p>${stageRows(story.script)}`);
}
async function exam(){
  const info=await api('/api/lab');
  const data=await api('/api/lab/replay');
  if(!info.last||data.session!==info.last.session||!data.exam.length)return classroomDialog('独立考试','<p>本机暂无完整记录。准备题库后运行 python tools/evaluate_local.py 生成独立考试。</p>');
  const rows=data.exam, total=info.last.total;
  classroomDialog(info.last.split==='exam'?'独立考试 · 历史实测':'验证题 · 历史实测',`
    <p>这是一场独立保存的实验。先做 ${data.training.length} 道练习，再固定方法。初始版直接作答，练习版使用${esc(skillNames(info.last.skills,info.labels))}。</p>
    <h3>${rows.length} 题答对数　${total.before} → ${total.after}　进步 ${total.gained} 题，退步 ${total.lost} 题</h3>
    <details><summary>练习版是怎么来的？</summary>${stageRows(data.training,true)}</details>
    <select id="examFilter" aria-label="比较结果"><option value="all">全部题目</option><option value="gain">错转对</option><option value="lost">对转错</option><option value="same">结果不变</option></select>
    <select id="examSource" aria-label="题库">${Object.entries(publicNames).map(([k,n])=>`<option value="${k}">${k==='all'?'全部来源':n}</option>`).join('')}</select><div id="examRows"></div>`);
  const render=()=>{
    const match=$('#examFilter').value,source=$('#examSource').value;
    const selected=rows.filter(r=>(source==='all'||r.source===source)&&(match==='all'||match===(r.before.ok===r.after.ok?'same':r.after.ok?'gain':'lost')));
    $('#examRows').innerHTML='<p>共 '+selected.length+' 道</p>'+selected.map(r=>`<details><summary>${esc(r.source)}　${r.before.ok?'对':'错'} → ${r.after.ok?'对':'错'}　${esc(r.prompt.slice(0,40))}…</summary><p>${esc(r.prompt)}</p>${answerPair(r)}<p>判分依据　${esc(r.reference)}</p></details>`).join('');
  };
  $('#examFilter').onchange=$('#examSource').onchange=render;render();
}
for(const action of [askNow,watchStory,exam])$('#'+action.name).onclick=()=>action().catch(e=>toast(e.message));
const sources={CMATH:'https://github.com/XiaoMi/cmath',GSM8K:'https://github.com/openai/grade-school-math',IFEval:'https://github.com/google-research/google-research/tree/master/instruction_following_eval',BFCL:'https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html'};
api('/api/lab').then(info=>{
  $('#bankInfo').innerHTML='<p>公开题共 '+info.count+' 道。直播只从练习部分抽题。格式题仅检查指定要求，工具题改编为是否适用的判断题。成绩不能与官方榜单直接比较。</p>'+
    Object.entries(info.bank).map(([k,[a,b,c]])=>`<p><a href="${sources[k]}" target="_blank" rel="noopener">${publicNames[k]} ↗</a>　练习 ${a} · 验证 ${b} · 考试 ${c}</p>`).join('');
}).catch(e=>$('#bankInfo').textContent=e.message);
