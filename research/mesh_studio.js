'use strict';
const el = id => document.getElementById(id);
const token = location.hash.slice(1);
history.replaceState(null, '', '/');
const profiles = {
  2: 'O i5 ajuda o Linux por SSH. Dispensa o Windows Server.',
  3: 'O Linux distribui o cálculo entre os dois Windows.',
  4: 'O i5 mantém a atenção e coordena o Windows Server.',
  5: 'O servidor coordena. O i5 calcula 32 dos 108 blocos da rede FFN.',
  6: 'Os dois Windows mantêm os pesos necessários para continuar enquanto o Linux esfria.',
  7: 'Escolha baseada nos ensaios locais das duas configurações Windows.',
  8: 'O servidor coordena. O Linux pode contribuir com até 18 blocos por camada.'
};
const modes = { idle:'Desconectado', loading:'Carregando', ready:'Pronto', busy:'Respondendo', closing:'Encerrando' };
let previous='', current='idle', serial=0, done=false;
function limits(){
  const selector=el('limit');
  for(const option of selector.options)option.disabled=Number(option.value)>=Number(el('context').value);
  if(Number(selector.value)>=Number(el('context').value))selector.value='96';
}
el('context').onchange=limits;limits();
function describe(){
  const profile=Number(el('profile').value);
  const allow=[5,7].includes(profile);
  el('engine').querySelector('[value="balance"]').disabled=!allow;
  if(!allow && el('engine').value==='balance')el('engine').value='auto';
  const beta=profile>=4 && el('engine').value==='batch';
  el('desc').textContent=profiles[profile]+(beta?' Lê até 32 tokens por vez. Pode alterar a resposta.':'');
  if(el('engine').value==='balance')el('desc').textContent='O Windows Server coordena. Calibra os dois PCs e usa a janela ativa. Até 54 blocos por PC. Pode guardar mais 1,56 GB e alterar a resposta.';
  if(profile>=4 && el('engine').value==='window')el('desc').textContent+=' Ignora posições vazias se houver RAM. Preserva o contexto.';
  el('engine').disabled=current!=='idle'||profile<4;
}
function draw(state){
  current=state.mode;
  el('profile').disabled=current!=='idle';
  el('context').disabled=current!=='idle';
  if(current!=='idle' && state.context){el('context').value=state.context;el('engine').value=state.balanced?'balance':state.windowed?'window':state.grouped?'batch':state.adaptive?'auto':'base';limits();}
  el('engine').disabled=current!=='idle'||Number(el('profile').value)<4;
  if (current!=='idle' && state.profile) {el('profile').value=state.profile; describe();}
  el('connect').textContent=current==='idle'?'Conectar':'Desconectar';
  el('connect').disabled=current==='closing';
  el('reset').disabled=!['ready','idle'].includes(current);
  el('send').disabled=!['busy','ready'].includes(current)||(current==='busy'&&!state.thinking);
  el('send').textContent=current==='busy'?'Parar':'Enviar';
  const waiting=current==='busy'&&state.thinking;
  el('mode').textContent=waiting?'Processando':current==='busy'?'Interrompendo':modes[current];
  el('mode').classList.toggle('wait',!!waiting);
  el('ram').textContent=(state.free/1024).toFixed(2).replace('.',',')+' GiB';
  const temps=state.sensors|| (state.temp>0?{Linux:state.temp}:{});
  el('sensors').textContent=current==='idle'?'—':Object.entries(temps).map(([host,t])=>host+' '+(t>0?Math.round(t)+' °C':'sem leitura')).join(' · ')||'Sem leitura';
  el('reuse').textContent=state.reuse??'—';
  const plan=state.plans&&current!=='idle'?Object.entries(state.plans).map(([k,p])=>k+' · '+p.threads+' threads'+(p.blocks?' · '+p.blocks+' blocos':'')).join('  /  '):'';
  el('plan').textContent=plan;
  const who=({S:'Windows Server',W:'i5',T:'i5 + Linux adaptativo',R:'Server + Linux adaptativo'})[state.role];
  el('status').textContent=state.error||((who && current!=='idle'?who+' · ':'')+state.info);
  el('status').className=state.error?'err':'';
  const changes=JSON.stringify([state.messages,!!waiting]), panel=el('messages');
  if(previous!==changes && (previous || state.messages.length)){
    panel.replaceChildren();
    for(const [who,text] of state.messages){
      const msg=document.createElement('div'), by=document.createElement('b'), body=document.createElement('p');
      msg.className=who==='Você'?'msg user':'msg';by.textContent=who;body.textContent=text;
      msg.append(by,body);panel.append(msg);
    }
    if(waiting){
      const hint=document.createElement('p');hint.className='pending';hint.textContent='Pensando...';
      panel.append(hint);
    }
    const last=panel.lastElementChild;
    panel.scrollTop=panel.scrollHeight;
    if(last && last.getBoundingClientRect().top<panel.getBoundingClientRect().top){
      panel.scrollTop+=last.getBoundingClientRect().top-panel.getBoundingClientRect().top;
    }
  }
  previous=changes;
}
async function act(op,fields={}){
  if(done)return;
  const seq=++serial;
  try{
    const r=await fetch('/action',{method:'POST',headers:{'Content-Type':'application/json','X-Somar':token},body:JSON.stringify({op,...fields})});
    if(!r.ok)throw Error('Ação indisponível. Se recarregou a página, reabra o Studio pelo atalho.');
    const d=await r.json();
    if(seq===serial)draw(d);
    if(op==='quit'){done=true;el('status').textContent='Encerrando o Studio e liberando os participantes. Esta aba pode ser fechada.';}
    if(op==='ask')el('prompt').value='';
  }catch(e){el('status').textContent=e.message;el('status').className='err';}
}
el('profile').onchange=describe;
el('engine').onchange=describe;
el('connect').onclick=()=>{
  if(current!=='idle')return act('disconnect');
  const profile=Number(el('profile').value);
  const prompt=profile===3?'Permitir temporariamente a porta 49327 do Linux para os dois Windows durante a conexão?':
    'Autorizar a porta 49328 do Windows Server só para este PC e o auxiliar temporário durante a sessão? Os pesos serão copiados do Linux se necessário. Digite a senha apenas na janela do Windows.';
  if(profile===2||confirm(prompt+(profile===8?' O Linux libera TCP 49327 só para o Server na conexão direta.':'')))act('connect',{profile,confirm:true,context:Number(el('context').value),adaptive:['auto','batch'].includes(el('engine').value),balanced:[5,7].includes(profile)&&el('engine').value==='balance',grouped:profile>=4&&el('engine').value==='batch',windowed:profile>=4&&el('engine').value==='window'});
};
el('reset').onclick=()=>act('reset');
el('quit').onclick=()=>act('quit');
el('form').onsubmit=e=>{
  e.preventDefault();
  if(current==='busy')return act('stop');
  const text=el('prompt').value.trim();
  if(current==='ready'&&text)act('ask',{text,limit:Number(el('limit').value)});
};
el('prompt').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&current==='ready'){e.preventDefault();el('form').requestSubmit();}};
describe();
(async function poll(){if(done)return;await act('state');setTimeout(poll,700);})();
