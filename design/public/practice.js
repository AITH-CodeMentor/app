const topics = [
 {name:'Поиск', icon:'[?]', desc:'Сужай область поиска и следи за границами.', title:'Первое вхождение', brief:'Дан отсортированный список целых чисел. Найди индекс первого вхождения x за O(log n). Если x отсутствует, верни −1.', example:'first([1, 2, 2, 4], 2) → 1', hints:['Какую половину отсортированного списка можно отбросить после одного сравнения?', 'При равенстве продолжай поиск слева: найденное вхождение может быть не первым.', 'Поддерживай интервал [lo, hi). После цикла проверь, указывает ли lo на x.'], answer:'def first(nums, x):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo if lo < len(nums) and nums[lo] == x else -1', explain:'Слева от lo лежат элементы меньше x. Граница hi сдвигается к первому возможному совпадению. На пустом списке проверка границы сразу даёт −1.'},
 {name:'Хеш-таблицы', icon:'{ }', desc:'Используй множества для поиска повторов.', title:'Первый повтор', brief:'Верни первое число, которое встретилось во второй раз при проходе слева направо. Если повторов нет, верни None.', example:'repeat([4, 2, 2, 4]) → 2', hints:['Что нужно помнить о просмотренной части списка?', 'Множество set позволяет быстро проверить, встречалось ли число.', 'Проверяй число до добавления в множество.'], answer:'def repeat(nums):\n    seen = set()\n    for value in nums:\n        if value in seen:\n            return value\n        seen.add(value)\n    return None',explain:'Перед каждой итерацией seen содержит все ранее просмотренные числа. Первое попадание в seen означает первый повтор. Среднее время — O(n).'},
 {name:'Стек', icon:'[ ]', desc:'Разбирай вложенные структуры в обратном порядке.', title:'Парные скобки', brief:'Строка содержит только круглые и квадратные скобки. Проверь, что у каждой открывающей скобки есть закрывающая того же типа и порядок вложенности соблюдён.', example:"balanced('([])') → True\nbalanced('([)]') → False", hints:['Какая открывающая скобка должна закрыться первой?', 'Сохраняй открывающие скобки в списке. Последняя добавленная должна закрыться раньше остальных.', 'Проверяй пустой стек перед pop() и после обхода строки.'],answer:"def balanced(text):\n    stack = []\n    pairs = {')': '(', ']': '['}\n    for ch in text:\n        if ch in '([':\n            stack.append(ch)\n        elif not stack or stack.pop() != pairs[ch]:\n            return False\n    return not stack",explain:'Стек хранит незакрытые скобки в порядке появления. Закрывающая должна совпасть с вершиной. После обхода пустой стек означает, что все пары закрыты.'}
];
const $=s=>document.querySelector(s);
const node=(tag,text='')=>Object.assign(document.createElement(tag),{textContent:text});
function read(key,fallback){try{return JSON.parse(localStorage.getItem(key))??fallback}catch{return fallback}}
function write(key,value){try{localStorage.setItem(key,JSON.stringify(value))}catch{$('#notice').textContent='Хранилище браузера заполнено. Черновик доступен до закрытия страницы.'}}
const cacheKey=key=>'codementor.workspace.'+key;
let guest=read(cacheKey('guest'),null);
if(!guest){
  guest={};
  for(const [key,value] of Object.entries(read('codementor.python.v1',{}))){
    const index=key==='own'?null:Number(key);
    const id=crypto.randomUUID();
    guest[id]={...value,id,topic:index,title:topics[index]?.title||'Своя задача',updated:Date.now()};
  }
  write(cacheKey('guest'),guest);
}
let current={key:'guest',name:'',chats:guest},active=null,homeDraft=null;
const pending=new Map();
function persist(ctx){write(cacheKey(ctx.key),ctx.chats)}
function saveChat(c,ctx=current){
  if(ctx.chats[c.id]!==c)return;
  c.updated=Date.now();c.dirty=true;persist(ctx);schedule(ctx,c);historyList()
}
function schedule(ctx,c){
  if(!ctx.name)return;
  const k=ctx.key+c.id;clearTimeout(pending.get(k));
  pending.set(k,setTimeout(()=>sync(ctx,c,k),450))
}
const busy=new Set();
async function sync(ctx,c,k){
  if(busy.has(k)||!c.dirty)return;
  busy.add(k);
  try{
    const {rev=0,dirty,...data}=c;
    const snapshot=JSON.stringify(data);
    const res=await fetch('/api/chat?user='+encodeURIComponent(ctx.name),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({chat:data,rev})});
    if(res.status===409){
      const remote=await fetchProfile(ctx.name);
      const oldId=c.id, previous=remote.chats.find(x=>x.id===oldId);
      if(previous)ctx.chats[oldId]=previous;
      c.id=crypto.randomUUID();c.rev=0;c.title+=' (копия)';ctx.chats[c.id]=c;
      if(current===ctx&&active===oldId)active=c.id;
      persist(ctx);schedule(ctx,c);historyList();return
    }
    if(!res.ok)throw Error();
    c.rev=(await res.json()).rev;
    const {rev:next,dirty:flag,...latest}=c;
    c.dirty=JSON.stringify(latest)!==snapshot;persist(ctx);if(c.dirty)schedule(ctx,c);
  }catch{if(ctx===current)$('#notice').textContent='Изменения сохранены в браузере. Синхронизация повторится при подключении.'}
  finally{busy.delete(k)}
}
async function fetchProfile(name){
  const res=await fetch('/api/profile?user='+encodeURIComponent(name),{method:'POST'});
  if(!res.ok)throw Error();return res.json()
}
function historyList(){
  const list=$('#history');list.replaceChildren();
  const items=Object.values(current.chats).sort((a,b)=>b.updated-a.updated);
  if(!items.length)list.append(node('p','Здесь появятся твои задачи.'));
  for(const c of items){
    const b=node('button',c.title);b.className='history-item';b.setAttribute('aria-current',String(c.id===active));
    b.onclick=()=>openChat(c);list.append(b)
  }
}
function drawer(show){$('#drawer').hidden=!show;$('#shade').hidden=!show;$('#menu').setAttribute('aria-expanded',String(show));if(show){historyList();$('#hide').focus()}else if($('#drawer').contains(document.activeElement))$('#menu').focus()}
function catalog(){const cards=$('#cards');cards.replaceChildren();topics.forEach((t,index)=>{
  const b=node('button');b.className='card';
  for(const [tag,text,cls] of [['span',t.icon,'symbol'],['strong',t.name,''],['small',t.desc,''],['span',Object.values(current.chats).some(c=>c.topic===index&&c.done)?'Практика завершена':'Python / '+t.title,'meta']]){
    const el=node(tag,text);el.className=cls;b.append(el)
  }
  b.onclick=()=>practice(index);cards.append(b)
})}
function make(topic=null){return {id:crypto.randomUUID(),title:topics[topic]?.title||'Новый чат',topic,updated:Date.now(),hints:0}}
function practice(index){const c=Object.values(current.chats).filter(c=>c.topic===index).sort((a,b)=>b.updated-a.updated)[0]||make(index);current.chats[c.id]=c;openChat(c);saveChat(c)}
function home(focus=false){
  catalog();active=null;homeDraft=make();$('#workspace').hidden=true;$('#landing').hidden=false;document.querySelector('footer').hidden=false;
  drawer(false);chat(homeDraft,true);if(focus){window.scrollTo(0,0);$('#home-input textarea').focus()}
}
function openChat(c){
  active=c.id;homeDraft=null;$('#landing').hidden=true;document.querySelector('footer').hidden=true;$('#workspace').hidden=false;
  drawer(false);chat(c,false);historyList();window.scrollTo(0,0)
}
function chat(state,onHome){
  const ctx=current, key=state.topic, topic=topics[key];
  const body=onHome?$('#home-input'):$('#body');body.replaceChildren();
  const save=()=>saveChat(state,ctx);
  function register(){
    if(!ctx.chats[state.id])ctx.chats[state.id]=state;
    if(onHome)state.title=(input.value.trim().split(/\s+/).join(' ').slice(0,55)||state.attachment?.name||'Новый чат');
  }
  state.hints ??= 0;
  if (!state.messages) {
    state.messages = [{text:topic ? topic.brief : 'Какую задачу разбираем? Пришли условие, затем добавь код и вопрос.', code:topic?.example}];
    for (const value of [state.brief, state.question, state.observations, state.reflection]) {
      if (value) state.messages.push({mine:true, text:value});
    }
    state.draft ??= state.code || '';
    if (topic) {
      for (const hint of topic.hints.slice(0,state.hints)) state.messages.push({text:hint});
      if (state.hints > 3 || state.done) state.messages.push({text:topic.explain,code:topic.answer});
    }
  }
  if(!onHome){$('#eyebrow').textContent='Чат-практикум / Python';$('#heading').textContent=state.title;}
  const log = node('div','');
  log.className = 'thread';
  log.setAttribute('role','log');
  log.setAttribute('aria-label','Переписка');
  const quick = node('div','');
  quick.className = 'quick';
  const form = document.createElement('form');
  form.className = 'composer';
  form.innerHTML = '<div class="file-chip"></div><textarea rows="2" aria-label="Сообщение" placeholder="Напиши сообщение или вставь код…"></textarea><div class="toolbar"><input type="file" accept=".py,.txt" hidden><button type="button" class="attach" title="Прикрепить файл .py или .txt"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m8 13 7-7a3 3 0 0 1 4 4L9 20a5 5 0 0 1-7-7L13 2m-8 13 10-10" transform="translate(2 1) scale(.9)"/></svg> Файл</button><button type="submit">Отправить</button></div><span class="chat-error" role="status"></span>';
  const input = form.querySelector('textarea'), file = form.querySelector('input'), send = form.querySelector('[type=submit]');
  const chip = form.querySelector('.file-chip'), error = form.querySelector('.chat-error');
  if(onHome)body.append(form);else body.append(log,quick,form,node('p','Автоматические подсказки · История в этом браузере'));
  if(!onHome)body.lastChild.className='chat-note';
  input.placeholder=onHome?'С какой задачей помочь?':'Напиши сообщение или вставь код…';
  input.value = state.draft || '';
  let loading = false;
  function refreshSend(){send.disabled = loading || !(input.value.trim() || state.attachment)}
  function showFile(){
    chip.replaceChildren();
    if(state.attachment){
      chip.append(node('span',state.attachment.name));
      const remove=node('button','Убрать');remove.type='button';
      remove.onclick=()=>{delete state.attachment;save();showFile()};chip.append(remove);
    }
    refreshSend();
  }
  function draw(message){
    const row=node('div',''); row.className='turn'+(message.mine?' mine':'');
    const who=node('div',message.mine?'Ты':'CodeMentor');who.className='speaker';
    const bubble=node('div',message.text||'');bubble.className='bubble';
    if(message.code)bubble.append(node('pre',message.code));
    if(message.file){const details=node('details','');details.append(node('summary',message.file.name),node('pre',message.file.content));bubble.append(details)}
    row.append(who,bubble);log.append(row);
  }
  function add(message){state.messages.push(message);draw(message);save();log.scrollTop=log.scrollHeight}
  function option(label,fn){const b=node('button',label);b.onclick=fn;quick.append(b)}
  function options(){
    quick.replaceChildren();
    if(!topic)return;
    if(state.done){option('Следующая задача',()=>practice((key+1)%topics.length));return}
    if(state.hints<=3)option(state.hints===3?'Показать разбор':'Нужна подсказка',()=>{
      add({mine:true,text:state.hints===3?'Покажи разбор.':'Дай подсказку.'});
      const hint=topic.hints[state.hints++];
      add(hint?{text:hint}:{text:topic.explain,code:topic.answer});options()
    });
    if(state.submitted)option('Завершить практику',()=>{
      state.done=true;add({mine:true,text:'Завершить практику'});
      add({text:'Практика завершена. '+topic.explain,code:topic.answer});catalog();options()
    });
  }
  input.oninput=()=>{state.draft=input.value;if(input.value.trim()||ctx.chats[state.id]){register();save()}refreshSend()};
  form.querySelector('.attach').onclick=()=>file.click();
  file.onchange=async()=>{
    const chosen=file.files[0];file.value='';if(!chosen)return;
    if(!/\.(py|txt)$/i.test(chosen.name)||chosen.size>100*1024){error.textContent='Выбери файл .py или .txt размером до 100 КБ.';return}
    loading=true;refreshSend();error.textContent='';
    try{
      const content=await chosen.text();
      if(!content.trim())throw Error();
      state.attachment={name:chosen.name,content};register();save()
    }catch{error.textContent='Не удалось прочитать файл. Проверь, что в нём есть текст.'}
    finally{loading=false;showFile()}
  };
  form.onsubmit=e=>{
    e.preventDefault();if(send.disabled)return;
    register();
    const message={mine:true,text:input.value,file:state.attachment};
    delete state.attachment;state.draft='';input.value='';error.textContent='';
    add(message);state.submitted=(state.submitted||0)+1;
    const prompts=topic?
      ['Проследи за значениями переменных на примере из условия. Где результат становится понятен?', 'Какой граничный случай стоит проверить? Запиши вход и ожидаемый ответ.', 'Сколько шагов и дополнительной памяти требует твой подход?']:
      ['Какой результат ожидаешь? Пришли пример входа и код, если ещё не добавил его.', 'Пройди пример по шагам. На какой строке значения впервые расходятся с ожидаемыми?', 'Измени решение и пришли новую попытку с результатом на том же входе.'];
    add({text:prompts[(state.submitted-1)%prompts.length]});if(onHome){openChat(state);$('#workspace textarea').focus()}else{showFile();options();input.focus()}
  };
  input.onkeydown=e=>{if(e.key==='Enter'&&(!e.shiftKey)&&!e.isComposing){e.preventDefault();form.requestSubmit()}};
  state.messages.forEach(draw);options();showFile();log.scrollTop=log.scrollHeight;
}
const account=$('#account'),login=$('#login'),user=$('#username'),loginStatus=$('#login-status');
let loginTicket=0;
async function connect(name,importGuest){
  const ticket=++loginTicket;
  const remote=await fetchProfile(name);if(ticket!==loginTicket)return;
  const ctx={name,key:remote.key,chats:Object.fromEntries(remote.chats.map(c=>[c.id,c]))};
  const cached=read(cacheKey(ctx.key),{});
  for(const c of Object.values(cached))if(c.dirty)ctx.chats[c.id]=c;
  if(importGuest&&current.key==='guest'){
    for(const c of Object.values(guest))if(!ctx.chats[c.id])ctx.chats[c.id]={...structuredClone(c),rev:0,dirty:true};
  }
  persist(ctx);current=ctx;
  if(importGuest){guest={};write(cacheKey('guest'),guest)}
  write('codementor.username',name);account.textContent='@'+name;
  for(const c of Object.values(ctx.chats))if(c.dirty)schedule(ctx,c);
  $('#notice').textContent='';home();if(login.open)login.close()
}
account.onclick=()=>{loginStatus.textContent='';user.value=current.name;$('#logout').hidden=!current.name;login.showModal();user.focus()};
login.querySelector('.close').onclick=()=>login.close();
$('#login-form').onsubmit=async e=>{
  e.preventDefault();const name=user.value.trim().normalize('NFKC').toLowerCase();
  if(!/^[\p{L}\p{N}_-]{1,32}$/u.test(name)){loginStatus.textContent='Используй до 32 букв, цифр, дефисов или подчёркиваний.';return}
  $('#connect').disabled=true;loginStatus.textContent='Подключаем профиль…';
  try{await connect(name,true)}catch{loginStatus.textContent='Не удалось подключиться. Попробуй ещё раз.'}finally{$('#connect').disabled=false}
};
$('#logout').onclick=()=>{loginTicket++;current={key:'guest',name:'',chats:guest};write('codementor.username','');account.textContent='Войти';login.close();home()};
$('#menu').onclick=()=>drawer($('#drawer').hidden);$('#hide').onclick=$('#shade').onclick=()=>drawer(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('#drawer').hidden)drawer(false)});
$('#new-chat').onclick=()=>home(true);$('.own').onclick=()=>home(true);$('.logo').onclick=e=>{e.preventDefault();home(true)};
document.querySelectorAll('nav a').forEach(a=>a.onclick=()=>{if($('#landing').hidden)home()});
window.addEventListener('online',()=>{for(const c of Object.values(current.chats))if(c.dirty)schedule(current,c)});
home();const remembered=read('codementor.username','');
if(remembered)connect(remembered,false).catch(()=>{$('#notice').textContent='Профиль недоступен. Можно продолжить в гостевом режиме.'});
