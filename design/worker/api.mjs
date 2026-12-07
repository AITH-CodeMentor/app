const json = (data,status=200) => Response.json(data,{status,headers:{'Cache-Control':'no-store'}});
export async function api(request,env) {
  const owner=request.headers.get('oai-authenticated-user-id');
  if(!owner)return json({error:'Открой сайт в своём аккаунте ChatGPT.'},401);
  const url=new URL(request.url);
  if(request.method!=='GET' && request.headers.get('origin')!==url.origin)return json({},403);
  const name=(url.searchParams.get('user')||'').normalize('NFKC').toLowerCase();
  if(!/^[\p{L}\p{N}_-]{1,32}$/u.test(name))return json({error:'Проверь имя пользователя.'},400);
  const db=env.DB;
  if(url.pathname==='/api/profile' && request.method==='POST'){
    await db.prepare('INSERT OR IGNORE INTO profiles(owner,name) VALUES (?,?)').bind(owner,name).run();
    const rows=await db.prepare('SELECT id,rev,payload FROM conversations WHERE owner=? AND name=?').bind(owner,name).all();
    const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify([owner,name])));
    const key=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');
    return json({key,chats:rows.results.map(r=>({...JSON.parse(r.payload),rev:r.rev}))});
  }
  if(url.pathname==='/api/chat' && request.method==='PUT'){
    const {chat,rev}=await request.json();
    if(!chat || !/^[\da-f-]{36}$/.test(chat.id)||!Number.isInteger(rev)||rev<0)return json({},400);
    const payload=JSON.stringify(chat);
    if(new TextEncoder().encode(payload).length>1800000)return json({error:'Чат слишком большой для синхронизации.'},413);
    const stmt=rev===0?db.prepare('INSERT OR IGNORE INTO conversations(owner,name,id,rev,payload) SELECT ?,?,?,1,? WHERE EXISTS(SELECT 1 FROM profiles WHERE owner=? AND name=?)').bind(owner,name,chat.id,payload,owner,name):
      db.prepare('UPDATE conversations SET rev=rev+1,payload=? WHERE owner=? AND name=? AND id=? AND rev=?').bind(payload,owner,name,chat.id,rev);
    const result=await stmt.run();
    return result.meta.changes?json({rev:rev+1}):json({},409);
  }
  return json({},404);
}
