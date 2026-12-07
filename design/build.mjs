import {readFile,mkdir,writeFile} from 'node:fs/promises';
const assets={};
for(const [path,type] of Object.entries({'/':'text/html; charset=utf-8','/practice.js':'text/javascript; charset=utf-8','/chat.css':'text/css; charset=utf-8','/computer.png':'image/png'})){
  const file=await readFile('public/'+(path==='/'?'index.html':path.slice(1)));
  assets[path]=[type,path.endsWith('.png')?file.toString('base64'):file.toString()];
}
const api=await readFile('worker/api.mjs','utf8');
await mkdir('dist/server',{recursive:true});
await writeFile('dist/server/index.js',api+'\nconst assets='+JSON.stringify(assets)+';\n'+`export default {async fetch(req,env){const path=new URL(req.url).pathname;if(path.startsWith('/api/'))return api(req,env);const asset=assets[path==='/index.html'?'/':path];if(!asset)return new Response('Not found',{status:404});const [type,value]=asset;return new Response(type==='image/png'?Uint8Array.from(atob(value),c=>c.charCodeAt(0)):value,{headers:{'Content-Type':type}})}}`);
