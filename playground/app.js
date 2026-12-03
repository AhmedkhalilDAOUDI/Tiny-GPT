"use strict";
const $ = id => document.getElementById(id);
const prompt = $("prompt"), log = $("log"), send = $("send");
let busy = false;
function bubble(name,text,kind){const node=document.createElement("article");node.className="bubble "+kind;const tag=document.createElement("p");tag.className="speaker";tag.textContent=name;const body=document.createElement("p");body.className="body";body.textContent=text;node.append(tag,body);log.append(node);return {node,body};}
function showLast(){window.scrollTo(0,document.documentElement.scrollHeight);}
document.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>{prompt.value=b.dataset.example;prompt.focus();}));
$("clear").addEventListener("click",()=>{if(busy)return;log.replaceChildren();$("intro").hidden=false;prompt.value="";prompt.focus();window.scrollTo(0,0);});
prompt.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("prompt-form").requestSubmit();}});
$("prompt-form").addEventListener("submit",async e=>{
 e.preventDefault();if(busy||!prompt.value.trim())return;const input=prompt.value;busy=true;send.disabled=true;$("clear").disabled=true;
 $("intro").hidden=true;prompt.value="";bubble("You",input,"user");const reply=bubble("Tiny GPT","Generating.","assistant");showLast();
 try{
  const res=await fetch("/complete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:input,length:Number($("length").value),temperature:Number($("temp").value)})});
  const info=await res.json();if(!res.ok)throw new Error(info.error||"The request failed.");
  reply.body.textContent=info.continuation;
  const note=document.createElement("p");note.className="meta";note.textContent=info.new_bytes+" new bytes � "+info.device+(info.prompt_truncated?" � used last 64 input bytes":"");reply.node.append(note);
 }catch(error){reply.body.textContent=error.message||"The local server is unavailable.";prompt.value=input;}
 finally{busy=false;send.disabled=false;$("clear").disabled=false;showLast();prompt.focus();}
});
