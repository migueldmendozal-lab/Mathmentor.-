/* MathMentor 3.2 — AI tutor workspace, browser-local history, and formatted math.
   The existing /api/tutor endpoint and photo-resize flow remain in index.html. */
const MM_TUTOR_STORAGE_V32="mm_tutor_conversations_v1";
const MM_TUTOR_LIMIT_V32=18;
let tutorConversationsV32=loadTutorConversationsV32();
let currentTutorConversationV32=null;

function loadTutorConversationsV32(){
 try{
  const saved=JSON.parse(localStorage.getItem(MM_TUTOR_STORAGE_V32)||"[]");
  if(!Array.isArray(saved))return [];
  return saved.filter(item=>item&&typeof item.id==="string"&&Array.isArray(item.messages))
   .map(item=>({
    id:item.id,
    title:typeof item.title==="string"?item.title:"Math conversation",
    updatedAt:item.updatedAt||new Date().toISOString(),
    messages:item.messages.filter(message=>message&&["user","assistant"].includes(message.role)&&typeof message.content==="string")
     .slice(-60).map(message=>({
      role:message.role,content:message.content.slice(0,9000),
      createdAt:message.createdAt||"",hasImage:!!message.hasImage
     }))
   }))
   .sort((a,b)=>new Date(b.updatedAt)-new Date(a.updatedAt))
   .slice(0,MM_TUTOR_LIMIT_V32);
 }catch(error){return []}
}
function tutorSaveHistoryV32(){
 if(!currentTutorConversationV32||!currentTutorConversationV32.messages.length)return;
 currentTutorConversationV32.updatedAt=new Date().toISOString();
 tutorConversationsV32=[currentTutorConversationV32,...tutorConversationsV32.filter(item=>item.id!==currentTutorConversationV32.id)]
  .sort((a,b)=>new Date(b.updatedAt)-new Date(a.updatedAt)).slice(0,MM_TUTOR_LIMIT_V32);
 try{localStorage.setItem(MM_TUTOR_STORAGE_V32,JSON.stringify(tutorConversationsV32))}
 catch(error){
  const status=document.getElementById("tutorUploadStatus");
  if(status)status.textContent="Browser storage is full. This chat still works, but history may not save.";
 }
 renderTutorConversationListV32();
}
function createTutorConversationV32(){
 currentTutorConversationV32={
  id:"chat-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,8),
  title:"New conversation",updatedAt:new Date().toISOString(),messages:[]
 };
 tutorHistory=[];
 renderTutorConversationV32();
 renderTutorConversationListV32();
}
function exportTutorHistoryV32(){
 const payload={
  app:"MathMentor",
  exportedAt:new Date().toISOString(),
  note:"Conversation history is stored locally in this browser. Worksheet image files are not included.",
  conversations:tutorConversationsV32
 };
 const blob=new Blob([JSON.stringify(payload,null,2)],{type:"application/json"});
 const url=URL.createObjectURL(blob);
 const link=document.createElement("a");
 link.href=url;
 link.download="mathmentor-chat-history-"+new Date().toISOString().slice(0,10)+".json";
 document.body.append(link);
 link.click();
 link.remove();
 window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function deleteTutorConversationV32(id){
 const conversation=tutorConversationsV32.find(item=>item.id===id);
 if(!conversation)return;
 if(!window.confirm("Delete this conversation from this browser? This cannot be undone."))return;
 tutorConversationsV32=tutorConversationsV32.filter(item=>item.id!==id);
 try{localStorage.setItem(MM_TUTOR_STORAGE_V32,JSON.stringify(tutorConversationsV32))}
 catch(error){}
 if(currentTutorConversationV32?.id===id){
  currentTutorConversationV32=null;
  tutorHistory=[];
  createTutorConversationV32();
 }else{
  renderTutorConversationListV32();
 }
}
function clearTutorHistoryV32(){
 if(!tutorConversationsV32.length)return;
 if(!window.confirm("Delete all saved MathMentor conversations from this browser? This cannot be undone."))return;
 tutorConversationsV32=[];
 try{localStorage.removeItem(MM_TUTOR_STORAGE_V32)}catch(error){}
 currentTutorConversationV32=null;
 tutorHistory=[];
 createTutorConversationV32();
}
function renderTutorConversationListV32(){
 const list=document.getElementById("tutorConversationList");
 if(!list)return;
 list.replaceChildren();
 if(!tutorConversationsV32.length){
  const empty=document.createElement("div");
  empty.className="tutor-history-empty";
  empty.innerHTML='<span aria-hidden="true">✧</span><strong>Your chats will appear here</strong><small>Start a conversation to build your study history.</small>';
  list.append(empty);return;
 }
 tutorConversationsV32.forEach(conversation=>{
  const row=document.createElement("div");
  row.className="tutor-history-row";
  const button=document.createElement("button");
  button.type="button";
  button.className="tutor-history-item"+(currentTutorConversationV32?.id===conversation.id?" active":"");
  button.setAttribute("aria-current",currentTutorConversationV32?.id===conversation.id?"page":"false");
  const title=document.createElement("span");
  title.className="tutor-history-title";
  title.textContent=conversation.title||"Math conversation";
  const date=document.createElement("small");
  date.textContent=new Date(conversation.updatedAt).toLocaleDateString(undefined,{month:"short",day:"numeric"});
  button.append(title,date);
  button.addEventListener("click",()=>loadTutorConversationV32(conversation.id));
  const remove=document.createElement("button");
  remove.type="button";
  remove.className="tutor-history-delete";
  remove.textContent="×";
  remove.setAttribute("aria-label","Delete conversation: "+(conversation.title||"Math conversation"));
  remove.title="Delete conversation";
  remove.addEventListener("click",()=>deleteTutorConversationV32(conversation.id));
  row.append(button,remove);
  list.append(row);
 });
}
function renderTutorConversationV32(){
 const chat=document.getElementById("tutorChat");
 if(!chat)return;
 chat.replaceChildren();
 const messages=currentTutorConversationV32?.messages||[];
 const prompts=document.getElementById("tutorPrompts");
 if(prompts)prompts.classList.toggle("hidden",messages.length>0);
 if(!messages.length){
  appendTutorMessage("assistant","Hi! I'm your MathMentor. We can explore anything from basic arithmetic to advanced mathematics. Tell me what you're working on, and we'll make the steps clear.");
 }else{
  messages.forEach(message=>appendTutorMessage(message.role,message.content,null,{
   hasImage:message.hasImage,createdAt:message.createdAt
  }));
 }
 chat.scrollTop=chat.scrollHeight;
 renderTutorConversationListV32();
}
function loadTutorConversationV32(id){
 const conversation=tutorConversationsV32.find(item=>item.id===id);
 if(!conversation)return;
 currentTutorConversationV32=conversation;
 tutorHistory=conversation.messages.map(message=>({role:message.role,content:message.content})).slice(-12);
 clearTutorImage();
 renderTutorConversationV32();
 document.getElementById("tutorInput").focus();
}
function openTutor(){
 hideSections();
 document.getElementById("tutorPage").classList.remove("hidden");
 if(!currentTutorConversationV32)createTutorConversationV32();
 else renderTutorConversationListV32();
 document.getElementById("tutorInput").focus();
}
function tutorEscapeHtmlV32(value){
 return String(value).replace(/[&<>"']/g,char=>({
  "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
 }[char]));
}
function tutorInlineHtmlV32(value){
 const codeParts=[];
 let html=tutorEscapeHtmlV32(value).replace(/\x60([^\x60]+)\x60/g,(_,code)=>{
  const index=codeParts.push("<code>"+code+"</code>")-1;
  return "%%MATHMENTORCODE"+index+"%%";
 });
 html=html.replace(/\*\*(.+?)\*\*/g,"<strong>$1</strong>")
  .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g,"$1<em>$2</em>");
 return html.replace(/%%MATHMENTORCODE(\d+)%%/g,(_,index)=>codeParts[Number(index)]||"");
}
function tutorMarkdownHtmlV32(text){
 const value=String(text||"").replace(/\r\n?/g,"\n").trim();
 if(!value)return "<p></p>";
 return value.split(/\n{2,}/).map(block=>{
  const trimmed=block.trim();
  if(/^\x60{3}/.test(trimmed)){
   const code=trimmed.replace(/^\x60{3}[^\n]*\n?/,"").replace(/\n?\x60{3}$/,"");
   return "<pre><code>"+tutorEscapeHtmlV32(code)+"</code></pre>";
  }
  const heading=trimmed.match(/^(#{1,3})\s+([\s\S]+)$/);
  if(heading){
   const level=heading[1].length+1;
   return "<h"+level+">"+tutorInlineHtmlV32(heading[2])+"</h"+level+">";
  }
  const lines=trimmed.split("\n");
  if(lines.every(line=>/^\s*[-*]\s+/.test(line))){
   return "<ul>"+lines.map(line=>"<li>"+tutorInlineHtmlV32(line.replace(/^\s*[-*]\s+/,""))+"</li>").join("")+"</ul>";
  }
  if(lines.every(line=>/^\s*\d+[.)]\s+/.test(line))){
   return "<ol>"+lines.map(line=>"<li>"+tutorInlineHtmlV32(line.replace(/^\s*\d+[.)]\s+/,""))+"</li>").join("")+"</ol>";
  }
  return "<p>"+lines.map(tutorInlineHtmlV32).join("<br>")+"</p>";
 }).join("");
}
function typesetTutorMathV32(element){
 if(window.MathJax&&typeof window.MathJax.typesetPromise==="function"){
  window.MathJax.typesetPromise([element]).catch(()=>{});
 }
}
function appendTutorMessage(role,text,imageUrl,options={}){
 const chat=document.getElementById("tutorChat");
 const row=document.createElement("div");
 const avatar=document.createElement("div");
 const bubble=document.createElement("div");
 const header=document.createElement("div");
 const name=document.createElement("strong");
 const time=document.createElement("time");
 const body=document.createElement("div");
 row.className="tutor-message "+role;
 avatar.className="tutor-avatar";
 avatar.textContent=role==="assistant"?"∑":"You";
 bubble.className="tutor-bubble";
 header.className="tutor-message-header";
 name.textContent=role==="assistant"?"MathMentor":"You";
 const created=options.createdAt?new Date(options.createdAt):new Date();
 time.className="tutor-message-time";
 time.dateTime=created.toISOString();
 time.textContent=options.createdAt?created.toLocaleTimeString([],{hour:"numeric",minute:"2-digit"}):"Now";
 header.append(name,time);
 bubble.append(header);
 if(imageUrl){
  const image=document.createElement("img");
  image.className="tutor-chat-image";
  image.src=imageUrl;
  image.alt="Photo attached with this math question";
  bubble.append(image);
 }else if(options.hasImage){
  const attachment=document.createElement("div");
  attachment.className="tutor-history-attachment";
  attachment.textContent="📎 A worksheet photo was attached. Photo files aren't kept in chat history.";
  bubble.append(attachment);
 }
 body.className="tutor-rich-content";
 body.innerHTML=tutorMarkdownHtmlV32(text);
 bubble.append(body);
 if(role==="assistant"&&String(text||"").trim()){
  const actions=document.createElement("div");
  const copy=document.createElement("button");
  actions.className="tutor-message-actions";
  copy.type="button";
  copy.className="tutor-copy-button";
  copy.textContent="Copy answer";
  copy.setAttribute("aria-label","Copy MathMentor answer");
  copy.addEventListener("click",async()=>{
   const original=copy.textContent;
   try{
    if(navigator.clipboard&&window.isSecureContext){
     await navigator.clipboard.writeText(String(text));
    }else{
     const helper=document.createElement("textarea");
     helper.value=String(text);
     helper.setAttribute("readonly","");
     helper.style.position="fixed";
     helper.style.opacity="0";
     document.body.append(helper);
     helper.select();
     const copied=document.execCommand("copy");
     helper.remove();
     if(!copied)throw new Error("Copy unavailable");
    }
    copy.textContent="Copied!";
   }catch(error){copy.textContent="Couldn't copy";}
   window.setTimeout(()=>{copy.textContent=original},1600);
  });
  actions.append(copy);
  bubble.append(actions);
 }
 row.append(avatar,bubble);
 chat.append(row);
 typesetTutorMathV32(body);
 chat.scrollTop=chat.scrollHeight;
 return row;
}
function updateTutorCounterV32(){
 const input=document.getElementById("tutorInput");
 const counter=document.getElementById("tutorMessageCounter");
 if(counter&&input)counter.textContent=input.value.length+" / 3000";
}
function useTutorPrompt(text){
 const input=document.getElementById("tutorInput");
 input.value=text;
 updateTutorCounterV32();
 input.focus();
 if(!text.endsWith(": ")&&!text.endsWith(" "))sendTutorMessage();
}
function clearTutorChat(){
 createTutorConversationV32();
 clearTutorImage();
 document.getElementById("tutorInput").value="";
 updateTutorCounterV32();
 document.getElementById("tutorInput").focus();
}
async function sendTutorMessage(){
 const input=document.getElementById("tutorInput");
 const button=document.getElementById("tutorSend");
 const typed=input.value.trim();
 const image=tutorImage;
 if((!typed&&!image)||button.disabled)return;
 if(!currentTutorConversationV32)createTutorConversationV32();
 const message=typed||(image?"Please read the math problem in this photo and guide me through it step by step.":"");
 currentTutorConversationV32.messages.push({
  role:"user",content:message,createdAt:new Date().toISOString(),hasImage:!!image
 });
 if(currentTutorConversationV32.title==="New conversation"){
  const title=(typed||"Math worksheet question").replace(/\s+/g," ").slice(0,46);
  currentTutorConversationV32.title=title+(typed.length>46?"…":"");
 }
 tutorHistory.push({role:"user",content:message});
 tutorHistory=tutorHistory.slice(-12);
 appendTutorMessage("user",message,image&&image.dataUrl);
 tutorSaveHistoryV32();
 document.getElementById("tutorPrompts").classList.add("hidden");
 input.value="";
 updateTutorCounterV32();
 button.disabled=true;
 button.textContent="Thinking…";
 const typing=appendTutorMessage("assistant","Working through your question and preparing a clear explanation…");
 typing.querySelector(".tutor-rich-content").classList.add("tutor-typing");
 try{
  const response=await fetch("/api/tutor",{
   method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({messages:tutorHistory.slice(-12),image:image?image.dataUrl:null})
  });
  const data=await response.json().catch(()=>({}));
  if(!response.ok)throw new Error(data.error||"The tutor service is not available right now.");
  const answer=typeof data.answer==="string"&&data.answer.trim()?data.answer.trim():"I couldn't form a clear answer just now. Could you rephrase your question?";
  typing.remove();
  const createdAt=new Date().toISOString();
  currentTutorConversationV32.messages.push({role:"assistant",content:answer,createdAt,hasImage:false});
  tutorHistory.push({role:"assistant",content:answer});
  tutorHistory=tutorHistory.slice(-12);
  appendTutorMessage("assistant",answer,null,{createdAt});
  tutorSaveHistoryV32();
  if(image&&tutorImage===image)clearTutorImage();
 }catch(error){
  typing.remove();
  input.value=typed;
  updateTutorCounterV32();
  appendTutorMessage("assistant",error.message||"I couldn't connect to the AI tutor. Please try again.");
 }finally{
  button.disabled=false;
  button.innerHTML='Send message <span aria-hidden="true">↑</span>';
  input.focus();
 }
}
const tutorInputV32=document.getElementById("tutorInput");
tutorInputV32?.addEventListener("input",updateTutorCounterV32);
tutorInputV32?.addEventListener("keydown",event=>{
 if(event.key==="Enter"&&!event.shiftKey&&!event.isComposing){
  event.preventDefault();
  sendTutorMessage();
 }
});
renderTutorConversationListV32();
