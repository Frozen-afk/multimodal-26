'use strict';
const $ = s => document.querySelector(s);
const state = {course: '', assessment: null, question: null, pending: false};
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function notice(message) { $('#notice').textContent=message; $('#notice').hidden=!message; }
async function api(path, options={}) {
  const response=await fetch('/api'+path, {...options, headers: options.body instanceof FormData ? {} : {'Content-Type':'application/json',...(options.headers||{})}});
  const data=await response.json();
  if(!response.ok) throw new Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail));
  return data;
}
function post(path, data) { return api(path,{method:'POST',body:JSON.stringify(data)}); }
async function busy(button, action) {
  if(button?.disabled) return;
  if(button) button.disabled=true;
  notice('');
  try { await action(); } catch(error) {notice(error.message);} finally {if(button) button.disabled=false;}
}
function requireCourse() {if(!state.course) throw new Error('Create or choose a course first.');}
function citations(items=[]) {return items.map(c=>`<a class="cite" href="${esc(c.url)}" target="_blank" rel="noopener" data-citation="${esc(c.url)}">↗ ${c.locator.type==='page'?'Page '+c.locator.page:Math.floor(c.locator.t0/60)+':'+String(Math.floor(c.locator.t0%60)).padStart(2,'0')}</a>`).join('');}
function tutorResult(result) {
  if(result.declined) return `<p>${esc(result.reason)}</p>`;
  const explanation=`<section class="answer-section"><h3>${result.graded?'Feedback':'Brief explanation'}</h3>${result.segments.map(s=>`<p>${esc(s.text)}</p>${citations(s.citations)}`).join('')}</section>`;
  if(result.graded) return explanation+`<small>Graded explanation · Score ${Math.round(result.score*100)}% · Mastery ${Math.round(result.mastery*100)}%</small>`;
  const example=result.example?`<section class="answer-section"><h3>Example</h3><p>${esc(result.example.text)}</p>${citations(result.example.citations)}</section>`:'';
  const visual=result.visual?`<figure class="source-visual"><a href="${esc(result.visual.citation.url)}" data-citation="${esc(result.visual.citation.url)}" target="_blank" rel="noopener"><img src="${esc(result.visual.image_url)}" alt="Referenced page or frame from your course material" loading="lazy"></a><figcaption>From your course material · ${citations([result.visual.citation])}</figcaption></figure>`:'';
  const related=result.related_topic?`<section class="related-topic"><h3>Explore next</h3><p>Would you like to study <strong>${esc(result.related_topic.name)}</strong>?</p><button type="button" class="secondary" data-followup="${esc(result.related_topic.question)}">Yes, explain it →</button>${citations([result.related_topic.citation])}</section>`:'';
  return explanation+example+visual+related+'<small>Checked against cited course evidence.</small>';
}
document.addEventListener('click', event=>{
  const followup=event.target.closest('[data-followup]');
  if(followup){$('#tutor-mode').value='ask';$('#teachback-label').hidden=true;$('#message').value=followup.dataset.followup;$('#chat-form').requestSubmit();return;}
  const link=event.target.closest('[data-citation]');
  if(link && !$('#tutor').hidden && !event.ctrlKey && !event.metaKey){event.preventDefault();$('#source-frame').src=link.dataset.citation;$('#source-frame').hidden=false;$('#source-hint').hidden=true;}
});
for(const button of document.querySelectorAll('nav button')) button.onclick=()=>{
  for(const view of document.querySelectorAll('.view')) view.hidden=view.id!==button.dataset.view;
  for(const b of document.querySelectorAll('nav button')) b.classList.toggle('active',b===button);
  $('#view-label').textContent=button.textContent.trim();
  if(button.dataset.view==='progress') busy(null,loadDashboard);
};
async function loadCourses(selected) {
  const courses=await api('/courses');
  $('#course-select').innerHTML='<option value="">Choose a course</option>'+courses.map(c=>`<option value="${esc(c.id)}">${esc(c.title)}</option>`).join('');
  state.course=selected || (courses.some(c=>c.id===localStorage.course)?localStorage.course:courses[0]?.id) || '';
  $('#course-select').value=state.course;
  await refresh();
}
$('#course-select').onchange=()=>busy(null,async()=>{state.course=$('#course-select').value;localStorage.course=state.course;state.assessment=null;state.question=null;$('#conversation').replaceChildren();$('#source-frame').hidden=true;$('#quiz').textContent='Set your scope to begin a new session.';await refresh();await loadDashboard();});
$('#new-course').onclick=()=>$('#course-dialog').showModal();
$('#cancel-course').onclick=()=>$('#course-dialog').close();
$('#course-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{const c=await post('/courses',{title:$('#course-title').value});$('#course-dialog').close();$('#course-form').reset();await loadCourses(c.id);});};
$('#upload-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{requireCourse();const data=new FormData();data.append('course_id',state.course);data.append('file',$('#upload-file').files[0]);await api('/sources',{method:'POST',body:data});$('#upload-form').reset();await refresh();});};
$('#refresh').onclick=()=>busy($('#refresh'),refresh);
async function refresh() {
  if(!state.course){$('#sources').innerHTML='<p>Create a course to add your first source.</p>';return;}
  const course=state.course;
  const [sources,concepts,bank,jobs,sessions]=await Promise.all([api(`/courses/${state.course}/sources`),api(`/courses/${state.course}/concepts`),api(`/courses/${state.course}/bank`),api(`/courses/${state.course}/jobs`),api(`/courses/${state.course}/assessments`)]);
  if(course!==state.course)return;
  $('#source-count').textContent=sources.length;$('#concept-count').textContent=concepts.length;$('#bank-count').textContent=bank.approved;
  $('#sources').innerHTML=sources.length?sources.map(s=>`<article class="source"><span class="source-icon">${esc(s.kind.toUpperCase())}</span><div class="source-body"><strong>${esc(s.title)}</strong><p>${s.unit_count} source units ${s.error?'· '+esc(s.error):''}</p></div><span class="badge ${esc(s.status)}">${esc(s.status)}</span>${s.status==='failed'?`<button class="text-button" data-retry="${s.id}">Retry</button>`:''}</article>`).join(''):'<p>Your library is ready for its first source.</p>';
  for(const b of document.querySelectorAll('[data-retry]')) b.onclick=()=>busy(b,async()=>{await post(`/sources/${b.dataset.retry}/retry`,{});await refresh();});
  const scope=$('#scope').value;
  const selectedConcept=$('#teachback-concept').value;
  $('#teachback-concept').innerHTML=concepts.map(c=>`<option value="${c.id}">${esc(c.name)}</option>`).join('');
  if(concepts.some(c=>c.id===selectedConcept))$('#teachback-concept').value=selectedConcept;
  $('#sessions').innerHTML=sessions.slice(-5).reverse().map(a=>`<p><button class="text-button" data-session="${a.id}" data-status="${a.status}">${esc(a.kind)} · ${a.answered}/${a.count} · ${a.status==='active'?'Resume':esc(a.status)}</button></p>`).join('');
  for(const b of document.querySelectorAll('[data-session]'))b.onclick=()=>busy(b,async()=>{state.assessment=b.dataset.session;if(b.dataset.status==='active')await nextQuestion();else await showReport();});
  $('#scope').innerHTML='<option value="">Whole course</option>'+concepts.map(c=>`<option value="${c.id}">${esc(c.name)}</option>`).join('');$('#scope').value=scope;
  $('#jobs').innerHTML=jobs.slice(-3).map(j=>`<small>Question generation: ${esc(j.status)}${j.approved!==undefined?' · '+j.approved+'/'+j.requested+' approved':''}${j.error?' · '+esc(j.error):''}</small>`).join('');
}
$('#chat-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{
  requireCourse();const text=$('#message').value; const course=state.course;
  $('#conversation .empty')?.remove();const user=document.createElement('div');user.className='message user';user.textContent=text;$('#conversation').append(user);$('#message').value='';
  const loading=document.createElement('div');loading.className='message';loading.textContent='Retrieving material and checking the answer…';$('#conversation').append(loading);
  try {const result=await post('/chat',{course_id:course,message:text,mode:$('#tutor-mode').value,concept_id:$('#tutor-mode').value==='teach_back'?$('#teachback-concept').value:null,event_id:crypto.randomUUID()});if(state.course!==course){loading.remove();return;}
    loading.innerHTML=tutorResult(result);
  } catch(error){loading.textContent=error.message;throw error;}
  $('#conversation').scrollTop=$('#conversation').scrollHeight;
});};
function scopeRequest(){requireCourse();return {course_id:state.course,kind:$('#assessment-kind').value,count:Number($('#question-count').value),types:$('#question-type').value==='mixed'?['mcq','short','numeric']:[$('#question-type').value],concept_ids:$('#scope').value?[$('#scope').value]:[]};}
$('#generate').onclick=()=>busy($('#generate'),async()=>{await post('/questions/generate',scopeRequest());await refresh();notice('Question generation is queued. Approval counts will appear here.');});
$('#assessment-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{const a=await post('/assessments',scopeRequest());state.assessment=a.id;await nextQuestion();});};
async function nextQuestion(){
  const {question:q}=await api(`/assessments/${state.assessment}/next`);state.question=q;
  if(!q){await showReport();return;}
  $('#quiz').innerHTML=`<div class="eyebrow">${esc(q.type)} QUESTION</div><h2>${esc(q.stem)}</h2><form id="answer-form">${q.type==='mcq'?q.options.map(o=>`<label class="option"><input type="radio" name="response" value="${esc(o.id)}" required><span>${esc(o.text)}</span></label>`).join(''):q.type==='short'?'<textarea name="response" aria-label="Your answer" placeholder="Explain your reasoning…" required></textarea>':`<label>Numeric answer<input name="response" type="text" inputmode="decimal" required></label><label>Unit<input name="unit" value="${esc(q.unit)}"></label>`}<button class="primary" type="submit">Check answer</button></form><div id="feedback"></div><button id="end-session" class="text-button">End session & see report</button>`;
  $('#end-session').onclick=()=>busy($('#end-session'),async()=>{await post(`/assessments/${state.assessment}/finish`,{});await showReport();await refresh();});
  const eventId=crypto.randomUUID();
  $('#answer-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{
    const form=new FormData(event.currentTarget);const result=await post(`/assessments/${state.assessment}/answer`,{question_id:q.id,response:form.get('response'),unit:form.get('unit')||'',event_id:eventId});
    $('#answer-form').hidden=true;$('#feedback').innerHTML=`<div class="feedback"><strong>${Math.round(result.score*100)}% · Feedback</strong><p>${esc(result.feedback)}</p><p>Answer: ${esc(result.answer)}</p>${citations(result.citations)}<p>Mastery estimate: ${Math.round(result.mastery*100)}%</p></div><button id="next-question" class="primary">Continue →</button>`;$('#next-question').onclick=()=>busy($('#next-question'),nextQuestion);
  });};
}
async function showReport(){const r=await api(`/assessments/${state.assessment}/report`);$('#quiz').innerHTML=`<div class="eyebrow">SESSION ${esc(r.status)}</div><h2>Your next steps, made clearer.</h2><p>${r.answered} of ${r.count} questions answered</p>`+r.concepts.map(c=>`<article class="report-item"><h3>${esc(c.concept)}</h3><p>Accuracy ${Math.round(c.accuracy*100)}% · Mastery ${Math.round(c.mastery*100)}% · Change ${(c.delta*100).toFixed(1)} points</p>${Object.keys(c.misconceptions).map(m=>`<p class="misconception">Revisit: ${esc(m)}</p>`).join('')}${citations(c.revisit)}</article>`).join('');}
$('#intake-form').onsubmit=event=>{event.preventDefault();busy(event.submitter,async()=>{requireCourse();await post('/learner/intake',{course_id:state.course,goal:$('#goal').value,self_rating:Number($('#rating').value)});await loadDashboard();notice('Starting point saved. Take a diagnostic to add graded evidence.');});};
async function loadDashboard(){if(!state.course)return;const data=await api(`/courses/${state.course}/dashboard`);$('#mastery').innerHTML=data.concepts.length?data.concepts.map(c=>`<article class="mastery-card"><span class="percent">${Math.round(c.effective_mastery*100)}%</span><div class="eyebrow">${esc(c.topic)}</div><h3>${esc(c.name)}</h3><progress value="${c.effective_mastery}" max="1" aria-label="${esc(c.name)} mastery"></progress><p>${c.attempts} graded responses · ${esc(c.evidence)}</p>${Object.keys(c.misconceptions||{}).map(m=>`<p class="misconception">${esc(m)}</p>`).join('')}</article>`).join(''):'<p>Process course material to build your concept map.</p>';}
async function health(){const h=await api('/health');$('#model-state').textContent=h.models.reachable?'Model servers connected':'Model servers unavailable';$('#models').innerHTML=Object.entries(h.models.roles).map(([role,m])=>`<p>${esc(role)} · <code>${esc(m.model||'Not configured')}</code> · ${m.ready?'Ready':'Needs setup'}</p>`).join('');}
busy(null,async()=>{await loadCourses();await health();});
setInterval(()=>{if(!document.hidden)refresh().catch(()=>{});},5000);

$('#tutor-mode').onchange=()=>{$('#teachback-label').hidden=$('#tutor-mode').value!=='teach_back';};
