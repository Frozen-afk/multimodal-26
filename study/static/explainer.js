'use strict';

const $ = selector => document.querySelector(selector);
const synth = 'speechSynthesis' in window ? window.speechSynthesis : null;
let script = null;
let voices = [];
let lineIndex = 0;
let playbackId = 0;
let playing = false;
let paused = false;

function setStatus(message, error=false) {
  $('#pip-status').textContent = message;
  $('#pip-notice').textContent = error ? message : '';
  $('#pip-notice').hidden = !error;
}

function updatePlayButton() {
  $('#pip-play').disabled = !script || !voices.length;
  $('#pip-restart').disabled = !script || !voices.length;
  $('#pip-play').textContent = playing ? (paused ? '▶ Resume' : 'Ⅱ Pause') :
    (lineIndex >= (script?.lines.length || 0) ? '▶ Play again' : '▶ Play with voice');
}

function loadVoices() {
  const previous = $('#pip-voice').value;
  voices = synth ? synth.getVoices().filter(voice => voice.localService !== false) : [];
  const picker = $('#pip-voice');
  picker.replaceChildren();
  if(!voices.length) {
    picker.add(new Option('No local device voice available', ''));
    picker.disabled = true;
    if(script) setStatus('No local device voice is available in this browser. The caption script remains below.', true);
  } else {
    voices.sort((a,b) => a.name.localeCompare(b.name));
    for(const voice of voices) picker.add(new Option(`${voice.name} (${voice.lang})`, voice.voiceURI));
    if(voices.some(voice => voice.voiceURI === previous)) picker.value = previous;
    picker.disabled = false;
    if(script && !playing) setStatus('Ready to play with voice and captions.');
  }
  updatePlayButton();
}

function stopPlayback(reset=false) {
  playbackId++;
  if(synth) synth.cancel();
  playing = false;
  paused = false;
  $('#pip-screen').classList.remove('is-speaking');
  if(reset) {
    lineIndex = 0;
    $('#pip-progress').value = 0;
  }
  updatePlayButton();
}

function showLine(index) {
  $('#pip-caption').textContent = script.lines[index];
  $('#pip-count').textContent = `${String(index+1).padStart(2,'0')} / ${String(script.lines.length).padStart(2,'0')}`;
  $('#pip-progress').value = index / script.lines.length;
  for(const [position, item] of [...$('#pip-lines').children].entries()) item.classList.toggle('active', position === index);
}

function speakLine(index, run) {
  if(run !== playbackId || !script) return;
  if(index >= script.lines.length) {
    playing = false;
    paused = false;
    lineIndex = script.lines.length;
    $('#pip-progress').value = 1;
    $('#pip-screen').classList.remove('is-speaking');
    setStatus('Explanation complete. Play again or paste another text.');
    updatePlayButton();
    return;
  }
  lineIndex = index;
  showLine(index);
  const selected = voices.find(voice => voice.voiceURI === $('#pip-voice').value);
  if(!selected) {
    stopPlayback();
    setStatus('Choose a local device voice to play the explanation.', true);
    return;
  }
  const utterance = new SpeechSynthesisUtterance(script.lines[index]);
  utterance.voice = selected;
  utterance.rate = 0.95;
  utterance.onstart = () => {
    if(run !== playbackId) return;
    $('#pip-screen').classList.add('is-speaking');
    setStatus(`Pip is explaining caption ${index+1} of ${script.lines.length}.`);
  };
  utterance.onend = () => {
    if(run === playbackId) speakLine(index+1, run);
  };
  utterance.onerror = event => {
    if(run !== playbackId) return;
    stopPlayback();
    setStatus(`Voice playback stopped (${event.error || 'device voice error'}). Captions remain available.`, true);
  };
  synth.speak(utterance);
}

$('#pip-form').addEventListener('submit', async event => {
  event.preventDefault();
  stopPlayback(true);
  script = null;
  $('#pip-script').hidden = true;
  $('#pip-lines').replaceChildren();
  $('#pip-title').textContent = 'Pip is thinking…';
  $('#pip-count').textContent = '00 / 00';
  $('#pip-caption').textContent = 'Creating a short explanation…';
  updatePlayButton();
  const button = event.submitter || $('#pip-form button[type="submit"]');
  button.disabled = true;
  setStatus('Creating a short explanation with the local model…');
  try {
    const response = await fetch('/api/explainer/script', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: $('#pip-text').value.trim()}),
    });
    const result = await response.json();
    if(!response.ok) throw new Error(result.detail || 'Could not create the explanation.');
    script = result;
    lineIndex = 0;
    $('#pip-title').textContent = script.title;
    $('#pip-count').textContent = `00 / ${String(script.lines.length).padStart(2,'0')}`;
    $('#pip-caption').textContent = 'Your explanation is ready. Press play to hear Pip.';
    $('#pip-progress').value = 0;
    $('#pip-lines').replaceChildren(...script.lines.map(line => {
      const item = document.createElement('li');
      item.textContent = line;
      return item;
    }));
    $('#pip-script').hidden = false;
    if(voices.length) setStatus('Ready to play with voice and captions.');
    else setStatus('Script ready. This browser has no local device voice; captions are below.', true);
    updatePlayButton();
  } catch(error) {
    $('#pip-title').textContent = 'Pip is ready';
    $('#pip-caption').textContent = 'Could not create an explanation. Edit the text and try again.';
    setStatus(error.message, true);
  } finally {
    button.disabled = false;
  }
});

$('#pip-play').addEventListener('click', () => {
  if(!script || !voices.length) return;
  if(playing) {
    if(paused) {
      synth.resume();
      paused = false;
      $('#pip-screen').classList.add('is-speaking');
      setStatus(`Continuing caption ${lineIndex+1} of ${script.lines.length}.`);
    } else {
      synth.pause();
      paused = true;
      $('#pip-screen').classList.remove('is-speaking');
      setStatus('Paused. Press resume to continue.');
    }
  } else {
    if(lineIndex >= script.lines.length) lineIndex = 0;
    playing = true;
    paused = false;
    speakLine(lineIndex, ++playbackId);
  }
  updatePlayButton();
});

$('#pip-restart').addEventListener('click', () => {
  if(!script || !voices.length) return;
  stopPlayback(true);
  playing = true;
  speakLine(0, ++playbackId);
  updatePlayButton();
});

$('#pip-voice').addEventListener('change', () => {
  if(playing) {
    stopPlayback();
    setStatus('Voice changed. Press play to continue from this caption.');
  }
});

if(synth) {
  synth.onvoiceschanged = loadVoices;
  loadVoices();
} else {
  loadVoices();
  setStatus('This browser does not support device voice playback. The caption script will still be shown.', true);
}
window.addEventListener('pagehide', () => {if(synth) synth.cancel();});
