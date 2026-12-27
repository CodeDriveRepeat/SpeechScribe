const example = {
  metadata: { example: true, language: 'en' },
  segments: [
    { start: 0, end: 6, speaker_id: 'speaker_a', text: "Every recording has a story. Let's make it easier to find." },
    { start: 6, end: 12, speaker_id: 'speaker_b', text: 'And easier to share, one word at a time.' }
  ]
};
const formats = {
  text: "Every recording has a story.\nLet's make it easier to find.\n\nAnd easier to share, one word at a time.",
  srt: "1\n00:00:00,000 --> 00:00:06,000\nEvery recording has a story.\nLet's make it easier to find.\n\n2\n00:00:06,000 --> 00:00:12,000\nAnd easier to share, one word at a time.",
  json: JSON.stringify(example, null, 2)
};
const tabs = [...document.querySelectorAll('[role=tab]')];
function selectTab(tab) {
  tabs.forEach(button => {
    const selected = button === tab;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  document.getElementById('example').textContent = formats[tab.dataset.format];
  document.getElementById('example').setAttribute('aria-labelledby', tab.id);
  document.getElementById('example-extension').textContent = 'transcript.' + (tab.dataset.format === 'text' ? 'txt' : tab.dataset.format);
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', event => {
    let next;
    if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
    if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = tabs.length - 1;
    if (next === undefined) return;
    event.preventDefault();
    tabs[next].focus();
    selectTab(tabs[next]);
  });
});
document.getElementById('copy').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById('commands').textContent);
    document.getElementById('copy-status').textContent = 'Setup commands copied.';
  } catch {
    document.getElementById('copy-status').textContent = 'Select and copy the commands above.';
  }
});
document.getElementById('download').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([formats.json], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'speechscribe-example.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
