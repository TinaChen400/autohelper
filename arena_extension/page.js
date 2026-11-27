const interactive = 'button, [role=button], [role=tab], a[href], summary';
const clean = (value) => (value || '').replace(/\s+/g, ' ').trim();
const label = (node) => clean(node.getAttribute('aria-label') || node.innerText);
const visible = (node) => node.getClientRects().length && getComputedStyle(node).visibility === 'visible';
const buttons = (root = document) => [...root.querySelectorAll(interactive)].filter(visible);

function heading(name) {
  return [...document.querySelectorAll('body *')].find((node) =>
    node.childElementCount === 0 && visible(node) && clean(node.textContent) === name);
}

function requestText() {
  const title = heading('User request');
  if (!title) throw Error('找不到左侧 User request。');
  for (let section = title.parentElement; section && section !== document.body; section = section.parentElement) {
    const text = section.innerText?.trim() || '';
    if (text.includes('Overall quality') || text.includes('Evaluation criteria') ||
        section.querySelector('iframe')) break;
    const body = text.replace(/^User request\s*/, '').split(/\n\s*Input files\b/i)[0].trim();
    if (body.length >= 35) return body;
  }
  throw Error('找不到需求正文。');
}

function collect() {
  if (!heading('Multimodal Agent Arena')) throw Error('当前页面不是正式的 A/B 评审。');
  const prompt = requestText();
  const all = buttons();
  const match = (pattern, pool = all) => pool.filter((node) => pattern.test(label(node)));
  const controls = {};
  const add = (id, nodes, title) => {
    if (nodes.length === 1) controls[id] = {node: nodes[0], title};
  };
  const ratingTitle = heading('Overall quality');
  let overall;
  for (let node = ratingTitle?.parentElement; node && node !== document.body; node = node.parentElement) {
    const group = buttons(node);
    if (match(/^Tie$/i, group).length === 1) { overall = node; break; }
  }
  const navigation = all.filter((node) => !overall?.contains(node));
  for (const side of ['A', 'B']) {
    add('view' + side, match(new RegExp('^Response ' + side + '(?:$|[ :·•])', 'i'), navigation), '查看作品 ' + side);
  }
  add('preview', match(/^Preview$/i, navigation), '打开预览');
  add('files', match(/^Files$/i, navigation), '查看文件');
  if (overall) {
    for (const name of ['Response A', 'Tie', 'Response B']) {
      add('overall-' + name, match(new RegExp('^' + name + '$', 'i'), buttons(overall)), name === 'Tie' ? '整体平局' : '整体选 ' + name.slice(-1));
    }
  }

  const rows = [];
  for (const first of match(/^Good$/i)) {
    for (let row = first.parentElement; row && row !== document.body; row = row.parentElement) {
      const choices = match(/^(Good|Bad)$/i, buttons(row));
      if (choices.length > 4) break;
      if (choices.length !== 4) continue;
      if (choices[0] !== first || choices.map(label).join(' ').toLowerCase() !== 'good bad good bad') break;
      const text = row.innerText.split(/\n\s*Response A\b/i)[0].trim();
      if (!text || !/Response A[\s\S]*Response B/i.test(row.innerText)) continue;
      const id = 'criterion-' + rows.length;
      rows.push({id, text});
      ['A 好', 'A 差', 'B 好', 'B 差'].forEach((title, index) => add(id + '-' + index, [choices[index]], title));
      break;
    }
  }
  const sample = clean(document.body.innerText).match(/\bSample\s+\d+\s+of\s+\d+/i)?.[0] || '';
  const identity = JSON.stringify([location.href, sample, prompt, rows.map(({text}) => text)]);
  return {identity, prompt, rows, controls};
}

let prepared;
let cancelPick;
let lastPick;
let trialFrame;
let trialDocument;

function previewFrame() {
  const candidates = [...document.querySelectorAll('iframe')].filter((frame) => {
    const rect = frame.getBoundingClientRect();
    return visible(frame) && rect.width >= 120 && rect.height >= 100;
  });
  if (candidates.length !== 1) throw Error('请打开作品预览。当前无法唯一识别预览区域。');
  return candidates[0];
}

function checkPreviewPoint(point) {
  if (!point || document.elementFromPoint(point.x, point.y) !== previewFrame()) {
    throw Error('目标已离开作品预览，或预览被遮挡。');
  }
}

function trialTarget(kind) {
  const frame = previewFrame();
  const doc = frame.contentDocument;
  if (!doc?.body) throw Error('当前作品的按钮无法从网页读取，可用“在网页上指位置”。');
  if (kind === 'start') {
    trialFrame = frame;
    trialDocument = doc;
  } else if (frame !== trialFrame || doc !== trialDocument) {
    throw Error('作品已换页，试用已停止。');
  }
  const rect = frame.getBoundingClientRect();
  if (kind === 'focus' || kind === 'wheel') {
    if (doc.activeElement?.matches('input, textarea, select, [contenteditable]:not([contenteditable=false])')) {
      throw Error('作品焦点在输入控件上，试用已停止。');
    }
    if (document.activeElement !== frame) throw Error('作品未获得焦点，试用已停止。');
    const point = {x: Math.round(rect.left + rect.width / 2), y: Math.round(rect.top + rect.height / 2)};
    checkPreviewPoint(point);
    return point;
  }
  const pattern = kind === 'start'
    ? /^(?:[▶▷►]\s*)?(?:play(?: now| game)?|start(?: game)?|开始(?:游戏)?|开始游玩)$/i
    : /^(?:exit(?: game)?|quit(?: game)?|back to (?:main )?menu|return to (?:main )?menu|退出(?:游戏)?|返回(?:主)?菜单)$/i;
  const targets = [...doc.querySelectorAll('button, [role=button], input[type=button]')].flatMap((node) => {
    if (node.closest(':disabled, [aria-disabled=true], [inert]') ||
        (node.form && node.type === 'submit') ||
        !pattern.test(clean(node.getAttribute('aria-label') || node.innerText || node.value))) return [];
    const box = node.getBoundingClientRect();
    const x = Math.round(box.left + box.width / 2);
    const y = Math.round(box.top + box.height / 2);
    if (!box.width || !box.height || !node.contains(doc.elementFromPoint(x, y))) return [];
    const point = {x: Math.round(rect.left + frame.clientLeft + x), y: Math.round(rect.top + frame.clientTop + y)};
    return document.elementFromPoint(point.x, point.y) === frame ? [point] : [];
  });
  if (targets.length > 1 || (!targets.length && kind === 'start')) {
    throw Error(kind === 'start' ? '找不到唯一可点击的 Play / Start。可用“在网页上指位置”。' : '找到多个退出按钮，请手动选择。');
  }
  return targets[0] || {missing: true};
}

function pickPreviewPoint(identity) {
  const frame = previewFrame();
  const source = frame.getAttribute('src');
  const rect = frame.getBoundingClientRect();
  cancelPick?.();
  return new Promise((resolve, reject) => {
    const overlay = document.createElement('div');
    overlay.style.cssText = 'position:fixed;inset:0;z-index:2147483647;cursor:crosshair;background:#1112';
    const border = document.createElement('div');
    border.style.cssText = 'position:absolute;pointer-events:none;outline:3px solid #167bd2';
    Object.assign(border.style, {
      left: rect.left + 'px', top: rect.top + 'px', width: rect.width + 'px', height: rect.height + 'px'
    });
    overlay.append(border);
    function finish(error, point) {
      clearTimeout(timer);
      overlay.remove();
      document.removeEventListener('keydown', escape, true);
      window.removeEventListener('resize', cancel);
      cancelPick = undefined;
      if (error) reject(Error(error));
      else resolve(point);
    }
    const cancel = () => finish('已取消定位。');
    const escape = (event) => {
      if (event.key !== 'Escape') return;
      event.stopImmediatePropagation();
      event.preventDefault();
      cancel();
    };
    const timer = setTimeout(cancel, 30000);
    cancelPick = cancel;
    document.addEventListener('keydown', escape, true);
    window.addEventListener('resize', cancel, {once: true});
    overlay.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopImmediatePropagation();
      const point = {x: event.clientX, y: event.clientY};
      overlay.style.pointerEvents = 'none';
      try {
        if (collect().identity !== identity || previewFrame() !== frame ||
            frame.getAttribute('src') !== source) throw Error('作品或题目已变化。');
        checkPreviewPoint(point);
        lastPick = {frame, source, point, identity};
        finish(null, point);
      } catch (error) {
        finish(error.message);
      }
    }, {once: true});
    document.body.append(overlay);
  });
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  (async () => {
    const state = collect();
    if (message.action === 'read') {
      const {identity, prompt, rows, controls} = state;
      return {identity, prompt, rows, controls: Object.entries(controls).map(([id, {node, title}]) =>
        ({id, title, disabled: node.matches(':disabled, [aria-disabled=true]')}))};
    }
    if (state.identity !== message.identity || document.visibilityState !== 'visible') {
      throw Error('题目或标签页已变化，请重新读取。');
    }
    if (message.action === 'pickPreview') return pickPreviewPoint(state.identity);
    if (message.action === 'trial' && ['start', 'focus', 'wheel', 'exit'].includes(message.kind)) {
      return trialTarget(message.kind);
    }
    if (message.action === 'checkPreview') {
      if (message.key) {
        if (document.activeElement !== previewFrame()) throw Error('请先点击预览，让作品取得键盘焦点。');
        return {focused: true};
      }
      const point = lastPick?.point;
      if (lastPick?.identity !== state.identity || lastPick.frame !== previewFrame() ||
          lastPick.frame.getAttribute('src') !== lastPick.source ||
          point.x !== message.point.x || point.y !== message.point.y) throw Error('请重新在预览里指位置。');
      checkPreviewPoint(point);
      lastPick = undefined;
      return point;
    }
    const node = state.controls[message.id]?.node;
    if (!node || node.closest('[inert], :disabled, [aria-disabled=true]')) throw Error('未定位到可用的唯一控件。');
    if (message.action === 'prepare') {
      prepared = node;
      node.scrollIntoView({behavior: 'smooth', block: 'nearest', inline: 'nearest'});
      await new Promise((resolve) => setTimeout(resolve, 450));
    } else if (message.action !== 'check' || node !== prepared) {
      throw Error('页面控件已变化，请重新读取。');
    }
    const box = node.getBoundingClientRect();
    const x = Math.round(box.left + box.width / 2);
    const y = Math.round(box.top + box.height / 2);
    if (!node.contains(document.elementFromPoint(x, y))) throw Error('控件被遮挡，请检查网页。');
    return {x, y};
  })().then(reply, (error) => reply({error: error.message}));
  return true;
});
