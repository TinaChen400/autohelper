const get = (id) => document.getElementById(id);
const status = (text) => { get('status').textContent = text; };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let current;
let busy = false;
let translationRun = 0;
let trialStopped = false;

async function activeTab() {
  const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
  if (!tab?.url || !/^https:\/\/multimango\.com\/tasks\/[^?#]*multimodal-agent-arena-review/.test(tab.url)) {
    throw Error('请在当前 Chrome 窗口打开 Multimodal Agent Arena 正式题目。');
  }
  return tab;
}

async function ask(tabId, message) {
  let result;
  try {
    result = await chrome.tabs.sendMessage(tabId, message, {frameId: 0});
  } catch {
    throw Error('无法连接任务页。刚安装扩展时，请先刷新任务网页。');
  }
  if (!result || result.error) throw Error(result?.error || '任务页没有返回结果。');
  return result;
}

function render(state) {
  const root = get('controls');
  root.replaceChildren();
  function group(title) {
    const field = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = title;
    field.append(legend);
    root.append(field);
    return field;
  }
  function add(parent, ids) {
    for (const control of state.controls.filter(({id}) => ids(id))) {
      const button = document.createElement('button');
      button.textContent = control.title;
      button.disabled = control.disabled;
      button.onclick = () => operate(() => click(state, control.id));
      parent.append(button);
    }
  }
  add(group('浏览作品'), (id) => /^(view[AB]|preview|files)$/.test(id));
  for (const {id, text} of state.rows) add(group(text), (key) => key.startsWith(id + '-'));
  add(group('整体选择'), (id) => id.startsWith('overall-'));
}

async function read() {
  const tab = await activeTab();
  const state = {...await ask(tab.id, {action: 'read'}), tabId: tab.id};
  if (current?.tabId !== tab.id || current.identity !== state.identity) {
    translationRun++;
    get('translation').textContent = '';
    get('original').open = true;
  }
  current = state;
  get('prompt').textContent = state.prompt;
  render(state);
  status(state.rows.length ? '已读取。评分按钮只执行你选择的选项。' : '已读取需求。请在网页展开右侧评分区，再重新读取。');
}

async function click(state, id) {
  const tab = await activeTab();
  if (tab.id !== state.tabId) throw Error('活动标签页已变化，请重新读取。');
  const message = {identity: state.identity, id};
  const point = await ask(tab.id, {...message, action: 'prepare'});
  await withInput(tab.id, async (send) => {
    await move(send, point);
    const checked = await ask(tab.id, {...message, action: 'check'});
    if ((await activeTab()).id !== tab.id || checked.x !== point.x || checked.y !== point.y) {
      throw Error('点击位置已变化，请重新读取。');
    }
    await mouseClick(send, point);
  });
  await read();
  status('已发送一次点击，请核对网页上的结果。');
}

async function withInput(tabId, perform) {
  if ((await activeTab()).id !== tabId) throw Error('活动标签页已变化，请重新读取。');
  const target = {tabId};
  await chrome.debugger.attach(target, '1.3');
  try {
    await perform((event, params) => chrome.debugger.sendCommand(target, 'Input.' + event, params));
  } finally {
    await chrome.debugger.detach(target).catch(() => {});
  }
}

async function move(send, point) {
  for (let offset = 18; offset >= 0; offset -= 3) {
    await send('dispatchMouseEvent', {type: 'mouseMoved',
      x: Math.max(0, point.x - offset), y: Math.max(0, point.y - offset / 2)});
    await pause(45);
  }
}

async function mouseClick(send, point) {
  await send('dispatchMouseEvent', {type: 'mousePressed', ...point, button: 'left', buttons: 1, clickCount: 1});
  await send('dispatchMouseEvent', {type: 'mouseReleased', ...point, button: 'left', clickCount: 1});
}

async function previewAction(state, gesture) {
  const {tabId, identity} = state;
  if ((await activeTab()).id !== tabId) throw Error('活动标签页已变化，请重新读取。');
  status('请在蓝框内指一下目标。Esc 取消。');
  const point = await ask(tabId, {action: 'pickPreview', identity});
  await withInput(tabId, async (send) => {
    await ask(tabId, {action: 'checkPreview', identity, point});
    // Stay at the selected coordinate so a nearby control is not hovered.
    await send('dispatchMouseEvent', {type: 'mouseMoved', ...point});
    if (gesture === 'click') await mouseClick(send, point);
    if (gesture === 'up' || gesture === 'down') {
      await send('dispatchMouseEvent', {type: 'mouseWheel', ...point, deltaX: 0,
        deltaY: gesture === 'up' ? -360 : 360});
    }
  });
  status('已向作品发送一次操作。');
}

const keys = {
  Escape: ['Escape', 27], Enter: ['Enter', 13], ' ': ['Space', 32],
  ArrowLeft: ['ArrowLeft', 37], ArrowUp: ['ArrowUp', 38],
  ArrowRight: ['ArrowRight', 39], ArrowDown: ['ArrowDown', 40], Tab: ['Tab', 9],
  w: ['KeyW', 87], a: ['KeyA', 65], s: ['KeyS', 83], d: ['KeyD', 68]
};

async function previewKey(state, key) {
  const {tabId, identity} = state;
  await withInput(tabId, async (send) => {
    await ask(tabId, {action: 'checkPreview', identity, key});
    await sendKey(send, key);
  });
  status('已向作品发送按键。');
}

async function sendKey(send, key) {
  const [code, windowsVirtualKeyCode] = keys[key];
  const event = {key, code, windowsVirtualKeyCode};
  const text = /^[wasd ]$/.test(key) ? key : key === 'Enter' ? '\r' : '';
  await send('dispatchKeyEvent', {type: text ? 'keyDown' : 'rawKeyDown', ...event, ...(text ? {text} : {})});
  try {
    await pause(100);
  } finally {
    await send('dispatchKeyEvent', {type: 'keyUp', ...event});
  }
}

async function trial(state) {
  const {tabId, identity} = state;
  trialStopped = false;
  get('stop').disabled = false;
  async function target(kind) {
    if (trialStopped) throw Error('试用已停止。');
    if ((await activeTab()).id !== tabId) throw Error('活动标签页已变化，试用已停止。');
    const point = await ask(tabId, {action: 'trial', identity, kind});
    if (trialStopped) throw Error('试用已停止。');
    return point;
  }
  try {
    status('正在识别 Play / Start…');
    await withInput(tabId, async (send) => {
      await mouseClick(send, await target('start'));
      await pause(950);
      for (const key of ['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown']) {
        status('正在试按方向键…');
        await target('focus');
        await sendKey(send, key);
        await pause(300);
      }
      for (const deltaY of [340, -340]) {
        status('正在试用滚轮…');
        const point = await target('wheel');
        await send('dispatchMouseEvent', {type: 'mouseWheel', ...point, deltaX: 0, deltaY});
        await pause(500);
      }
      const exit = await target('exit');
      if (exit.missing) {
        await target('focus');
        await sendKey(send, 'Escape');
        status('已试按方向键和滚轮，并发送 Esc。请查看作品是否退出。');
      } else {
        await mouseClick(send, exit);
        status('已试按方向键和滚轮，并点击退出或返回菜单。');
      }
    });
  } finally {
    get('stop').disabled = true;
  }
}

async function operate(work) {
  if (busy) return;
  busy = true;
  get('refresh').disabled = true;
  get('translate').disabled = true;
  get('pick').disabled = true;
  get('press').disabled = true;
  get('trial').disabled = true;
  try {
    await work();
  } catch (error) {
    status(error.message);
  } finally {
    busy = false;
    get('refresh').disabled = false;
    get('translate').disabled = !current;
    get('pick').disabled = !current;
    get('press').disabled = !current;
    get('trial').disabled = !current;
  }
}

async function translate() {
  if (!current || busy) return;
  const state = current;
  const run = ++translationRun;
  const output = get('translation');
  const options = {sourceLanguage: 'en', targetLanguage: 'zh'};
  output.textContent = '正在准备 Chrome 本地翻译…';
  let translator;
  try {
    if (!('Translator' in self) || await Translator.availability(options) === 'unavailable') {
      throw Error('此浏览器暂不支持本地英译中。');
    }
    translator = await Translator.create({
      ...options,
      monitor(monitor) {
        monitor.addEventListener('downloadprogress', ({loaded}) => {
          if (run === translationRun) output.textContent = '正在准备本地翻译语言包 ' + Math.round(loaded * 100) + '%';
        });
      }
    });
    const translated = await translator.translate(state.prompt);
    if (run === translationRun) {
      output.textContent = translated;
      get('original').open = false;
    }
  } catch (error) {
    if (run === translationRun) output.textContent = '翻译未完成。' + error.message;
  } finally {
    translator?.destroy();
  }
}

get('refresh').onclick = () => operate(read);
get('translate').onclick = translate;
get('pick').onclick = () => {
  if (current) operate(() => previewAction(current, get('gesture').value));
};
get('press').onclick = () => {
  if (current) operate(() => previewKey(current, get('key').value));
};
get('trial').onclick = () => {
  if (current) operate(() => trial(current));
};
get('stop').onclick = () => { trialStopped = true; };
document.addEventListener('keydown', (event) => {
  if (!current || busy || event.repeat || !event.altKey || event.ctrlKey || event.metaKey) return;
  if (!['KeyA', 'KeyB'].includes(event.code)) return;
  event.preventDefault();
  const state = current;
  operate(() => click(state, 'view' + event.code.slice(-1)));
});
