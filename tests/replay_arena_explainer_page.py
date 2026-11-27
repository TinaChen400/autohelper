"""Run the production visual pager against a local HTML page in headless Edge."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arena_native import new_arena_detector
from arena_review import walk_explainer_pages
from arena_text import explainer_pager


BRIDGE = r"""
const readline = require('node:readline');
const socket = new WebSocket(process.argv[1]);
const input = readline.createInterface({input: process.stdin});
socket.addEventListener('open', () => {
  console.log('ready');
  input.on('line', line => socket.send(line));
});
socket.addEventListener('message', event => {
  const reply = JSON.parse(event.data);
  if (reply.id) console.log(JSON.stringify(reply));
});
input.on('close', () => socket.close());
"""


def run(browser, fixture, output):
    endpoint = Path(browser) / 'DevToolsActivePort'
    for _ in range(100):
        if endpoint.exists():
            break
        time.sleep(.1)
    port = endpoint.read_text().splitlines()[0]
    with urlopen(f'http://127.0.0.1:{port}/json/list', timeout=4) as response:
        tab = next(item for item in json.load(response) if item['type'] == 'page')
    bridge = subprocess.Popen(['node', '-e', BRIDGE, tab['webSocketDebuggerUrl']],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8')
    try:
        if bridge.stdout.readline().strip() != 'ready':
            raise RuntimeError('Local browser connection failed.')
        request_id = 0

        def cdp(method, **params):
            nonlocal request_id
            request_id += 1
            bridge.stdin.write(json.dumps({'id':request_id,'method':method,'params':params})+'\n')
            bridge.stdin.flush()
            reply = json.loads(bridge.stdout.readline())
            if reply.get('id') != request_id or 'error' in reply:
                raise RuntimeError(reply)
            return reply['result']

        cdp('Emulation.setDeviceMetricsOverride', width=1280, height=720, deviceScaleFactor=1, mobile=False)
        detector = new_arena_detector()
        report = {'source':'local synthetic HTML fixture', 'scenarios':{}}
        for scenario in ('normal','stall'):
            cdp('Page.navigate',url=fixture.as_uri()+('?stall' if scenario=='stall' else ''))
            time.sleep(.7)
            reads=[]
            confirmed=[]

            def read():
                raw=base64.b64decode(cdp('Page.captureScreenshot',format='png')['data'])
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                page,buttons=explainer_pager(detector,image,(190,115,1110,655))
                filename=f'{scenario}_{len(reads):02d}.png'
                (output/filename).write_bytes(raw)
                reads.append({'screenshot':filename,'page':page,'controls':sorted(buttons)})
                return page,buttons

            def press(box,verify):
                x,y,w,h=box
                location={'x':x+w/2,'y':y+h/2}
                cdp('Input.dispatchMouseEvent',type='mouseMoved',**location)
                verify()
                for action in ('mousePressed','mouseReleased'):
                    cdp('Input.dispatchMouseEvent',type=action,button='left',clickCount=1,**location)
                time.sleep(.2)

            page,buttons=read()
            assert page==(5,5),reads
            failure=walk_explainer_pages(page,buttons,(4,5),read,press,
                                          lambda label,page:confirmed.append({'control':label,'page':page}))
            clicks=cdp('Runtime.evaluate',expression='window.fixtureClicks',returnByValue=True)['result']['value']
            result={'reads':reads,'verified_transitions':confirmed,'actual_button_events':clicks,'stop_reason':failure}
            report['scenarios'][scenario]=result
            if scenario=='normal':
                assert failure is None and [item['page'] for item in confirmed]==[(4,5),(5,5)],result
                assert clicks==['Previous','Next'],result
            else:
                assert not confirmed and clicks==['Previous'] and '实际页码 5/5' in (failure or ''),result
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report['scenarios'],ensure_ascii=False,indent=2))
    finally:
        bridge.terminate()
        bridge.wait(timeout=5)


if __name__=='__main__':
    fixture=ROOT/'tests'/'fixtures'/'arena_explainer_pager.html'
    output=ROOT/'artifacts'/'arena_offline_real_20261110'/'local_pager_fixture'
    output.mkdir(parents=True,exist_ok=True)
    edge=Path(os.environ['ProgramFiles(x86)'])/'Microsoft'/'Edge'/'Application'/'msedge.exe'
    with TemporaryDirectory(prefix='autohelper_pager_test_') as profile:
        process=subprocess.Popen([str(edge),'--headless=new','--no-first-run','--disable-background-networking',
                                  '--no-proxy-server','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost',
                                  '--remote-debugging-port=0',f'--user-data-dir={profile}','about:blank'],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            run(profile,fixture,output)
        finally:
            process.terminate()
            process.wait(timeout=10)
