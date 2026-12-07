"""Natural per-key V2 pace, without clipboard or fixed high-speed bursts."""
def plan(text,rng,*,quick=False):
    pace=rng.uniform(.10,.15);steps=[]
    for char in text:
        after=max(.08,pace*rng.triangular(.55,1.55,.85))
        if char.isalpha() and rng.random()<.025:after+=rng.uniform(.18,.40)
        if char==' ':
            after+=rng.uniform(.08,.18);pace=rng.uniform(.10,.15)
        elif char in ',;:':after+=rng.uniform(.15,.30)
        elif char in '.!?':after+=rng.uniform(.30,.50)
        steps.append((rng.uniform(.025,.045),after))
    return rng.uniform(.20,.40),steps

def bind(mouse):
    mouse.reason_typing_plan=plan
    mouse.atomic_release_repeats=1
    mouse.atomic_release_interval=.008
    used=[0]
    neighbours={'e':'r','t':'r','a':'s','s':'a','n':'m','o':'i','r':'t','i':'o','h':'j','l':'k'}
    def correction(char,index,input_guard,paced_wait):
        if index==0:used[0]=0
        if index<5 or char not in neighbours or used[0]>=2 or mouse.rng.random()>=.018:return
        from human_mouse import u,Cancelled
        from v2_keyboard import press
        def guarded():
            input_guard()
            if any(u.GetAsyncKeyState(key)&0x8000 for key in (0x10,0x11,0x12)):
                raise Cancelled('纠错前检测到修饰键，保留现场。')
        guarded()
        press(ord(neighbours[char].upper()),bool(u.GetKeyState(0x14)&1),release_repeats=1,release_interval=.008)
        paced_wait(mouse.rng.uniform(.12,.28))
        guarded();press(8,release_repeats=1,release_interval=.008)
        paced_wait(mouse.rng.uniform(.08,.18));guarded()
        used[0]+=1
    mouse.reason_char_correction=correction
