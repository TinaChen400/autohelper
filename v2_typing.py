"""Natural per-key V2 pace, without clipboard or fixed high-speed bursts."""
def plan(text,rng,*,quick=False):
    pace=rng.uniform(.10,.15);steps=[]
    for char in text:
        after=pace*rng.uniform(.8,1.2)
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
