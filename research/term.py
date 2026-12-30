import os, signal, sys, time, subprocess
from pathlib import Path
sensor=next(d/'temp1_input' for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').read_text().strip()=='k10temp')
def temp():return int(sensor.read_text())/1e3
while temp()>60:time.sleep(1)
paused=False
count=0
peak=temp()
wait=0
log=open('pause.log','a')
child=subprocess.Popen(sys.argv[1:],start_new_session=True)
try:
 while child.poll() is None:
    t=temp();peak=max(peak,t)
    if not paused and t>=76:
        os.killpg(child.pid,signal.SIGSTOP);paused=True;start=time.monotonic();count+=1
        print('pause',start,t,file=log,flush=True)
    if paused and t<=58:
        os.killpg(child.pid,signal.SIGCONT);paused=False;wait+=time.monotonic()-start
    if t>=88 or (paused and time.monotonic()-start>120): raise RuntimeError('temperatura')
    time.sleep(.12)
finally:
 if child.poll() is None:
    os.killpg(child.pid,signal.SIGKILL);child.wait()
 print('pico',peak,'pausas',count,'s',round(wait,2),file=sys.stderr)
sys.exit(child.returncode)
