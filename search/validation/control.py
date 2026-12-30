"""One detached local job; never rents, contacts, installs, or releases servers."""
import fcntl,hashlib,os,sys,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
LOG=ROOT/"run.log"; STATUS=ROOT/"status.txt"
def status(msg):
    p=ROOT/f".status-{os.getpid()}"
    p.write_text(time.strftime("%Y-%m-%d %H:%M:%S ")+msg+"\n")
    p.replace(STATUS); print(msg,flush=True)
def checked():
    for line in (ROOT/"SHA256SUMS.txt").read_text().splitlines():
        dig,rel=line.split("  ",1)
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=dig:raise RuntimeError("Package checksum mismatch: "+rel)
def work(mode,fd):
    try:
        status("RUN "+mode); checked()
        argv=[sys.executable,"-B","-u","p17f.py",mode]
        j=os.environ.get("JOBS")
        if j:argv+=["--jobs",j]
        subprocess.run(argv,check=True,pass_fds=(fd,))
        status("DONE "+mode+(" | 下载 download/P17F_raw.zip 及其 .sha256" if mode in ("search","repack") else ""))
        return 0
    except BaseException as e:
        traceback.print_exc();status("FAILED "+str(e)+"；保留 formal / analysis，查看 run.log");return 1
def main():
    if len(sys.argv)==4 and sys.argv[1]=="_job":return work(sys.argv[2],int(sys.argv[3]))
    mode=sys.argv[1] if len(sys.argv)>1 else "search"
    if mode=="run":mode="search"
    if mode not in ("status","check","gpu-check","bench","search","all","analyze","repack","selftest") or len(sys.argv)>2:
        print("bash start.sh [search|all|analyze|bench|gpu-check|check|selftest|repack|status|log]");return 2
    with open(".job.lock","a+b") as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);active=False
        except BlockingIOError:active=True
        if active or mode=="status":
            print("正在运行，未重复启动" if active else "当前没有后台任务")
            if STATUS.exists():print(STATUS.read_text().strip())
            if LOG.exists():print("\n".join(LOG.read_text(errors="replace").splitlines()[-8:]))
            return 0
        # Lightweight CPU checks are foreground; no ambiguous detached test result.
        if mode in ("check","selftest"):return work(mode,lock.fileno())
        with LOG.open("ab",buffering=0) as f:
            f.write(("\n--- "+time.strftime("%Y-%m-%d %H:%M:%S")+" "+mode+" ---\n").encode())
            proc=subprocess.Popen([sys.executable,"-B","-u","control.py","_job",mode,str(lock.fileno())],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            print(f"已启动 {mode} PID {proc.pid}。bash start.sh status / log")
            return 0
if __name__=="__main__":sys.exit(main())
