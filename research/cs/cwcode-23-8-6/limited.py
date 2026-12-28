import resource,sys,subprocess
resource.setrlimit(resource.RLIMIT_CPU,(60,65))
resource.setrlimit(resource.RLIMIT_AS,(512<<20,768<<20))
subprocess.run(['./'+sys.argv[1]],check=True,timeout=125)
print("Peak resident KiB",resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
