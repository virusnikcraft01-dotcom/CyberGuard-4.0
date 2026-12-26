import psutil

def snapshot():
    data = []
    for proc in psutil.process_iter():
        try:
            with proc.oneshot():
                data.append((proc.pid, proc.ppid(), round(proc.memory_info().rss / 1048576,1), proc.num_threads()))
        except (psutil.Error, OSError):
            continue
    return sorted(data, key=lambda x:x[2], reverse=True)
