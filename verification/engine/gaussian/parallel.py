"""Linux process parallelism with outward dyadic interval transport.

Workers inherit read-only polynomial data after fork. Only final Arb balls
cross a pipe; dyadic midpoint/radius reconstruction encloses the originals.
FLINT's own thread pool must be disabled before using this helper.
"""
import multiprocessing
import traceback
import ctypes
import gc
from flint import arb,ctx


def pack_ball(value):
    assert value.is_finite()
    m,e=value.mid().man_exp()
    r,s=value.rad().man_exp()
    return int(m),int(e),int(r),int(s)


def unpack_ball(value):
    m,e,r,s=value
    # Arb rounds the midpoint and radius outwards if necessary, including
    # when the receiver is using a lower precision than the sender.
    return arb((m,e),(r,s))


def trim_memory():
    """Release unused allocator pages before Linux copy-on-write forks."""
    gc.collect()
    library=ctypes.CDLL(None)
    try:
        trim=library.malloc_trim
    except AttributeError:
        return
    trim.argtypes=[ctypes.c_size_t]
    trim.restype=ctypes.c_int
    trim(0)


def fork_map(function,arguments):
    assert ctx.threads==1
    trim_memory()
    collection_enabled=gc.isenabled()
    # Children create only temporary acyclic numerical data. Avoid touching
    # inherited GC headers while the shared read-only data are in use.
    gc.disable()
    context=multiprocessing.get_context('fork')
    processes=[]
    receivers=[]
    def work(sender,argument):
        try:
            values=function(argument)
            sender.send((True,[pack_ball(x) for x in values]))
        except BaseException:
            sender.send((False,traceback.format_exc()))
        finally:
            sender.close()
    try:
        for argument in arguments:
            receiver,sender=context.Pipe(duplex=False)
            process=context.Process(target=work,args=(sender,argument))
            process.start()
            sender.close()
            receivers.append(receiver)
            processes.append(process)
        results=[]
        for receiver in receivers:
            ok,payload=receiver.recv()
            receiver.close()
            if not ok:
                raise ArithmeticError(payload)
            results.append([unpack_ball(x) for x in payload])
        for process in processes:
            process.join()
            assert process.exitcode==0
        return results
    finally:
        for receiver in receivers:
            receiver.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
        if collection_enabled:
            gc.enable()


def ranges_by_count(groups,workers):
    boundaries=[0]
    cumulative=0
    total=sum(g.count for g in groups)
    for index,group in enumerate(groups):
        cumulative+=group.count
        if len(boundaries)<workers and cumulative>=total*len(boundaries)/workers:
            boundaries.append(index+1)
    if boundaries[-1]!=len(groups):
        boundaries.append(len(groups))
    return [range(a,b) for a,b in zip(boundaries,boundaries[1:]) if a<b]
