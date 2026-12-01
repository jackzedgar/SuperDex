import os, sys, torch, torch.distributed as dist, torch.multiprocessing as mp
def run(rank, gpus, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank]); torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=rank, world_size=len(gpus))
    x = torch.full((1 << 20,), float(rank), device="cuda")
    dist.broadcast(x, 0); dist.all_reduce(x); torch.cuda.synchronize()
    if rank == 0: print("OK", gpus, float(x[0]), flush=True)
    dist.destroy_process_group()
if __name__ == "__main__":
    gpus = [int(g) for g in sys.argv[1].split(",")]
    mp.spawn(run, args=(gpus, int(sys.argv[2])), nprocs=len(gpus))
