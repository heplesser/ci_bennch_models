
import nest
import json
import time


n_threads = {threads_per_task}

n_pop = 20
pop_size = 1000
n_cluster = {num_clusters}

p_conn = 0.1
num_conns = int(p_conn * pop_size**2)
num_conns_per_cluster = num_conns // n_cluster**2

w_intra = 100
w_cross = 3

nest.local_num_threads = n_threads

pops = [nest.Create('parrot_neuron', n=pop_size) for _ in range(n_pop)]

t_start = time.time()
for s in pops:
    for t in pops:
        nest.Connect(s, t, 
                     {'rule': 'clustered_fixed_total_number', 'N': num_conns, 'num_clusters': n_cluster},
                     nest.CollocatedSynapses({'weight': nest.random.lognormal(w_intra, 2)}, 
                                             {'weight': nest.random.lognormal(w_cross, 1)}))
t_run = time.time() - t_stop

res = {"Duration": t_run,
       "N_conn": nest.num_connections,
       "N_conn_expected": n_pop**2 * num_conns}
with open("results.log", "w") as f:
    for k, v in res.items():
        f.write(f"{k} {v}\n")

