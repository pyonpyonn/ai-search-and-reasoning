from pathlib import Path
import sys,os
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,os.getcwd())
from search_lab import *
import networkx as nx
from itertools import combinations
rows=list(csv.DictReader(open('results/mazes.csv')))
assert len(rows)==400
for seed in range(100):
    g=generate(seed)
    net=nx.grid_2d_graph(10,12)
    net.remove_nodes_from([tuple(ij) for ij in np.argwhere(g==1)])
    l=nx.shortest_path_length(net,S,G)
    for m in METHODS:
        r,=[x for x in rows if x['seed']==str(seed) and x['method']==m]
        path,seen=search(g,S,G,m)
        assert int(r['optimum'])==l and int(r['steps'])==len(path)-1
        assert int(r['expanded'])==len(seen)
        assert nx.is_simple_path(net,path) and path[0]==S and path[-1]==G
        if m!='DFS':assert len(path)-1==l
print('NetworkX verified each of the 400 paths and reference distances')
Gx=nx.Graph(edges)
assert nx.check_planarity(Gx)[0] and len(Gx)==13 and len(edges)==25
print('Largest cliques', [c for c in nx.find_cliques(Gx) if len(c)>=4])
assert max(map(len,nx.find_cliques(Gx)))==4
for r in csv.DictReader(open('results/assignments.csv')):
    assert all(r[a]!=r[b] for a,b in Gx.edges)
for i in range(100,1100):
    g=generate(i)
    d=oracle(g,S)[G]
    for method in METHODS:
        p,z=search(g,S,G,method)
        check(g,S,G,method,p,z,d)
print('1000 additional seeds passed, excluded from reported results')


