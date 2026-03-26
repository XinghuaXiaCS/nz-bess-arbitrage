
import numpy as np, torch, random, os
from collections import deque

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class ReplayBuffer:
    def __init__(self, capacity:int):
        self.capacity = capacity
        self.buf = deque(maxlen=capacity)
    def push(self, s,a,r,sn,d):
        self.buf.append((s,a,r,sn,d))
    def sample(self, batch_size:int):
        import numpy as np, torch
        idx = np.random.randint(0, len(self.buf), size=batch_size)
        s,a,r,sn,d = zip(*[self.buf[i] for i in idx])
        s = torch.tensor(np.array(s), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.long)
        r = torch.tensor(r, dtype=torch.float32).unsqueeze(-1)
        sn = torch.tensor(np.array([x if x is not None else np.zeros_like(s[0]) for x in sn]), dtype=torch.float32)
        d = torch.tensor(d, dtype=torch.float32).unsqueeze(-1)
        return s,a,r,sn,d
    def __len__(self): return len(self.buf)
