import torch
import torch.nn as nn
import logging
from typing import Optional , Dict , List , Tuple , Callable
import numpy as np

logger = logging.getLogger(__name__)

def get_status_grad(max_grad):
    if max_grad==0:
        return 'DEAD'
    if max_grad > 100:
        return 'CAN EXPLODE'
    if max_grad < 1e-7:
        return 'CAN VANISH'
    return 'OK'

def check_gradient_flow(model:nn.Module)->Dict[str,dict]:
    stats = {}
    for name,param in model.named_parameters():
        if param.grad==None:
            stats[name]={'status':'No gradient','mean':None,'max':None}
        else:
            grad = param.grad.float()
            mean_abs = grad.abs().mean().item()
            max_abs = grad.abs().max().item()
            
            status = get_status_grad(max_abs)
            stats[name]={
                'status':status,
                'mean_abs':mean_abs,
                'max_abs':max_abs,
                'std':grad.std().item()
            }
    return stats

def print_gradient_flow(model:nn.Module)->None:
    stats = check_gradient_flow(model)
    print(f"\n{'Gradient Flw Report':=^70}")
    print(f"\n{'Prams':<40} {'status:':<12} {'Mean':<7} {'Max: ':<7} {'Std:':<7}")
    print("*"*70)
    for name,stat in stats.items():
        if stat['status']=='No gradient':
            print(f"\n{name:<40} {'No gradient':<12}")
        else:
            print(f"\n{name:<40} {stat['status']:<12} {stat['mean_abs']:<7} {stat['max_abs']:<7} {stat['std']:<7}")
            
def gradient_norm(model:nn.Module)->float:
    total = 0
    for param in model.parameters():
        if param.grad is not None:
            total += param.grad.norm(2).item()**2
    return total**0.5

class GradientMonitor:
    def __init__(self,model:nn.Module,log_entry_on_n_iter:int=100):
        self.model = model
        self.log_iter = log_entry_on_n_iter
        self.iter_count = 0
        self.history = []
    
    def step(self)->None:
        self.iter_count+=1
        if self.iter_count%self.log_iter==0:
            norm = gradient_norm(self.model)
            self.history.append({
                'step':self.iter_count,
                'grad norm':norm
            })
            if norm> 10:
                logger.warning(
                    f"GradientMonitor step: {self.iter_count}: large gradient observerd : {norm} . Check for gradient explosion"
                )
            if norm<1e-6:
                logger.warning(
                    f"GradientMonitor step: {self.iter_count}: small gradient observerd : {norm} . Check for gradient vanishing"
                )
                
    def report(self)->None:
        if not self.history:
            print("Nothing recorded ")
            return
        norms = [h['grad norm'] for h in self.history]
        print('gradient norm Summary')
        print(f'max norm : {max(norms)} , min norm " {min(norms)} , median norm {np.median(norms)} , mean norm {np.mean(norms)}')
        
        
class GradientAccumulator:
    def __init__(self,steps:int):
        self.steps=steps
        self.count = 0
    
    def should_step(self,step:int)->bool:
        return (self.count+1)%self.steps==0
    
    def scale_loss(self,loss:torch.Tensor)->torch.Tensor:
        return loss/self.steps
    


if __name__ == '__main__':
    model = nn.Sequential(
        nn.Linear(10,64),
        nn.ReLU(),
        nn.Linear(64,64),
        nn.ReLU(),
        nn.Linear(64,1)
    )
    
    x = torch.randn(32,10)
    y = torch.randn(32,1)
    
    pred = model(x)
    loss  = nn.MSELoss()(pred,y)
    loss.backward()
    print_gradient_flow(model)
    norm = gradient_norm(model)
    print(norm , " Total gradient norm")
    
    model.zero_grad()
    optim = torch.optim.Adam(model.parameters())
    grad_monitor =  GradientMonitor(model,20)
    for epoch in range(1000):
        optim.zero_grad()
        pred = model(x)
        loss  = nn.MSELoss()(pred,y)
        loss.backward()
        grad_monitor.step()
        optim.step()
    
    grad_monitor.report()
    