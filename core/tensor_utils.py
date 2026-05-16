'''
NF utilities
Core tensor operations throughout the project
'''


import torch
from typing import Optional,Union,Tuple
import logging
import torch.nn.functional as F

logger = logging.getLogger(__name__)

def get_device(device:Optional[str]=None)->torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

def memory_stats(device:Optional[torch.device]=None)->dict:
    if device == None:
        device = get_device()
    if device.type == 'cuda':
        return {
            'allocated_gb' : torch.cuda.memory_allocated(device)/1e9,
            'reserved_gb' : torch.cuda.memory_reserved(device)/1e9,
            'free_memory_gb': (torch.cuda.get_device_properties(device).total_memory -torch.cuda.memory_reserved(device))/1e9
        }
    return {'device':str(device),'note':'memory stats currently not supported for this device'}

def _to_device(tensor:torch.Tensor,device:torch.device)->torch.Tensor:
    return tensor.to(device)

def assert_shape(tensor:torch.Tensor,expected_shape:Tuple)->None:
    actual_shape = tuple(tensor.shape)
    if(actual_shape!=expected_shape):
        raise ValueError(f"Tensor has shape : {actual_shape} , expected shape : {expected_shape}")

def assert_dtype(tensor:torch.Tensor,expected_dtype: torch.dtype)->None:
    actual_dtype = tensor.dtype
    if(actual_dtype!=expected_dtype):
        raise ValueError(f"Tensor has shape : {actual_dtype} , expected shape : {expected_dtype}") 

def assert_finite(tensor:torch.Tensor)->None:
    if not torch.isfinite(tensor).all():
        nan = torch.isnan(tensor).sum().item()
        inf = torch.isinf(tensor).sum().item()
        raise ValueError(f"nana count : {nan} ; infinite count {inf}")
    
def normalize(tensor: torch.Tensor, dim: int = -1):
    norm = tensor.norm(dim=dim, keepdim=True)
    norm = torch.clamp(norm, min=1e-12)
    return tensor / norm

def batch_cosine_similarity(a:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    a_norm = normalize(a,dim=-1)
    b_norm = normalize(b,dim=-1)
    return (a_norm*b_norm).sum(dim=-1)

def check_if_part_of_someview(tensor:torch.Tensor)->bool:
    return tensor.numel()!=len(tensor.storage())


class Tensorstats:
    
    def __init__(self):
        self.stats={}
    def report(self,tensor:torch.Tensor)->None:
        with torch.no_grad():
                self.stats = {
                    'shape':tensor.shape,
                    'dtype':tensor.dtype,
                    'device':tensor.device,
                    'mean':tensor.mean(),
                    'std':tensor.std(),
                    'min':tensor.min(),
                    'max':tensor.max(),
                    'nans':torch.isnan(tensor).sum().item(),
                    'infs':torch.isinf(tensor).sum().item()
                 }
        return self.stats