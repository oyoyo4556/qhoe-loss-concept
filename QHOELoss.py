import torch
import torch.nn as nn

class QHOELoss(nn.Module):
  def __init__(self,T = 1.0,eps_min=1e-6,eps_max=1.0):
    super().__init__()
    #kB = 1の単位系,eps_minは基底状態のフェルミエネルギー
    self.T = T
    self.eps_min = eps_min
    self.eps_max = eps_max

  #外側から温度調整する用
  def set_temp(self,T,eps_max=None):
    self.T = T
    if eps_max is not None:
      self.eps_max = eps_max

  def forward(self,pred,target,epsilon):
    #model側でsoftplusを通っているので、epsilon>0は保証される
    eps_eff = self.eps_min + self.eps_max * torch.tanh(epsilon/self.eps_max)
    x = eps_eff/(2*self.T)
    #勾配安定のための安全装置（lossの形的にx->0方向にはいかないから、おそらく大丈夫）
    x = torch.clamp(x,min=1e-6)

    loss = eps_eff*(pred - target)**2 - self.T * torch.log(2*torch.sinh(x)) + 0.5 * eps_eff
    return loss.mean()
