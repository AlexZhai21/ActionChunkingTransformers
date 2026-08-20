import torch
import torch.nn as nn
from torch.nn import functional as F
from vae import CVAEncoder, CVAEDecoder
input_dim = 6
latent_dim = 32
transformer_dim = 512
action_chunk = 14
class ACT(nn.Module):
    def __init__(self):
        super().__init__()
      
        self.cvaencoder = CVAEncoder(input_dim= input_dim, latent_dim = latent_dim, transformer_dim = 512)
        self.cvaedecoder = CVAEDecoder(input_dim = input_dim, latent_dim = latent_dim, action_chunk = 14, action_dim = 6, res_token_dim = transformer_dim)
    def forward(self, x, joint_pos, images): #x is the expert actions to predict
        batch_size = joint_pos.shape[0]
        if self.training: #we use the cvaeencoder
            mean, logvar = self.cvaencoder(x, joint_pos)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mean + eps * std #reparamitization
        else:
            z = torch.zeros(batch_size, latent_dim, device = joint_pos.device)
        output = self.cvaedecoder(z = z, joint_pos = joint_pos, images = images)
        if self.training:
            return output, mean, logvar
        return output

