import torch
import torch.nn as nn
from torch.nn import functional as F
from vae import CVAEncoder, CVAEDecoder
from torch.distributions import Normal, kl_divergence
input_dim = 6
latent_dim = 32
transformer_dim = 512
action_chunk = 14
beta = 10
class ACT(nn.Module):
    def __init__(self, action_dim, input_dim, action_chunk = action_chunk):
        super().__init__()
        self.beta = beta
        self.action_dim = action_dim
        self.action_chunk =action_chunk
        self.input_dim = input_dim
        self.cvaencoder = CVAEncoder(input_dim= self.input_dim, latent_dim = latent_dim, transformer_dim = 512)
        self.cvaedecoder = CVAEDecoder(input_dim = self.input_dim, latent_dim = latent_dim, action_chunk = self.action_chunk, action_dim = self.action_dim, res_token_dim = transformer_dim)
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
    def get_loss(self, mean, logvar, actual, pred):
        #ACT trains on KL divergence loss + reconstruction loss

        std = torch.exp(0.5 * logvar) #B x latent_dim
        pred_posterior = Normal(mean, std) #the predicted posterior, q(z|x,c)
        normal = Normal(torch.zeros_like(mean), torch.ones_like(std)) #thenormal distribution
        kl_loss = kl_divergence(pred_posterior, normal).sum(dim = -1).mean()
        reconstruction_loss = torch.abs(actual - pred).mean() #B x chunk_size x action_dim
        return reconstruction_loss + self.beta * kl_loss


