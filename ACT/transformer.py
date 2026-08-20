import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass 
import math
import transformers 
import os
import numpy as np

d_dim = 512

class SelfAttention(nn.Module): #in is the x, out is d_v dimension update to token. x is batch x N x input_dim
    def __init__(self, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(in_features = input_dim, out_features = d_q, bias = False)
        self.W_k = nn.Linear(in_features = input_dim, out_features = d_k, bias = False)
        self.W_v = nn.Linear(in_features = input_dim, out_features = d_v, bias = False)
    def forward(self, x):
        q = self.W_q(x) #q is a B x n x _dq matrix/vector
        k = self.W_k(x)
        v = self.W_v(x)
        qkt = q @ k.transpose(-2, -1) # B x N x N
        qkt = qkt / np.sqrt(self.d_k) # B x N x N
        qkt = torch.softmax(input = qkt, dim = -1)  #B x N x N
        output = qkt @ v # B x N x d_v
        return output
class MultiHeadSA(nn.Module):
    def __init__(self, num_heads, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.attn_heads = nn.ModuleList([SelfAttention(input_dim, d_q//num_heads, d_k//num_heads, d_v//num_heads) for i in range(num_heads)])
        self.W0 = nn.Linear(in_features= d_v, out_features = input_dim)
    def forward(self, x):
        attn_result = torch.concat([head(x) for head in self.attn_heads], dim = -1) # B x N x d_v * num_heads
        down_proj = self.W0(attn_result) # B x N x input_dim
        return down_proj


class EncoderBlock(nn.Module):
    def __init__(self, num_heads, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.num_heads = num_heads
        self.input_dim = input_dim
        self.d_q = d_q
        self.d_k = d_k
        self.d_v = d_v
        self.MSA = MultiHeadSA(num_heads = self.num_heads, input_dim = self.input_dim, d_q =self.d_q, d_k = self.d_k, d_v = self.d_v)
        self.MLP = nn.Sequential(nn.Linear(in_features = self.input_dim, out_features = self.input_dim * 4, bias = True), nn.GELU(), nn.Linear(in_features = self.input_dim * 4, out_features = self.input_dim, bias = True))
        self.ln1 = torch.nn.LayerNorm(self.input_dim)
        self.ln2 = torch.nn.LayerNorm(self.input_dim)
    def forward(self, x):
        msa = self.MSA(self.ln1(x)) # B x N x input_dim
        x = x + msa
        mlp_x = self.MLP(self.ln2(x))
        x = mlp_x + x
        return x

class CrossAttention(nn.Module):
    def __init__(self, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(in_features=input_dim,out_features=d_q, bias=False)
        self.W_k = nn.Linear(in_features=input_dim, out_features=d_k,bias=False)
        self.W_v = nn.Linear(in_features=input_dim, out_features=d_v, bias=False)

    def forward(self, x, memory):
        q = self.W_q(x)          # B x k   x d_q
        #The reason why we do this is so that the k and the v matrices are from the ENCODER 
        k = self.W_k(memory)     # B x 602 x d_k, the memory is the output from the transformer encoder
        v = self.W_v(memory)     # B x 602 x d_v the memroy is the output from the transformer encoder
        qkt = q @ k.transpose(-2, -1) # B x N x N
        qkt = qkt / np.sqrt(self.d_k) # B x N x N
        qkt = torch.softmax(input = qkt, dim = -1)  #B x N x N
        output = qkt @ v # B x N x d_v
        return output

class MultiHeadCA(nn.Module): #cross attentioin, using the query from the decvoder but the key and value from the encoder
    def __init__(self, num_heads, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.attn_heads = nn.ModuleList([CrossAttention(input_dim, d_q//num_heads, d_k//num_heads, d_v//num_heads) for i in range(num_heads)])
        self.W0 = nn.Linear(in_features= d_v, out_features = input_dim)
    def forward(self, x, memory):
        attn_result = torch.concat([head(x, memory) for head in self.attn_heads], dim = -1) # B x N x d_v * num_heads
        down_proj = self.W0(attn_result) # B x N x input_dim
        return down_proj

class DecoderBlock(nn.Module): #Decoder blocks require cross attention
    def __init__(self, num_heads, input_dim, d_q, d_k, d_v):
        super().__init__()
        self.num_heads = num_heads
        self.input_dim = input_dim
        self.d_q = d_q
        self.d_k = d_k
        self.d_v = d_v
        self.MSA = MultiHeadSA(num_heads = self.num_heads, input_dim = self.input_dim, d_q =self.d_q, d_k = self.d_k, d_v = self.d_v)
        self.MCA = MultiHeadCA(num_heads = self.num_heads, input_dim = self.input_dim, d_q =self.d_q, d_k = self.d_k, d_v = self.d_v)
        self.MLP = nn.Sequential(nn.Linear(in_features = self.input_dim, out_features = self.input_dim * 4, bias = True), nn.GELU(), nn.Linear(in_features = self.input_dim * 4, out_features = self.input_dim, bias = True))
        self.ln1 = torch.nn.LayerNorm(self.input_dim)
        self.ln2 = torch.nn.LayerNorm(self.input_dim)
        self.ln3 = torch.nn.LayerNorm(self.input_dim)
    def forward(self, pos_emb, memory): #pos embd is a chunk size amount of positional embeddings of dimension 512
        msa = self.MSA(self.ln1(pos_emb)) # B x N x input_dim
        pos_emb = pos_emb + msa
        mca = self.MCA(self.ln2(pos_emb), memory)
        pos_emb = pos_emb + mca
        mlp_x = self.MLP(self.ln3(pos_emb))
        pos_emb = mlp_x + pos_emb
        return pos_emb





class TransformerEncoder(nn.Module):
    def __init__(self, layers, num_heads, input_dim, d_q = d_dim, d_k = d_dim, d_v = d_dim):
        super().__init__()
        self.blocks = nn.ModuleList([EncoderBlock(num_heads= num_heads, input_dim = input_dim, d_q = d_q, d_k = d_k, d_v = d_v) for i in range(layers)])
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, layers, num_heads, input_dim, action_dim, d_q = d_dim, d_k = d_dim, d_v = d_dim):
        super().__init__()
        self.blocks = nn.ModuleList([DecoderBlock(num_heads =num_heads, input_dim =input_dim, d_q = d_q, d_k =d_k, d_v =d_v) for i in range(layers)])
        self.action_head = nn.Linear(in_features = input_dim, out_features = action_dim)
    def forward(self, x, memory): #input to x is the action_chunk x token_dim positional embedding
        for block in self.blocks:
            x = block(x, memory)
        pred_actions = self.action_head(x)
        return pred_actions


    
