import torch
import torch.nn as nn

from model_utils import PositionalEncoding, ResNet18SpatialEncoder, positionalencoding2d
from transformer import TransformerEncoder, TransformerDecoder

action_dim = 6
transformer_dim = 512

class CVAEncoder(nn.Module):
    """
    The input to the CVAE encoder is the k action chunk, CLS token, and current joint position. This is passed through a transformer encoder, and the CLS token is fed into a linear layer to predict a 2 * latent_dim output of the mean and log variance of the q(z|x,c) distribution.
    This distribution is then sampled from to get the z latent variable which is passed to the CVAE decoder. This z latent variable represents the multimodal nature of the actions, and gives us the "style" of the action being trained on. At inference time, z is set to 0, the most "average" style.
    """
    def __init__(self, input_dim, latent_dim, transformer_dim):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.transformer_dim = transformer_dim
        self.encoderbackbone = TransformerEncoder(layers = 4, num_heads= 8, input_dim = self.transformer_dim)
        self.classifierhead = nn.Linear(in_features = self.transformer_dim, out_features = self.latent_dim * 2, bias = False) #For the encoder, we take in the CLS token from the transformer (which has been contextualized with the actual action sequence and current joint position through self attention), and use that to predict the mean and variance of the q(z|x, c) distribution (that the conditional VAE samples z from)
        self.upproject = nn.Linear(in_features = self.input_dim, out_features = self.transformer_dim, bias = False)
        self.cls_token = nn.Parameter(torch.randn(1, 1, transformer_dim))
        self.positional_embedding = PositionalEncoding(self.transformer_dim)
    
    def forward(self, x, joint_pos): #x is the future actions, joint_pos is the current joint pos
        batch_size = x.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = self.upproject(x)
        x = self.positional_embedding(x)
        joint_pos = self.upproject(joint_pos).unsqueeze(1)
        x = torch.concat([cls_tokens, joint_pos, x], dim = 1) #prepended the CLS token of transformer_dim as the first row of the X matrix.
        x = self.encoderbackbone(x)
        cls = x[:, 0, :]
        z = self.classifierhead(cls)
        mean = torch.chunk(z, 2, dim = -1)[0]
        logvar = torch.chunk(z, 2, dim = -1)[1]
        return mean, logvar 
    #add positional embeddings, self learned CLS

class CVAEDecoder(nn.Module):
    """
    The CVAE Decoder is an encoder decoder transformer architecture.
    The encoder takes in image tokens, joint position, and the latent z variable. 
    The decoder performs cross attention, using the key and value matrices from the encoders output but the query matrix from its own input.
    ACT predicts a "chunk" of actions at one time. Therefore, the input to the decoder is action_chunk x token_dim positional embedding, which does cross attention with the encoders outputs.
    Through the layers, this becomes contextualized and each action can attend to images or joint position from the encoder input.
    Finally, we project from token_dim -> action_dim to predict the actual actions.
    """
    def __init__(self, input_dim, latent_dim, action_chunk, action_dim, res_token_dim = 512): 
        super().__init__()
        self.resnet18 = ResNet18SpatialEncoder(token_dim = res_token_dim)
        self.res_token_dim = res_token_dim
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.action_chunk = action_chunk
        self.action_dim = action_dim
        self.z_project = nn.Linear(in_features = self.latent_dim, out_features = self.res_token_dim)
        self.joint_proj = nn.Linear(in_features = self.input_dim, out_features = self.res_token_dim)
        self.encoder = TransformerEncoder(layers = 4, num_heads = 8, input_dim = self.res_token_dim)
        self.decoder = TransformerDecoder(layers = 7, num_heads = 8, input_dim = self.res_token_dim, action_dim = self.action_dim)
        self.positional_embedding = PositionalEncoding(d_model = self.res_token_dim, max_len = self.action_chunk)
    def forward(self, z, joint_pos, images): #images is a B x 6 x 480 x 640 image since we have 2 cameras
        batch_size = images.shape[0]
        #images embedded by resnet + positional embeddings, creating image tokens
        images = images.view(batch_size, 2, 3, 480, 640) #images is now B x 2 x 3 x 480 x 640, split alongside the cameras as well
        images = torch.flatten(images, start_dim = 0, end_dim = 1) # 2*B x 3 x 480 x 640
        tokens = self.resnet18(images) # (2*B) x 300 x 512
        spatial_pos = positionalencoding2d(self.res_token_dim, 15, 20).to(device=tokens.device, dtype=tokens.dtype)
        spatial_pos = spatial_pos.flatten(1).transpose(0, 1).unsqueeze(0) # 1 x 300 x 512
        tokens = tokens + spatial_pos
        img_tokens = tokens.view(batch_size, 600, self.res_token_dim) #B x 600 x 512, 600 image tokens, dimension 512
        z = self.z_project(z).unsqueeze(1) # z goes from the latent dimension to a B x 1 x 512 vector,
        joint_pos = self.joint_proj(joint_pos).unsqueeze(1) #joint_pos goes from action dimension (6) to B x 1 x 512
        x = torch.concat([joint_pos, z, img_tokens], dim = 1) #B x 602 x 512


        #ENCODER PORTION OF THE TRANSFORMER
        encoder_output = self.encoder(x)

        #DECODER PORTION
        decoder_x = torch.zeros(batch_size,self.action_chunk, self.res_token_dim,device=encoder_output.device)
        pos_emb = self.positional_embedding(decoder_x)
        pred_action_chunks = self.decoder(pos_emb, memory = encoder_output)
        return pred_action_chunks


