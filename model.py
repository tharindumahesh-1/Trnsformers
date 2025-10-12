import torch
import torch.nn as nn
import math

class InputEmbedding(nn.Module):
    def __init__(self,d_model:int ,vocab_size:int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):

    def __init__(self,d_model: int ,seq_len : int ,dropout :float) -> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # create a matrix of shape
        pe =torch.zeros(seq_len, d_model)
        position =torch.arange(0,seq_len ,dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0,d_model,2).float()* (-math.log(10000.0)/d_model))
        pe[:,0::2] = torch.sin(position * div_term)
        pe[:,1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe',pe)

    def forward(self, x):
        x=x +(self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)    
    
class LayerNorm(nn.Module):
    def __init__(self,eps: float =10**-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mean = x.mean(dim =-1,keepdim=True)
        std = x.std(dim=-1,keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias
    
class FeedForwardBlock(nn.Module):
    def __init__(self,d_model:int, d_ff:int, dropout:float=0.1)-> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff,d_model)

    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))
        
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model:int, num_heads:int, dropout:float)-> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads ==0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model,d_model)#wq
        self.w_k = nn.Linear(d_model,d_model)#wk
        self.w_v = nn.Linear(d_model,d_model)#wv
        self.w_o = nn.Linear(d_model,d_model)#wo
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query,key ,value ,mask,dropout :nn.Dropout) :
        d_k = query.shape[-1]
        
        aattention_scores =(query @ key.transpose(-2,-1)) / math.sqrt(d_k)
        if mask is not None:
            aattention_scores = aattention_scores.masked_fill(mask==0,-1e9)
        aattention_scores = aattention_scores.softmax(dim=-1)   
        if dropout is not None:
            aattention_scores = dropout(aattention_scores)
        return (aattention_scores @ value) , aattention_scores     

    def forward(self, query, key, value, mask):
         query = self.w_q(query)
         key = self.w_k(key)
         value = self.w_v(value)  # (batch_size, seq_len, d_model)

         query = query.view(query.shape[0],query.shape[1], self.num_heads, self.d_k).transpose(1, 2)
         key = key.view(key.shape[0],key.shape[1], self.num_heads, self.d_k).transpose(1, 2)
         value = value.view(value.shape[0],value.shape[1], self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
         
         x,self.attention_scores = MultiHeadAttention.attention(query,key,value,mask,self.dropout) 
         
         x =x.transpose(1,2).contiguous().view(x.shape[0],-1,self.num_heads* self.d_k) # (batch_size, seq_len, d_model)
         return self.w_o(x)  # (batch_size, seq_len, d_model)


class ResidualConnection(nn.Module):
    def __init__(self, dropout:float) -> None:
        super().__init__()
        self.norm = LayerNorm()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))
    

class EncoderLayer(nn.Module):
    def __init__(self,self_attention_block:MultiHeadAttention, feed_forward_block:FeedForwardBlock, dropout:float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection1 = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x=self.residual_connection1[0](x, lambda x: self.self_attention_block(x,x,x,src_mask))
        x=self.residual_connection1[1](x, self.feed_forward_block)
        return x
    

class Encoder(nn.Module):
    def __init__(self,layers:nn.ModuleList, norm:LayerNorm) -> None:
        super().__init__()
        self.layers = layers
        self.norm = norm

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)

class DecoderLayer(nn.Module):
    def __init__(self,self_attention_block:MultiHeadAttention, cross_attention_block:MultiHeadAttention, feed_forward_block:FeedForwardBlock, dropout:float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection1 = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])
    
    def forward(self ,x,encoder_output,src_mask,tgt_mask):
        x=self.residual_connection1[0](x, lambda x: self.self_attention_block(x,x,x,tgt_mask))
        x=self.residual_connection1[1](x, lambda x: self.cross_attention_block(x,encoder_output,encoder_output,src_mask))
        x=self.residual_connection1[2](x, self.feed_forward_block)
        return x
    

class Decoder(nn.Module):
    def __init__(self,layers:nn.ModuleList, norm:LayerNorm) -> None:
        super().__init__()
        self.layers = layers
        self.norm = norm

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
    

class ProjectionLayer(nn.Module):
    def __init__(self,d_model:int, vocab_size:int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)


class Transformer(nn.Module):
    def __init__(self,encoder:Encoder ,decoder :Decoder,src_embed: InputEmbedding ,tgt_embed :InputEmbedding,src_pos :PositionalEncoding,tgt_pos:PositionalEncoding,projection_layer:ProjectionLayer) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        src=self.src_embed(src)
        src=self.src_pos(src)

        return self.encoder(src, src_mask)    
    
    def decode(self, tgt, encoder_output, src_mask, tgt_mask):
        tgt=self.tgt_embed(tgt)
        tgt=self.tgt_pos(tgt)

        return self.decorder(tgt, encoder_output, src_mask, tgt_mask)
    
    def project(self, x):
        return self.projection_layer(x)
    
def build_transformer(src_vocab_size:int, tgt_vocab_size:int, src_seq_len:int, tgt_seq_len:int, d_model:int=512, d_ff:int=2048, num_heads:int=8, num_layers:int=6, dropout:float=0.1) -> Transformer:
    src_embed = InputEmbedding(d_model, src_vocab_size)
    tgt_embed = InputEmbedding(d_model, tgt_vocab_size)
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    encoder_blocks =[]
    for _ in range(num_layers):
        self_attention_block = MultiHeadAttention(d_model, num_heads, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_blocks.append(EncoderLayer(self_attention_block, feed_forward_block, dropout))

    decode_blocks =[]
    for _ in range(num_layers):
        self_attention_block = MultiHeadAttention(d_model, num_heads, dropout)
        cross_attention_block = MultiHeadAttention(d_model, num_heads, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decode_blocks.append(DecoderLayer(self_attention_block, cross_attention_block, feed_forward_block, dropout))

    #crearte encoder and decoder

    encoder = Encoder(nn.ModuleList(encoder_blocks),LayerNorm) 
    decoder = Decoder(nn.ModuleList(decode_blocks) ,LayerNorm)
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    transformer =  Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)  
    
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer

    