import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(430)

# Singular vocab embeddings
# Does not know the position of any tokens
class Vocab_Embedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, init_std=0.02):
        super().__init__()
        # V, N
        self.embedding_table = nn.Parameter(torch.randn((vocab_size, embedding_dim)) * init_std)

    def forward(self, tokens: torch.Tensor):
        # Indexing the table rather than multiplying
        # For efficiency, mathematically identical
        return self.embedding_table[tokens]

# Positional embeddings
class Position_Embedding(nn.Module):
    def __init__(self, max_length, embedding_dim, init_std=0.02):
        super().__init__()
        # Sequence Length, N
        self.embedding_table = nn.Parameter(torch.randn((max_length, embedding_dim)) * init_std)

    def forward(self, length: int):
        # Input length can't be greater than the max length of the table
        if length > self.embedding_table.shape[0]:
            raise ValueError(f"Input of size {length} is greater than max length of size {self.embedding_table.shape[0]}.")

        # Indexing the table rather than multiplying
        # For efficiency, mathematically identical
        return self.embedding_table[:length]

# Combine Position and Vocab Embeddings
class Token_Embedding(nn.Module):
    def __init__(self, vocab_size, max_length, embedding_dim, init_std=0.02):
        super().__init__()
        self.vocab_embedding_table = Vocab_Embedding(vocab_size, embedding_dim, init_std)
        self.position_embedding_table = Position_Embedding(max_length, embedding_dim, init_std)

    def forward(self, tokens: torch.Tensor):
        if not hasattr(tokens, "shape"):
            raise TypeError(f"Input must be a torch.tensor not {type(tokens)}")

        vocab_embedding = self.vocab_embedding_table(tokens)
        position_embedding = self.position_embedding_table(tokens.shape[-1])
        return vocab_embedding + position_embedding
# Attention layer
class Attention_Head(nn.Module):
    def __init__(self, embedding_dim, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)
        self.softmax_layer = nn.Softmax(dim=-1)

    def forward(self, res_stream: torch.Tensor):
        res_stream # B, T, N
        T = res_stream.shape[-2]

        queries = self.query(res_stream) # B, T, head_dim
        keys = self.key(res_stream) # B, T, head_dim
        values = self.value(res_stream) # B, T, head_dim

        tril_mask = torch.tril(torch.ones(T, T, device=res_stream.device))

        # Get attention values of every token
        # B, T, T
        scores = queries @ keys.transpose(-2, -1)

        # To stop values blowing up, divide by square root of head dimension
        scores /= self.head_dim ** (1/2)
        # Set values from later tokens to negative infinity
        # Softmax will make these values 0
        scores = scores.masked_fill(tril_mask == 0, float('-inf'))
        weights = self.softmax_layer(scores)

        return weights @ values

# Multi-head Attention
class MultiHead_Attention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        head_dim = embedding_dim // num_heads
        
        if head_dim * num_heads != embedding_dim:
            raise ValueError(
                f"Number of heads {num_heads} does not divide embedding dimension {embedding_dim} cleanly"
                )

        # The heads must be ran in parallel
        self.heads = nn.ModuleList([Attention_Head(embedding_dim, head_dim) for i in range(num_heads)])
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, res_stream: torch.Tensor):
        attention_values = torch.cat([head(res_stream) for head in self.heads], dim=-1)
        attention_values = self.output_projection(attention_values)
        return attention_values
        
# Feed Forward Layer
class FeedForward_Layer(nn.Module):
    def __init__(self, embedding_dim, hidden_layer_size=None):
        super().__init__()
        if hidden_layer_size is None:
            hidden_layer_size = embedding_dim * 4

        self.first_layer = nn.Linear(embedding_dim, hidden_layer_size)
        self.activation = nn.GELU()
        self.second_layer = nn.Linear(hidden_layer_size, embedding_dim)

    def forward(self, res_stream):
        res_stream # B, T, N
        res_stream = self.first_layer(res_stream)
        res_stream = self.activation(res_stream)
        res_stream = self.second_layer(res_stream)

        return res_stream

# One Attention + Feed Forward Block
class Block(nn.Module):
    def __init__(self, embedding_dim, num_heads, feed_forward_hidden_layer_size=None):
        super().__init__()
        self.attention_heads = MultiHead_Attention(embedding_dim, num_heads)
        self.feed_forward_layer = FeedForward_Layer(embedding_dim, 
                                                    hidden_layer_size=feed_forward_hidden_layer_size)

        self.first_norm = nn.LayerNorm(embedding_dim)
        self.second_norm = nn.LayerNorm(embedding_dim)

    def forward(self, res_stream):
        res_stream = res_stream +  self.attention_heads(self.first_norm(res_stream))
        res_stream = res_stream + self.feed_forward_layer(self.second_norm(res_stream))

        return res_stream

# Full Transformer
class Transformer(nn.Module):
    def __init__(self, vocab_size, max_length, embedding_dim, num_blocks, 
                num_heads, feed_forward_hidden_layer_size=None):
        super().__init__()
        self.token_embedding = Token_Embedding(
            vocab_size=vocab_size,
            max_length=max_length,
            embedding_dim=embedding_dim,
            )
        self.blocks = nn.ModuleList([
                Block(
                    embedding_dim=embedding_dim, 
                    num_heads=num_heads,
                    feed_forward_hidden_layer_size=feed_forward_hidden_layer_size
                )
                for i in range(num_blocks)
            ])

        self.last_norm = nn.LayerNorm(embedding_dim)
        self.unembed = nn.Linear(embedding_dim, vocab_size)

    def forward(self, tokens: torch.Tensor):
        tok_emb = self.token_embedding(tokens)

        res_stream = tok_emb
        for block in self.blocks:
            res_stream = res_stream + block(res_stream)
        res_stream = self.last_norm(res_stream)
        logits = self.unembed(res_stream)

        return logits

vocab_size = 10
max_length = 10
embedding_dim = 4
num_blocks = 2
num_heads = 2
feed_forward_hidden_layer_size = None

model = Transformer(
    vocab_size=vocab_size, 
    max_length=max_length, 
    embedding_dim=embedding_dim, 
    num_blocks=num_blocks,
    num_heads=num_heads,
    feed_forward_hidden_layer_size=feed_forward_hidden_layer_size
    )

tokens = torch.tensor([0, 3, 9, 4, 2])

print(model(tokens))
print('\n')
