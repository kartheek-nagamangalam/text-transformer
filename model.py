import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(430)

# Singular token embeddings
# Does not know the position of any tokens
class Vocab_Embedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, init_std=0.02):
        super().__init__()
        # V, N
        self.embedding_table = nn.Parameter(torch.randn((vocab_size, embedding_dim)) * init_std)

    def forward(self, tokens: torch.tensor):
        # Indexing the table rather than multiplying
        # For efficiency, mathematically identical
        return self.embedding_table[tokens]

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

class Token_Embedding(nn.Module):
    def __init__(self, vocab_size, max_length, embedding_dim, init_std=0.02):
        super().__init__()
        self.vocab_embedding_table = Vocab_Embedding(vocab_size, embedding_dim, init_std)
        self.position_embedding_table = Position_Embedding(max_length, embedding_dim, init_std)

    def forward(self, tokens: torch.tensor):
        vocab_embedding = self.vocab_embedding_table(tokens)
        position_embedding = self.position_embedding_table(tokens.shape[-1])
        return vocab_embedding + position_embedding
