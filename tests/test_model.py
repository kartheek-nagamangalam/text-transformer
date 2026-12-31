import torch
from model import Attention_Head

def test_mask_hides_later_tokens():
    head = Attention_Head(embedding_dim=32, head_dim=8)
    x = torch.randn(2, 4, 32)
    changed = x.clone()
    changed[:, -1] = torch.randn(2, 32)

    a, b = head(x), head(changed)
    assert a.shape == (2, 4, 8)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])