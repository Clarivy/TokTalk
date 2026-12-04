import torch

from toktalk.qwen import _filter_logits, _gumbel_sample


def test_filter_matches_transformers_warpers():
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    torch.manual_seed(0)
    logits = torch.randn(3, 2048)
    ref = TopPLogitsWarper(0.8)(None, TopKLogitsWarper(50)(None, TemperatureLogitsWarper(0.9)(None, logits.clone())))
    ours = _filter_logits(logits, top_k=50, top_p=0.8, temperature=0.9)
    assert torch.equal(torch.isinf(ref), torch.isinf(ours))
    finite = ~torch.isinf(ref)
    torch.testing.assert_close(ref[finite], ours[finite])


def test_gumbel_sample_follows_distribution():
    torch.manual_seed(0)
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.1, 0.0]])).repeat(20000, 1)
    samples = _gumbel_sample(logits).squeeze(1)
    freq = torch.bincount(samples, minlength=4).float() / len(samples)
    torch.testing.assert_close(freq, torch.tensor([0.7, 0.2, 0.1, 0.0]), atol=0.015, rtol=0)
