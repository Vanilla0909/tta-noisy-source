"""
原型距離適應（PATCH-012 §2.2）的專屬測試。

對應更新範圍（只動 BN affine）、原型初始化只用特徵不用 logits、
以及**最關鍵的約束**：適應損失不得依賴 `fc` 的輸出。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.adapt.prototype import PrototypeAdapter, compute_source_prototypes, extract_features
from src.models.resnet import resnet18_cifar
from tests._helpers import bn_param_names, make_loader


def model():
    return resnet18_cifar(num_classes=10)


def loader():
    g = torch.Generator().manual_seed(2026)
    return make_loader(torch.rand(64, 3, 32, 32, generator=g), batch_size=16, seed=2026)


def random_prototypes(num_classes: int = 10, feat_dim: int = 512, seed: int = 2026) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn(num_classes, feat_dim, generator=g)
    return F.normalize(protos, dim=1)


# ---------------------------------------------------------------------------
# 特徵抽取
# ---------------------------------------------------------------------------


def test_extract_features_shape_matches_fc_in_features():
    m = model()
    x = torch.rand(4, 3, 32, 32)
    feats = extract_features(m, x)
    assert feats.shape == (4, m.fc.in_features)


def test_extract_features_does_not_touch_fc_weights_gradient():
    """extract_features 的計算圖不該包含 fc——凍結 fc 後對 features 求梯度
    應該完全無感（fc 的 requires_grad 狀態不影響 features 本身）。"""
    m = model()
    m.fc.requires_grad_(False)
    x = torch.rand(4, 3, 32, 32, requires_grad=False)
    feats = extract_features(m, x)
    loss = feats.sum()
    loss.backward()
    assert m.conv1.weight.grad is not None
    assert m.fc.weight.grad is None


# ---------------------------------------------------------------------------
# 原型初始化
# ---------------------------------------------------------------------------


def test_compute_source_prototypes_shape_and_normalization():
    m = model()
    x = torch.rand(40, 3, 32, 32)
    y = torch.randint(0, 10, (40,))
    protos = compute_source_prototypes(m, x, y, num_classes=10, device="cpu", batch_size=16)

    assert protos.shape == (10, m.fc.in_features)
    norms = protos.norm(dim=1)
    assert torch.allclose(norms, torch.ones(10), atol=1e-5)


def test_compute_source_prototypes_only_uses_features_not_logits():
    """PATCH-012 §2.2 的關鍵約束：原型初始化必須來自特徵，不是 logits。
    直接證明——替換 fc 的權重不應改變算出來的原型（因為根本沒用到 fc）。"""
    m1 = model()
    state = {k: v.clone() for k, v in m1.state_dict().items()}
    x = torch.rand(40, 3, 32, 32)
    y = torch.randint(0, 10, (40,))

    protos_1 = compute_source_prototypes(m1, x, y, num_classes=10, device="cpu", batch_size=16)

    m2 = model()
    m2.load_state_dict(state)
    with torch.no_grad():
        m2.fc.weight.copy_(torch.randn_like(m2.fc.weight))
        m2.fc.bias.copy_(torch.randn_like(m2.fc.bias))
    protos_2 = compute_source_prototypes(m2, x, y, num_classes=10, device="cpu", batch_size=16)

    assert torch.allclose(protos_1, protos_2, atol=1e-6)


# ---------------------------------------------------------------------------
# 更新範圍
# ---------------------------------------------------------------------------


def test_only_bn_affine_params_are_trainable():
    adapter = PrototypeAdapter(source_prototypes=random_prototypes())
    prepared = adapter.prepare(model())
    trainable = {n for n, p in prepared.named_parameters() if p.requires_grad}
    expected = bn_param_names(prepared)
    assert trainable == expected


def test_frozen_params_get_no_gradient_buffers():
    m = model()
    adapter = PrototypeAdapter(source_prototypes=random_prototypes())
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    bn_names = bn_param_names(prepared)
    for name, p in prepared.named_parameters():
        if name not in bn_names:
            assert p.grad is None, f"凍結的 `{name}` 仍有梯度"


def test_bn_affine_params_actually_change():
    m = model()
    adapter = PrototypeAdapter(source_prototypes=random_prototypes())
    prepared = adapter.prepare(m)
    bn_names = bn_param_names(prepared)
    before = {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}

    adapter.adapt(prepared, loader(), protocol="online_1pass")

    after = {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}
    changed = [n for n in before if not torch.equal(before[n], after[n])]
    assert changed, "適應後 BN affine 參數應該要變動"


def test_pass_rate_is_always_one_no_filtering():
    m = model()
    adapter = PrototypeAdapter(source_prototypes=random_prototypes())
    prepared = adapter.prepare(m)
    adapter.adapt(prepared, loader(), protocol="online_1pass")

    stats = adapter.stats()
    assert stats["pass_rate"] == 1.0
    assert stats["skipped_batches"] == 0
    assert stats["n_steps"] > 0
    assert stats["entropy_threshold"] is None


# ---------------------------------------------------------------------------
# ★★ 最關鍵的約束：適應損失不得依賴 fc 的輸出
# ---------------------------------------------------------------------------


def test_adaptation_trajectory_independent_of_fc_weights():
    """
    PATCH-012 §2.3 明確要求：「原型 adapter 要有一個測試驗證『適應損失
    不依賴 fc 的輸出』（例如凍結 fc 後梯度不變）」。

    直接證明的方式：從同一份初始權重出發，一份保留原始 fc、另一份把 fc
    換成完全隨機的權重，各自跑一輪適應。若適應損失真的不碰 fc，兩次跑出
    來的 BN affine 參數應該**完全相同**（bit-level，因為兩次的隨機種子、
    資料、原型初始化都相同，唯一差異只有 fc 的權重——如果 fc 真的沒被用
    在 loss 裡，這個差異不該傳播到 BN affine 的更新軌跡）。
    """
    protos = random_prototypes()

    def run(m: torch.nn.Module) -> dict[str, torch.Tensor]:
        adapter = PrototypeAdapter(source_prototypes=protos, steps=1)
        prepared = adapter.prepare(m)
        adapter.adapt(prepared, loader(), protocol="online_1pass")
        bn_names = bn_param_names(prepared)
        return {n: p.detach().clone() for n, p in prepared.named_parameters() if n in bn_names}

    m1 = model()
    base_state = {k: v.clone() for k, v in m1.state_dict().items()}
    result_1 = run(m1)

    m2 = model()
    m2.load_state_dict(base_state)
    with torch.no_grad():
        m2.fc.weight.copy_(torch.randn_like(m2.fc.weight) * 100)
        m2.fc.bias.copy_(torch.randn_like(m2.fc.bias) * 100)
    result_2 = run(m2)

    assert set(result_1) == set(result_2)
    for name in result_1:
        assert torch.allclose(result_1[name], result_2[name], atol=1e-6), (
            f"`{name}` 在 fc 被替換前後不相同——適應損失可能意外依賴了 fc 的輸出"
        )


def test_prototypes_reset_episodically():
    """每個 domain 開始前，原型都該從 source_prototypes 重新出發，
    不能沿用上一個 domain 適應後漂移過的版本。"""
    protos = random_prototypes()
    m = model()
    adapter = PrototypeAdapter(source_prototypes=protos, steps=1)
    prepared = adapter.prepare(m)

    adapter.adapt(prepared, loader(), protocol="online_1pass")
    drifted = adapter.prototypes.clone()
    assert not torch.allclose(drifted, protos), "跑完一輪後原型應該已經漂移"

    adapter._before_adapt(prepared)
    assert torch.allclose(adapter.prototypes.cpu(), protos), "下一個 domain 開始前原型應該重置回 source"
