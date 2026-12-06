import pytest

from riftv.adaptive_search import GroupDomain, RegisterFault, canonical_group, signature
from riftv.adaptive_protocol import ProtocolError
from test_adaptive_protocol import FirmwareMock, connect


def test_domain_counts_ranks_and_uniform_permutation():
    pool = [RegisterFault(op, slot, 2, 16, bit) for op in (3, 6, 9)
            for slot in (0, 1) for bit in (0, 1)]
    intra = GroupDomain(pool, 2)
    inter = GroupDomain(pool, 2, "inter_operator")
    assert intra.counts == {1: 12, 2: 6}
    assert inter.counts == {1: 12, 2: 48}
    assert len(set(inter.groups())) == inter.total == 60
    assert [inter.at(i, 1) for i in range(inter.total)] == list(inter.groups())
    assert set(inter.random_groups(42)) == set(inter.groups(2))
    assert list(inter.random_groups(42)) == list(inter.random_groups(42))
    for group in inter.groups(2):
        assert group[0].op != group[1].op
        assert signature(group) == signature(reversed(group))
        with pytest.raises(ValueError):
            canonical_group(group)
    with pytest.raises(ValueError):
        GroupDomain(pool, 3, "inter_operator")


def test_inter_config_safety_and_explicit_opt_in(adaptive_fixture):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.same_operator_and_slot = False
    with pytest.raises(ValueError, match="agree"):
        cfg.adaptive.validate(cfg.campaign)
    cfg.adaptive.combination_domain = "inter_operator"
    cfg.adaptive.validate(cfg.campaign)
    cfg.adaptive.max_group_size = 3
    with pytest.raises(ValueError, match="transient pairs"):
        cfg.adaptive.validate(cfg.campaign)
    cfg.adaptive.max_group_size = 2
    cfg.campaign.fault_duration = "permanent"
    with pytest.raises(ValueError, match="transient pairs"):
        cfg.adaptive.validate(cfg.campaign)


def test_uart_requires_negotiated_interoperator_capability():
    mock = FirmwareMock()
    client = connect(mock)
    client.combination_domain = "inter_operator"
    group = (RegisterFault(3, 0, 1, 16, 6), RegisterFault(6, 0, 1, 16, 6))
    with pytest.raises(ProtocolError, match="pair support"):
        client.set_group(group)
    client.capabilities["inter_operator_pairs"] = 1
    client.set_group(group)
    assert mock.commands[-1]["domain"] == "inter_operator"


def test_transition_discovery_uses_selected_combination_domain():
    import numpy as np
    from riftv.config import AdaptiveConfig, TransitionDiscoveryConfig
    from riftv.transition_discovery import profiles_from_observations
    labels = np.repeat(np.arange(10), 4)
    golden = {i: int(label) for i, label in enumerate(labels)}
    rows = [dict(image_id=i, label=int(label), golden_pred_class_ref=int(label),
                 pred_class=1 if label == 0 else int(label), status="ok", applied_mask=1)
            for i, label in enumerate(labels)]
    grouped = {RegisterFault(op, 0, 1, 16, 7): rows for op in (3, 4)}
    cfg = AdaptiveConfig(combination_domain="inter_operator", same_operator_and_slot=False)
    profiles, _, _, _ = profiles_from_observations(grouped, golden, labels, list(range(40)),
        TransitionDiscoveryConfig(min_source_images=2), cfg)
    assert all(p["compatible_pairs"] == 1 and p["combinable_candidates"] == 2 for p in profiles)
