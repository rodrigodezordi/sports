import numpy as np

from sports.common.roles import (BallFilter, GoalkeeperSides, KitColors, RoleConfig, RoleResolver,
                                 inside_distance, GOALKEEPER, HIDDEN, PLAYER, REFEREE,
                                 OTHER_KIT, REFEREE_KIT, TEAM_KIT)


def _crop(bgr, h=40, w=20):
    """A player crop: grass border, shirt of the given colour in the middle."""
    c = np.zeros((h, w, 3), np.uint8)
    c[:] = (40, 140, 40)
    c[4:h - 4, 3:w - 3] = bgr
    return c


# under floodlights: white team, blue team, pale yellow referee (as bright as the white shirts)
WHITE, BLUE, PALE_YELLOW = (238, 240, 240), (180, 60, 20), (150, 245, 240)
GREY_PINK = (150, 140, 165)        # ball boy against the stand


def _refs(n=8):
    rng = np.random.default_rng(0)
    return [_crop(tuple(int(v) for v in np.clip(np.array(PALE_YELLOW) + rng.integers(-12, 12, 3), 0, 255)))
            for _ in range(n)]


def test_kit_colors_tell_pale_yellow_referee_from_white_team():
    kits = KitColors().fit([_crop(WHITE)] * 10 + [_crop(BLUE)] * 10, _refs() + [_crop(GREY_PINK)] * 2)
    kit = kits.classify([_crop(WHITE), _crop(BLUE), _crop(PALE_YELLOW), _crop((140, 235, 232)), _crop(GREY_PINK),
                         _crop((60, 120, 250))])
    assert kit.tolist() == [TEAM_KIT, TEAM_KIT, REFEREE_KIT, REFEREE_KIT, OTHER_KIT, OTHER_KIT]
    again = KitColors.from_state(kits.state())
    assert (again.classify([_crop(PALE_YELLOW)]) == REFEREE_KIT).all()


def test_kit_colors_without_referee_samples_never_vote():
    kits = KitColors().fit([_crop(WHITE)] * 10 + [_crop(BLUE)] * 10, [])
    assert not kits.referee_votes([_crop(PALE_YELLOW)]).any()


def test_inside_distance():
    d = inside_distance(np.array([[50, 30], [-2, 30], [50, 70], [-3, -4]]), 105, 68)
    assert np.allclose(d, [30, -2, -2, -5])


def test_referee_by_shirt_even_if_the_model_says_player():
    r = RoleResolver(RoleConfig(), 105, 68)
    for f in range(10):
        roles = r.update(f / 10, [1, 2], [2, 2], [REFEREE_KIT, TEAM_KIT], np.array([[50, 30], [40, 20]]))
    assert roles.tolist() == [REFEREE, PLAYER]


def test_ball_boy_called_referee_by_the_model_is_hidden():
    r = RoleResolver(RoleConfig(), 105, 68, referee_kit=True)
    for f in range(10):
        # 1: ball boy the model calls referee, 4 m inside by a bad far-side calibration
        # 2: assistant referee, also called referee, in the referee kit
        # 3: ball boy in a team-like colour, also called referee
        roles = r.update(f / 10, [1, 2, 3], [3, 3, 3], [OTHER_KIT, REFEREE_KIT, TEAM_KIT],
                         np.array([[30, 4.0], [50, 6.0], [70, 3.0]]))
    assert roles.tolist() == [HIDDEN, REFEREE, HIDDEN]
    # without a learned referee colour the model decides
    r = RoleResolver(RoleConfig(), 105, 68, referee_kit=False)
    for f in range(10):
        roles = r.update(f / 10, [3], [3], [TEAM_KIT], np.array([[70, 3.0]]))
    assert roles.tolist() == [REFEREE]


def test_outside_the_lines():
    r = RoleResolver(RoleConfig(), 105, 68)
    for f in range(20):
        # 1: staff 2 m behind the touchline in a team-like colour; 2: assistant referee 1 m outside;
        # 3: player taking a throw-in; 4: odd-coloured person on the line
        xy = np.array([[30, -2.0], [60 + f * 0.2, -1.0], [70, 1.0 if f < 15 else -0.8], [80, 0.5]])
        roles = r.update(f / 10, [1, 2, 3, 4], [2, 2, 2, 2], [TEAM_KIT, REFEREE_KIT, TEAM_KIT, OTHER_KIT], xy)
    assert roles.tolist() == [HIDDEN, REFEREE, PLAYER, HIDDEN]


def test_goalkeeper_votes_win_over_one_frame():
    r = RoleResolver(RoleConfig(), 105, 68)
    for f in range(10):
        roles = r.update(f / 10, [9], [1 if f % 3 == 0 else 2], [OTHER_KIT], np.array([[3, 34]]))
    assert roles.tolist() == [GOALKEEPER]


def test_goalkeeper_team_from_the_side_each_team_defends():
    s = GoalkeeperSides(length_m=105)
    rng = np.random.default_rng(1)
    assert s.team_of(np.array([[2, 34]])).tolist() == [-1]
    for f in range(100):
        t0 = np.column_stack([rng.uniform(55, 95, 10), rng.uniform(0, 68, 10)])   # team 0 on the right half
        t1 = np.column_stack([rng.uniform(15, 60, 10), rng.uniform(0, 68, 10)])   # team 1 on the left half
        s.update(f / 10, t0, t1)
    assert s.team_of(np.array([[2, 34], [103, 30]])).tolist() == [1, 0]


def test_penalty_spot_is_not_the_ball():
    b = BallFilter(length_m=105, width_m=68)
    players = np.array([[30, 30], [60, 40]])
    assert b.keep(0.0, np.array([[94.2, 34.3], [40, 20]]), players).tolist() == [False, True]
    # a real ball on the spot with a player next to it (penalty kick) is kept
    assert b.keep(0.1, np.array([[11, 34]]), np.array([[12, 34.5]])).tolist() == [True]


def test_mark_seen_again_is_dropped_even_off_its_nominal_place():
    # the far penalty spot measured 6 m off by the calibration, detected now and then
    b = BallFilter(length_m=120, width_m=70)
    players = np.array([[60, 30]])
    times = [0.0, 0.1, 1.4, 1.8, 3.5, 3.6, 5.3, 8.0]
    out = [b.keep(t, np.array([[103.0 + 0.2 * k, 35.5]]), players)[0] for k, t in enumerate(times)]
    assert out[:2] == [True, True] and not any(out[2:])
    # a ball rolling with nobody near is kept
    b = BallFilter(length_m=105, width_m=68)
    out = [b.keep(f / 10, np.array([[40 + f * 0.8, 12.0]]), np.array([[10, 30]]))[0] for f in range(30)]
    assert all(out)


def test_ball_far_off_the_pitch_is_dropped():
    b = BallFilter(length_m=120, width_m=70)
    assert b.keep(0.0, np.array([[258, -30], [60, 69]]), None).tolist() == [False, True]
