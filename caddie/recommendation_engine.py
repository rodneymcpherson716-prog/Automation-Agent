"""Recommend a baseline full-swing club from yardage and signed wind."""

from learning_data import number


CARRY_YARDS = (
    (110, 'Pitching Wedge'), (125, '9 Iron'), (150, '8 Iron'), (170, '7 Iron'),
    (185, '6 Iron'), (198, '5 Iron'), (211, '4 Iron'), (224, '3 Iron'),
    (242, '5 Wood'), (260, '3 Wood'), (300, 'Driver'),
)


def recommend_club(state):
    distance = state.get('distance')
    wind = state.get('wind') or {}
    speed, along = wind.get('mean_mph'), wind.get('screen_dy')
    if (state.get('mode') != 'FULL' or state.get('unit') != 'yd'
            or state.get('lie') not in (None, 'TEE', 'FAIRWAY', 'ROUGH', 'HEAVY ROUGH')
            or not number(distance, 100, 650)):
        raise ValueError('A verified full-swing yardage of at least 100 yd is required')
    if not number(speed, 0, 100) or not number(along, -1, 1):
        raise ValueError('Verified wind speed and direction are required')
    adjusted = distance * (1 + .005 * speed * along)
    carry, club = next(((carry, club) for carry, club in CARRY_YARDS if adjusted <= carry),
                       CARRY_YARDS[-1])
    tee = state.get('shot') == 1 and state.get('lie') == 'TEE'
    return dict(club=club, power=100.0 if tee else None,
                adjusted_distance_yards=round(adjusted, 1), baseline_carry_yards=carry)
