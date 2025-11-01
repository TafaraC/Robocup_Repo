import math

def role_assignment(teammate_positions, formation_positions):
    """
    Assigns each player to a formation position using the Gale-Shapley stable matching algorithm.
    Preferences are based on Euclidean distance (shorter distance = higher preference).
    """

    num_players = len(teammate_positions)
    num_roles = len(formation_positions)

    # --- Step 1: Build player preference lists based on distance ---
    players_preferences = {}
    for i in range(num_players):
        distances = []
        for j in range(num_roles):
            dx = teammate_positions[i][0] - formation_positions[j][0]
            dy = teammate_positions[i][1] - formation_positions[j][1]
            distance = math.sqrt(dx**2 + dy**2)
            distances.append((distance, j))
        # sort by distance (closest first)
        sorted_roles = [role for (_, role) in sorted(distances, key=lambda x: x[0])]
        players_preferences[i] = sorted_roles

    # --- Step 2: Build role preference lists (roles prefer closer players) ---
    roles_preferences = {}
    for j in range(num_roles):
        distances = []
        for i in range(num_players):
            dx = formation_positions[j][0] - teammate_positions[i][0]
            dy = formation_positions[j][1] - teammate_positions[i][1]
            distance = math.sqrt(dx**2 + dy**2)
            distances.append((distance, i))
        sorted_players = [player for (_, player) in sorted(distances, key=lambda x: x[0])]
        roles_preferences[j] = sorted_players

    # --- Step 3: Initialize everyone as free ---
    unmatched_players = list(range(num_players))
    current_matches = {j: None for j in range(num_roles)}
    proposals = {i: [] for i in range(num_players)}

    # --- Step 4: Gale–Shapley algorithm ---
    while unmatched_players:
        player = unmatched_players.pop(0)
        for role in players_preferences[player]:
            if role not in proposals[player]:
                proposals[player].append(role)
                # If the role is free, accept
                if current_matches[role] is None:
                    current_matches[role] = player
                    break
                else:
                    current_player = current_matches[role]
                    # Compare preferences
                    if roles_preferences[role].index(player) < roles_preferences[role].index(current_player):
                        current_matches[role] = player
                        unmatched_players.append(current_player)
                        break
                    # otherwise, continue to next preference
        # If unmatched after all proposals, requeue
        if all(role in proposals[player] for role in players_preferences[player]) and player not in current_matches.values():
            unmatched_players.append(player)

    # --- Step 5: Construct final mapping ---
    point_preferences = {}
    for role, player in current_matches.items():
        # +1 so player IDs are 1-based
        point_preferences[player + 1] = [int(formation_positions[role][0]), int(formation_positions[role][1])]

    return point_preferences
