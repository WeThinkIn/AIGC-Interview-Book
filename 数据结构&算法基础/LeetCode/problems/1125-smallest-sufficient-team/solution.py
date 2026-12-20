class Solution:
    def smallestSufficientTeam(self, req_skills, people):
        bits = {s: 1 << i for i, s in enumerate(req_skills)}
        masks = [sum(bits[s] for s in skills) for skills in people]
        keep = [
            i
            for i, x in enumerate(masks)
            if x
            and not any(
                i != j and x | y == y and (x != y or j < i) for j, y in enumerate(masks)
            )
        ]
        teams = {0: 0}
        goal = (1 << len(bits)) - 1
        for i in keep:
            x = masks[i]
            for prev, team in list(teams.items()):
                nxt = prev | x
                if nxt == prev:
                    continue
                if nxt not in teams or teams[nxt].bit_count() > team.bit_count() + 1:
                    teams[nxt] = team | (1 << i)
        best = teams[goal]
        return [i for i in keep if best >> i & 1]
