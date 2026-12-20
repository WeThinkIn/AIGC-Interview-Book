class Solution:
    def generateSchedule(self, n):
        if n < 5:
            return []
        schedule = []
        if n == 5:
            for delta in range(1, 5):
                step = 2 if delta in (1, 4) else 1
                for start in range(5):
                    if not schedule or not set(schedule[-1]) & {
                        start,
                        (start + delta) % 5,
                    }:
                        break
                for i in range(5):
                    x = (start + step * i) % 5
                    schedule.append([x, (x + delta) % 5])
            return schedule
        teams = list(range(n))
        if n % 2:
            teams.append(-1)
        rounds = []
        for _ in range(len(teams) - 1):
            pairs = []
            for i in range(len(teams) // 2):
                a, b = teams[i], teams[-1 - i]
                if a >= 0 and b >= 0:
                    pairs.append((a, b))
            rounds.append(pairs)
            teams[1:] = [teams[-1]] + teams[1:-1]
        for reverse in (False, True):
            for pairs in rounds:
                if schedule:
                    for i, (a, b) in enumerate(pairs):
                        if a not in schedule[-1] and b not in schedule[-1]:
                            pairs[0], pairs[i] = pairs[i], pairs[0]
                            break
                schedule.extend([[b, a] if reverse else [a, b] for a, b in pairs])
        return schedule
