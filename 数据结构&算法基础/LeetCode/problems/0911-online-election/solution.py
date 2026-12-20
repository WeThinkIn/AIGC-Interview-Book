from bisect import bisect_right


class TopVotedCandidate:
    def __init__(self, persons, times):
        self.times = []
        self.leaders = []
        counts = [0] * len(persons)
        top = 0
        for who, t in zip(persons, times):
            counts[who] += 1
            if counts[who] >= top:
                top = counts[who]
                if not self.leaders or self.leaders[-1] != who:
                    self.times.append(t)
                    self.leaders.append(who)

    def q(self, t):
        return self.leaders[bisect_right(self.times, t) - 1]
