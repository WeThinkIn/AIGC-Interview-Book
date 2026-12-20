class Solution:
    def earliestFullBloom(self, plantTime, growTime):
        work = [0] * (max(growTime) + 1)
        for p, g in zip(plantTime, growTime):
            work[g] += p
        spent = finish = 0
        for g in range(len(work) - 1, 0, -1):
            if work[g]:
                spent += work[g]
                finish = max(finish, spent + g)
        return finish
