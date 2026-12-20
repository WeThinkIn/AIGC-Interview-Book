class Solution:
    def minDamage(self, power, damage, health):
        jobs = [((h + power - 1) // power, d) for h, d in zip(health, damage)]
        jobs.sort(key=lambda job: job[0] / job[1])
        elapsed = total = 0
        for duration, rate in jobs:
            elapsed += duration
            total += elapsed * rate
        return total
