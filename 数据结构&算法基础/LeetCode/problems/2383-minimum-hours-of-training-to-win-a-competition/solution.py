class Solution:
    def minNumberOfHours(self, initialEnergy, initialExperience, energy, experience):
        hours = max(0, sum(energy) + 1 - initialEnergy)
        current = initialExperience
        for x in experience:
            if current <= x:
                hours += x + 1 - current
                current = x + 1
            current += x
        return hours
