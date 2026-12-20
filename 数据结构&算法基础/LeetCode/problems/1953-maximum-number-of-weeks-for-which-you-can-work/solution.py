class Solution:
    def numberOfWeeks(self, milestones):
        total = sum(milestones)
        other = total - max(milestones)
        return min(total, 2 * other + 1)
