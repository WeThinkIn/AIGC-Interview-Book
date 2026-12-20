class Solution:
    def trainingPlan(self, actions):
        once = twice = 0
        for x in actions:
            once = (once ^ x) & ~twice
            twice = (twice ^ x) & ~once
        return once
