class Solution:
    def trainingPlan(self, actions):
        i, j = 0, len(actions) - 1
        while i < j:
            if actions[i] & 1:
                i += 1
            elif not actions[j] & 1:
                j -= 1
            else:
                actions[i], actions[j] = actions[j], actions[i]
                i += 1
                j -= 1
        return actions
