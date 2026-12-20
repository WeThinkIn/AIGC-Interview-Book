class Solution:
    def dailyTemperatures(self, temperatures):
        result = [0] * len(temperatures)
        waiting = []
        for i, t in enumerate(temperatures):
            while waiting and temperatures[waiting[-1]] < t:
                prev = waiting.pop()
                result[prev] = i - prev
            waiting.append(i)
        return result
