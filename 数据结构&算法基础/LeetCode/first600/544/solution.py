class Solution:
    def findContestMatch(self, n):
        def render(seed, size):
            if size == n:
                return str(seed)
            other = size * 2 + 1 - seed
            return "(" + render(seed, size * 2) + "," + render(other, size * 2) + ")"

        return render(1, 1)
