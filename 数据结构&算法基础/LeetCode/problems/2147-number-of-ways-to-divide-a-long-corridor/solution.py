class Solution:
    def numberOfWays(self, corridor):
        seats = 0
        ans = 1
        last = -1
        for i, c in enumerate(corridor):
            if c == "S":
                seats += 1
                if seats % 2 == 0:
                    last = i
                elif seats > 1:
                    ans = ans * (i - last) % 1000000007
        return ans if seats and seats % 2 == 0 else 0
