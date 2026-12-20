class Solution:
    def carPooling(self, trips, capacity):
        changes = [0] * 1001
        for k, a, b in trips:
            changes[a] += k
            changes[b] -= k
        used = 0
        for x in changes:
            used += x
            if used > capacity:
                return False
        return True
