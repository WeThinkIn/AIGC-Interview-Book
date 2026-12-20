class Solution:
    def mergeTriplets(self, triplets, target):
        a, b, c = target
        x = y = z = False
        for u, v, w in triplets:
            if u <= a and v <= b and w <= c:
                x |= u == a
                y |= v == b
                z |= w == c
                if x and y and z:
                    return True
        return False
