class Solution:
    def sockCollocation(self, sockets):
        both = 0
        for x in sockets:
            both ^= x
        bit = both & -both
        one = 0
        for x in sockets:
            if x & bit:
                one ^= x
        return [one, both ^ one]
