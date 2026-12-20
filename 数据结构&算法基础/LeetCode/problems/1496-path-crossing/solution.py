class Solution:
    def isPathCrossing(self, path):
        pos = 0j
        moves = {"N": 1j, "S": -1j, "E": 1, "W": -1}
        seen = {pos}
        for d in path:
            pos += moves[d]
            if pos in seen:
                return True
            seen.add(pos)
        return False
