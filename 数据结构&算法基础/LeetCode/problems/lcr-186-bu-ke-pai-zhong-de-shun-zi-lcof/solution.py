class Solution:
    def checkDynasty(self, places):
        used = set()
        for x in places:
            if x:
                if x in used:
                    return False
                used.add(x)
        return not used or max(used) - min(used) < 5
