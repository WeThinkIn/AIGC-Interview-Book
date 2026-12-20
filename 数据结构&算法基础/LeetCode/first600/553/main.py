class Solution:
    def optimalDivision(self, nums):
        pieces = list(map(str, nums))
        if len(pieces) <= 2:
            return "/".join(pieces)
        return pieces[0] + "/(" + "/".join(pieces[1:]) + ")"
