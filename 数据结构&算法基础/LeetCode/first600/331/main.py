class Solution:
    def isValidSerialization(self, preorder):
        slots = 1
        for value in preorder.split(","):
            if slots == 0:
                return False
            slots += -1 if value == "#" else 1
        return slots == 0
