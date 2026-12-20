class Solution:
    def isLongPressedName(self, name, typed):
        i = 0
        for j, c in enumerate(typed):
            if i < len(name) and c == name[i]:
                i += 1
            elif j == 0 or c != typed[j - 1]:
                return False
        return i == len(name)
