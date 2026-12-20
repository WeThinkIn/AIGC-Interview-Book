class Solution:
    def findSolution(self, customfunction, z):
        x, y = 1, z
        out = []
        while x <= z and y >= 1:
            value = customfunction.f(x, y)
            if value == z:
                out.append([x, y])
                x += 1
                y -= 1
            elif value < z:
                x += 1
            else:
                y -= 1
        return out
