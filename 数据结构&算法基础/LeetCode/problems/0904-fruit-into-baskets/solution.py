class Solution:
    def totalFruit(self, fruits):
        last = -1
        before = -1
        run = size = best = 0
        for fruit in fruits:
            if fruit == last:
                run += 1
                size += 1
            else:
                size = size + 1 if fruit == before else run + 1
                before, last = last, fruit
                run = 1
            if size > best:
                best = size
        return best
