from collections import defaultdict


class Solution:
    def findAllRecipes(self, recipes, ingredients, supplies):
        needed = defaultdict(list)
        left = []
        for i, row in enumerate(ingredients):
            left.append(len(row))
            for name in row:
                needed[name].append(i)
        ready = supplies.copy()
        for name in ready:
            for i in needed.get(name, ()):
                left[i] -= 1
                if left[i] == 0:
                    ready.append(recipes[i])
        return ready[len(supplies) :]
