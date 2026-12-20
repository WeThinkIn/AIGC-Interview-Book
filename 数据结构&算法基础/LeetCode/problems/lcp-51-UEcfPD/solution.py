class Solution:
    def perfectMenu(self, materials, cookbooks, attribute, limit):
        best = -1

        def search(i, taste, full):
            nonlocal best
            if i == len(cookbooks):
                if full >= limit and taste > best:
                    best = taste
                return
            search(i + 1, taste, full)
            req = cookbooks[i]
            if all(x >= y for x, y in zip(materials, req)):
                for j, v in enumerate(req):
                    materials[j] -= v
                search(i + 1, taste + attribute[i][0], full + attribute[i][1])
                for j, v in enumerate(req):
                    materials[j] += v

        search(0, 0, 0)
        return best
