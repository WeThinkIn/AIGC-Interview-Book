from bisect import bisect_left


class Solution:
    def suggestedProducts(self, products, searchWord):
        products.sort()
        ans = []
        i = 0
        prefix = ""
        for c in searchWord:
            prefix += c
            i = bisect_left(products, prefix, i)
            ans.append([w for w in products[i : i + 3] if w.startswith(prefix)])
        return ans
