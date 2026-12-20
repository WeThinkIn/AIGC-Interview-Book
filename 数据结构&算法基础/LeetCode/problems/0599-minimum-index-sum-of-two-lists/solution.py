class Solution:
    def findRestaurant(self, list1, list2):
        if len(list1) > len(list2):
            list1, list2 = list2, list1
        index = {s: i for i, s in enumerate(list1)}
        best = len(list1) + len(list2)
        ans = []
        for j, value in enumerate(list2):
            if j > best:
                break
            i = index.get(value)
            if i is None:
                continue
            if i + j < best:
                best, ans = i + j, [value]
            elif i + j == best:
                ans.append(value)
        return ans
