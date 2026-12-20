class Solution:
    def subarrayBitwiseORs(self, arr):
        all_values = set()
        current = set()
        for x in arr:
            current = {x | y for y in current}
            current.add(x)
            all_values.update(current)
        return len(all_values)
