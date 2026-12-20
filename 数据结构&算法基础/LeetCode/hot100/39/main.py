class Solution:
    def combinationSum(self, candidates, target):
        candidates.sort()
        path, result = [], []

        def search(start, remaining):
            if not remaining:
                result.append(path.copy())
                return
            for j in range(start, len(candidates)):
                x = candidates[j]
                if x > remaining:
                    break
                path.append(x)
                search(j, remaining - x)
                path.pop()

        search(0, target)
        return result
