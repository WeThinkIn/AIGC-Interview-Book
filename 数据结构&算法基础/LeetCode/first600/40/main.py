class Solution:
    def combinationSum2(self, candidates: list[int], target: int) -> list[list[int]]:
        candidates.sort()
        path, answer = [], []

        def visit(start, left):
            if left == 0:
                answer.append(path.copy())
                return
            for j in range(start, len(candidates)):
                x = candidates[j]
                if x > left:
                    break
                if j > start and x == candidates[j - 1]:
                    continue
                path.append(x)
                visit(j + 1, left - x)
                path.pop()

        visit(0, target)
        return answer
