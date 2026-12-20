# LCR 082. 组合总和 II

[力扣中国站原题](https://leetcode.cn/problems/4sjJUc/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定可能含重复值的正数数组，找出所有和为目标的不同组合，每个位置至多使用一次。

## 只跳过同一层的重复候选

排序后从左到右选择，选中 j 后只递归到 j+1 及更右边的位置。同一层若这个数与前一个已试过的数相同，就跳过它。

## 为什么成立

同层选择较早的相同值可以使用更靠后的全部元素，已覆盖较晚选择可能产生的结果。下层仍可选择下一份相同值。T 为搜索节点数，Z 为输出元素总数。

## Python 3 实现

```python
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
```

时间为 O(n log n + n·T + Z) 上界，辅助空间为 O(n)，不含输出。

## 边界与验证

比较条件要用 j 大于当前起点。无条件跳过重复值会漏掉 [1, 1, 6] 这类结果。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
