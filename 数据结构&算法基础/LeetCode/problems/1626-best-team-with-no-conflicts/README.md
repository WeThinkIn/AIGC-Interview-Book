# 1626. 无矛盾的最佳球队

[力扣中国站原题](https://leetcode.cn/problems/best-team-with-no-conflicts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

选择一支没有年轻队员严格高于年长队员得分的团队，求总分最大值。

## 按分数排序并用年龄前缀维护最高总分

按分数升序排列，同分按年龄升序。树状数组保存以各年龄结尾的最优总分，查询不超过当前年龄的前缀最大值再追加当前人。

## 为什么成立

在既定排序下，无冲突团队的年龄可以非递减，同分时按年龄排列不会丢掉任何方案。反之非递减年龄序列中不会出现高分者更年轻的冲突。

## Python 3 实现

```python
class Solution:
    def bestTeamScore(self, scores, ages):
        tree = [0] * (max(ages) + 1)
        best = 0
        for score, age in sorted(zip(scores, ages)):
            x = age
            prior = 0
            while x:
                prior = max(prior, tree[x])
                x -= x & -x
            val = prior + score
            best = max(best, val)
            x = age
            while x < len(tree):
                if tree[x] < val:
                    tree[x] = val
                x += x & -x
        return best
```

时间为 O(n log n+n log A)，A 为最大年龄，辅助空间为 O(n+A)。

## 边界与验证

同龄队员间得分不同仍允许同队，查询年龄时需要包含当前年龄。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序 · 最长上升子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
