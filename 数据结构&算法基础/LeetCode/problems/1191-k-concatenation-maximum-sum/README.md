# 1191. K 次串联后最大子数组之和

[力扣中国站原题](https://leetcode.cn/problems/k-concatenation-maximum-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把原数组拼接 k 次，求允许为空的最大连续子数组和，再对指定模数取余。

## 只扫描两份数组并补上中间整段贡献

用允许清零的最大子段递推扫描至多两份数组。如果还有更多副本且数组总和为正，就将多出的完整副本总和加入答案。

## 为什么成立

跨越多个副本的区间由一个后缀、若干完整数组和一个前缀构成。整段和不为正时无需额外副本。整段和为正时，跨界最优值至少达到单份内部最优，并可插入全部中间副本。

## Python 3 实现

```python
class Solution:
    def kConcatenationMaxSum(self, arr, k):
        best = ending = 0
        for _ in range(min(k, 2)):
            for x in arr:
                ending = max(0, ending + x)
                best = max(best, ending)
        if k > 2:
            best += max(0, sum(arr)) * (k - 2)
        return best % 1000000007
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

k 等于一时不能跨界。先比较未取模的数值，最后再取模，避免改变大小关系。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
