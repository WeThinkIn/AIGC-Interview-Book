# 2155. 分组得分最高的所有下标

[力扣中国站原题](https://leetcode.cn/problems/all-divisions-with-the-highest-score-of-a-binary-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每个切分点的分数等于左侧零数加右侧一数，返回所有得分最高的切分点。

## 扫描分界线的相对得分

以切分点零为基准。每次把一个数从右边移到左边，遇到零加一，遇到一减一。刷新最高分时重建答案，追平时追加下标。

## 为什么成立

所有位置都减去了同一份初始分数，最优位置不变。每次移动只改变被跨过元素的贡献，累加得到所有相对得分。

## Python 3 实现

```python
class Solution:
    def maxScoreIndices(self, nums):
        score = best = 0
        ans = [0]
        for i, x in enumerate(nums, 1):
            score += 1 - 2 * x
            if score > best:
                best = score
                ans = [i]
            elif score == best:
                ans.append(i)
        return ans
```

时间为 O(n)，辅助空间为 O(n)，暂存并列位置。

## 边界与验证

空左段对应零，空右段对应数组长度。两端均要参与比较。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
