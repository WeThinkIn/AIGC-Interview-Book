# 907. 子数组的最小值之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-subarray-minimums/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求所有非空连续子数组的最小值之和，并按题意取模。

## 合并以当前位置结尾且最小值相同的子数组

栈中每项保存最小值和具有该最小值的后缀数。加入 x 后，原来最小值大于等于 x 的后缀全部改成 x，与只含 x 的新后缀合并。

## 为什么成立

后缀越短最小值越大或不变，所以需要更新的组连续位于栈顶。维护各组的值乘以数量之和，再累加到总答案，每个子数组只按它的右端点贡献一次。

## Python 3 实现

```python
class Solution:
    def sumSubarrayMins(self, arr):
        stack = []
        ending = answer = 0
        for x in arr:
            length = 1
            while stack and stack[-1][0] >= x:
                v, count = stack.pop()
                ending -= v * count
                length += count
            stack.append((x, length))
            ending += x * length
            answer += ending
        return answer % 1_000_000_007
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

弹栈时先减掉被合并组的旧贡献。相同最小值也合并，可以让栈中的值保持严格递增。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 动态规划 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
