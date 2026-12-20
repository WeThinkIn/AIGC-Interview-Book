# 1130. 叶值的最小代价生成树

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-tree-from-leaf-values/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

给定中序叶值序列，内部节点值是左右子树最大叶值的乘积，求所有内部节点之和的最小值。

## 用单调递减栈确定较小叶值的合并代价

把一段已合并子树视为它的最大叶值。维护递减栈，新值不小于栈顶时弹出该局部小值，和左右邻居中较小者乘积计入答案。

## 为什么成立

对一个不大于两侧的局部最小值，令它消失的第一次合并至少要搭配一个相邻方向上的值，而继续向外合并只会让该方向的最大值变大。先与较小邻居合并能取到下界，合并后仍由邻居代表。

## Python 3 实现

```python
class Solution:
    def mctFromLeafValues(self, arr):
        stack = [float("inf")]
        total = 0
        for x in arr:
            while stack[-1] <= x:
                mid = stack.pop()
                total += mid * min(stack[-1], x)
            stack.append(x)
        while len(stack) > 2:
            total += stack.pop() * stack[-1]
        return total
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相同值也能直接合并。剩余递减序列从右往左相邻合并，正无穷哨兵不参与计费。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
