# 1464. 数组中两元素的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-two-elements-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

选择两个不同下标，将两值各减一后相乘，求最大乘积。

## 一次扫描保留最大的两项

维护已读元素中最大的值和第二大的值。遇到新的最大值就把旧最大值下放到第二位。

## 为什么成立

输入均为正整数，减一后非负，故乘积随两个因子分别单调不减。选最大的两项即可取得最大值。

## Python 3 实现

```python
class Solution:
    def maxProduct(self, nums):
        x = y = 0
        for v in nums:
            if v >= x:
                y, x = x, v
            elif v > y:
                y = v
        return (x - 1) * (y - 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最大值可能出现两次，更新时要允许相等的两个位置同时入选。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
